import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from ripecount import edge


class EdgeTests(unittest.TestCase):
    def test_nearest_rank_and_absolute_error(self):
        samples = [
            {"ms": ms, "actual": 2, "predicted": 1 if ms % 2 else 3}
            for ms in range(1, 21)
        ]
        self.assertEqual(edge.summarize(samples), {
            "images": 20, "median_ms": 10.5, "p95_ms": 19, "mae": 1,
        })
        with self.assertRaises(ValueError):
            edge.summarize([])

    def test_cpu_only_and_fixed_static_resolution(self):
        model = Mock()
        session = model.predictor.model.session
        session.get_providers.return_value = ["CUDAExecutionProvider", "CPUExecutionProvider"]
        with self.assertRaisesRegex(RuntimeError, "CPU"):
            edge.benchmark(model, 416, {"a": []}, str)
        session.get_providers.return_value = ["CPUExecutionProvider"]
        session.get_inputs.return_value = [SimpleNamespace(shape=[1, 3, 640, 640])]
        with self.assertRaisesRegex(RuntimeError, "416"):
            edge.benchmark(model, 416, {"a": []}, str)

    @patch("ripecount.edge.time.perf_counter", side_effect=[1, 1.25, 3, 3.5])
    def test_warmups_excluded_and_empty_images_retained(self, clock):
        model = Mock()
        session = model.predictor.model.session
        session.get_providers.return_value = ["CPUExecutionProvider"]
        session.get_inputs.return_value = [SimpleNamespace(shape=[1, 3, 416, 416])]
        model.predict.return_value = [SimpleNamespace(boxes=[])]
        result = edge.benchmark(model, 416, {"b": [], "a": [{}]}, str)
        self.assertEqual(result["images"], 2)
        self.assertEqual(result["mae"], 0.5)
        self.assertEqual(result["median_ms"], 375)
        self.assertEqual(model.predict.call_count, edge.WARMUPS + 2)
        self.assertEqual(clock.call_count, 4)
        model.predict.assert_called_with("b", imgsz=416, **edge.PREDICT)
