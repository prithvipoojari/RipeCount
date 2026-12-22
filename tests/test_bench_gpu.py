import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from ripecount.bench_gpu import GPUMeter, benchmark
from ripecount.evaluate import NMS


class BenchGPUTests(unittest.TestCase):
    def test_meter_captures_interior_peak_without_gpu(self):
        nvml = Mock()
        sampled = threading.Event()
        readings = iter([100, 125])

        def memory(handle):
            used = next(readings, 105)
            if used == 125:
                sampled.set()
            return SimpleNamespace(used=used * 2**20)

        nvml.nvmlDeviceGetMemoryInfo.side_effect = memory
        nvml.nvmlDeviceGetName.return_value = "example"
        with patch.dict("sys.modules", pynvml=nvml):
            with GPUMeter(sample_interval_ms=1) as meter:
                self.assertTrue(sampled.wait(timeout=2))
        self.assertEqual(meter.stats(), {
            "device": "example", "sample_interval_ms": 1, "baseline_mib": 100, "peak_mib": 125,
        })
        nvml.nvmlShutdown.assert_called_once()

    def test_meter_releases_nvml_on_errors(self):
        nvml = Mock()
        nvml.nvmlDeviceGetHandleByIndex.side_effect = RuntimeError("No driver")
        with patch.dict("sys.modules", pynvml=nvml):
            with self.assertRaisesRegex(RuntimeError, "No driver"):
                with GPUMeter():
                    self.fail("Meter should fail to initialize")
        nvml.nvmlShutdown.assert_called_once()

    @patch("ripecount.bench_gpu.time.perf_counter", side_effect=[1, 1.25, 3, 3.5])
    def test_validation_warmups_cutoff_and_latency(self, clock):
        model = Mock()
        model.predictor.device.type = "cuda"
        boxes = Mock()
        boxes.data.tolist.side_effect = [
            [], [], [],
            [[1, 2, 5, 7, 0.35, 1.0], [3, 4, 6, 8, 0.34, 0.0]],
            [],
        ]
        model.predict.return_value = [SimpleNamespace(boxes=boxes)]
        selection = {"size": 640, "selected": 0.35, "nms": NMS,
                     "weights_sha256": "weights", "manifest_sha256": "manifest"}
        splits = {"val": ["v1", "v2", "v3", "v4"], "test": ["a", "b"]}
        sync = Mock()
        report = benchmark(model, selection, splits, lambda s, n: f"{s}/{n}", sync)
        self.assertEqual([c.args[0] for c in model.predict.call_args_list],
                         ["val/v1", "val/v2", "val/v3", "test/a", "test/b"])
        self.assertEqual(clock.call_count, 4)
        self.assertEqual(sync.call_count, 3)
        self.assertEqual(report["latency_ms"], {"a": 250, "b": 500})
        self.assertEqual(report["predictions"], {
            "a": [{"cls": 1, "score": 0.35, "box": [1, 2, 5, 7]}], "b": [],
        })

    def test_reject_warmup_leakage(self):
        with self.assertRaisesRegex(ValueError, "validation and test"):
            benchmark(Mock(), {}, {"val": ["a"], "test": ["a"]}, Mock(), Mock())
