"""Check local vision output handling and resumption without model or GPU access."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from ripecount import vision
from ripecount.ollama import _read_stream


class VisionTests(unittest.TestCase):
    def test_grid_keeps_boxes_in_row_order_with_padding_outside_the_crops(self):
        import numpy as np

        image = np.zeros((10, 40, 3), dtype=np.uint8)
        detections = []
        for index in range(4):
            image[:, index * 10:(index + 1) * 10] = index + 1
            detections.append({"box": [index * 10 + .2, -1, (index + 1) * 10 - .2, 12]})
        cv2 = Mock()
        cv2.resize.side_effect = lambda pixels, size, **kwargs: np.full(
            (size[1], size[0], 3), pixels[0, 0, 0], dtype=np.uint8)
        with patch.dict("sys.modules", {"cv2": cv2}):
            sheet = vision.grid(image, detections)
            with self.assertRaisesRegex(ValueError, "Empty"):
                vision.crop_image(image, [41, 0, 51, 5])
        self.assertEqual(sheet.shape, (448, 448, 3))
        self.assertEqual([call.args[0].shape for call in cv2.resize.call_args_list], [(10, 10, 3)] * 4)
        self.assertEqual(sheet[112::224, 112::224, 0].tolist(), [[1, 2], [3, 4]])
        self.assertEqual([call.args[1] for call in cv2.putText.call_args_list], ["1", "2", "3", "4"])
        self.assertTrue(np.all(sheet[0] == 48))

    def test_stop_on_three_identical_detections_and_recover_completed_boxes(self):
        def piece(text):
            return json.dumps({"message": {"content": text}, "done": False})

        row = "[100,200,300,400,1]"
        stream = iter([piece('{"fruit":[' + row), piece("," + row), piece("," + row), "unread"])
        response = _read_stream(stream, vision.looping)
        self.assertEqual(next(stream), "unread")
        data, issue = vision.decode_response(response, full=True)
        self.assertEqual(issue, "partial output (repetition)")
        boxes, issues = vision.parse_boxes(data, 1000, 1000)
        self.assertEqual(boxes, [{"box": [100, 200, 300, 400], "cls": 1}])
        self.assertEqual(len(issues), 2)
        truncated = {"done_reason": "length", "message": {"content": '{"fruit":[' + row + ',[7,8'}}
        self.assertEqual(vision.decode_response(truncated, full=True),
                         ({"fruit": [[100, 200, 300, 400, 1]]}, "partial output (length)"))
        truncated["message"]["content"] = '{"fruit":[' + row + ']'
        self.assertEqual(vision.decode_response(truncated, full=True),
                         ({"fruit": [[100, 200, 300, 400, 1]]}, "partial output (length)"))
        with self.assertRaisesRegex(ValueError, "Incomplete"):
            _read_stream([piece(row)], vision.looping)

    def test_uses_width_for_x_and_height_for_y(self):
        rows, errors = vision.parse_boxes({"fruit": [[100, 250, 900, 1000, 2]]}, 720, 960)
        self.assertEqual(rows, [{"box": [72, 240, 648, 960], "cls": 2}])
        self.assertEqual(errors, [])

    def test_invalid_boxes_are_flagged_and_do_not_drop_valid_neighbors(self):
        fruit = [[1, 1, 1, 4, 0], [-1, 1, 2, 3, 0], [1, 2, 3, 4, 3],
                 [0, 0, 1001, 45, 1], [1, 2, 3, 4, True], [0, 0, 1], "bad",
                 [0, 0, 1000, 1000, 0]]
        rows, errors = vision.parse_boxes({"fruit": fruit}, 1000, 1000)
        self.assertEqual(len(errors), 7)
        self.assertEqual(rows, [{"box": [0, 0, 1000, 1000], "cls": 0}])
        self.assertEqual(vision.parse_boxes({"fruit": []}, 1, 1), ([], []))
        self.assertTrue(vision.parse_boxes(None, 1, 1)[1])

    @patch("ripecount.vision.request")
    @patch("ripecount.vision.grid")
    def test_crop_linkage_fallback_and_empty_photo(self, grid, request):
        boxes = [{"box": [x, 1, x + 2, 5], "cls": 1} for x in (0, 5, 10)]
        request.return_value = {"grades": [2, True, 3]}, None
        rows, issues = vision.predict(None, vision.config("crops"), boxes)
        self.assertEqual([r["cls"] for r in rows], [2, 1, 1])
        self.assertEqual([r["box"] for r in rows], [r["box"] for r in boxes])
        self.assertTrue(all(r["cls"] == 1 for r in boxes))
        self.assertEqual(len(issues), 2)
        self.assertEqual(vision.predict(None, vision.config("crops"), []), ([], []))
        self.assertEqual(grid.call_count, 1)
        self.assertEqual(request.call_count, 1)

    @patch("ripecount.vision.request")
    @patch("ripecount.vision.grid")
    def test_grade_batches_preserve_order_and_reject_partial_arrays(self, grid, request):
        boxes = [{"box": [x, 0, x + 1, 1], "cls": 1} for x in range(11)]
        request.side_effect = [({"grades": [0, 1, 2] * 3}, None), ({"grades": [0]}, None)]
        rows, issues = vision.predict(None, vision.config("crops"), boxes)
        self.assertEqual([r["cls"] for r in rows], [0, 1, 2] * 3 + [1, 1])
        self.assertEqual(len(issues), 2)
        self.assertEqual([len(c.args[1]) for c in grid.call_args_list], [9, 2])
        for call, count in zip(request.call_args_list, [9, 2], strict=True):
            schema = call.args[1]["format"]["properties"]["grades"]
            self.assertEqual((schema["minItems"], schema["maxItems"]), (count, count))

    @patch("ripecount.vision.ollama.chat")
    def test_full_request_uses_only_local_model_and_rejects_truncation(self, chat):
        cv2 = Mock()
        cv2.imencode.return_value = True, b"png"
        chat.return_value = {"done_reason": "length", "message": {"content": '{"fruit":[[12,'}}
        with patch.dict("sys.modules", {"cv2": cv2}):
            rows, issues = vision.predict(None, vision.config("qwen"))
        self.assertEqual(rows, [])
        self.assertEqual(issues, ["incomplete output"])
        payload, = chat.call_args.args
        self.assertEqual(payload["model"], "qwen3-vl:4b-instruct")
        self.assertEqual(payload["messages"][0]["images"], ["cG5n"])
        self.assertEqual(payload["options"]["temperature"], 0)

    @patch("ripecount.vision.model_info", return_value={"digest": "test-model"})
    @patch("ripecount.vision.GPUMeter")
    @patch("ripecount.vision.load")
    @patch("ripecount.vision.predict")
    def test_interrupted_benchmark_preserves_order_and_resumes(self, predict, load, meter, info):
        splits = {"val": ["v1", "v2", "v3"], "test": ["a", "b"]}
        meter.return_value.__enter__.return_value.stats.return_value = {
            "baseline_mib": 10, "peak_mib": 30, "sample_interval_ms": 10,
        }
        with TemporaryDirectory() as tmp, patch("ripecount.vision.OUTPUT", Path(tmp)):
            folder = Path(tmp)
            (folder / "manifest.json").write_text(json.dumps({"splits": splits}))
            predict.side_effect = [([], [])] * 4 + [ValueError("connection closed")]
            with self.assertRaisesRegex(ValueError, "connection closed"):
                vision.benchmark("qwen", folder)
            self.assertFalse((folder / "qwen.json").exists())
            partial = folder / "qwen.partial.json"
            self.assertEqual(list(vision.read(partial)["predictions"]), ["a"])
            info.return_value = {"digest": "other-model"}
            with self.assertRaisesRegex(ValueError, "Incompatible"):
                vision.benchmark("qwen", folder)
            info.return_value = {"digest": "test-model"}
            predict.side_effect = [([], [])] * 3 + [([], ["invalid JSON"])]
            vision.benchmark("qwen", folder)
            self.assertFalse(partial.exists())
            saved = vision.read(folder / "qwen.json")
            self.assertEqual(list(saved["predictions"]), ["a", "b"])
            self.assertEqual(saved["issues"], {"b": ["invalid JSON"]})
            self.assertEqual([c.args for c in load.call_args_list if c.args[0] == "test"],
                             [("test", "a"), ("test", "b"), ("test", "b")])
