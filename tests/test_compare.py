"""Replay the three-way comparison from predictions, without CUDA or Ollama."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from ripecount.compare import read_runs, summarize, table
from ripecount.evaluate import read


def run(predictions, times, peak=500):
    return {
        "predictions": predictions,
        "latency_ms": times,
        "gpu": {"baseline_mib": 100, "peak_mib": peak, "sample_interval_ms": 10},
    }


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        green = {"cls": 0, "box": [0, 0, 10, 10]}
        red = {"cls": 2, "box": [20, 0, 30, 10]}
        self.truth = {"a": [green, red], "b": [], "c": [{**green, "cls": 1}]}
        self.yolo = run({**self.truth, "c": []}, {"a": 10, "b": 20, "c": 30})
        self.qwen = run({"a": [], "b": [], "c": []}, {"a": 91, "b": 60, "c": 80}, 1500)
        self.qwen["issues"] = {"a": ["invalid output"]}
        self.crops = run({"a": [{**green, "cls": 2}, red], "b": [], "c": []},
                         {"c": 0, "b": 0, "a": 200}, 1200)

    def compare(self):
        return summarize(self.truth, self.yolo, self.qwen, self.crops)

    def test_crop_grading_changes_agreement_without_changing_localization(self):
        rows = self.compare()
        yolo, hybrid = rows["yolo"], rows["hybrid"]
        self.assertEqual(yolo["counts"]["overall"], hybrid["counts"]["overall"])
        self.assertEqual(hybrid["counts"]["overall"]["mae"], 1 / 3)
        self.assertEqual(hybrid["counts"]["ripe"]["mae"], 1 / 3)
        self.assertEqual(hybrid["precision"], 1)
        self.assertEqual(hybrid["recall"], 2 / 3)
        self.assertEqual(yolo["agreement"], 1)
        self.assertEqual(hybrid["correct"], 1)
        self.assertEqual(hybrid["agreement"], 0.5)
        self.assertEqual(hybrid["kappa"], 0)
        self.assertEqual(hybrid["paired_grades"], {
            "both_correct": 1, "both_wrong": 0, "fixed_by_qwen": 0, "broken_by_qwen": 1,
        })
        self.assertEqual(hybrid["review"], {
            "all_disagreements": 1, "matched_disagreements": 1, "both_wrong_on_disagreement": 0,
        })

    def test_review_queue_includes_unmatched_detections(self):
        self.yolo["predictions"]["a"] = [dict(self.truth["a"][0], cls=1), self.truth["a"][1]]
        self.yolo["predictions"]["b"] = [self.truth["a"][0]]
        self.crops["predictions"]["b"] = [dict(self.truth["a"][0], cls=2)]
        self.assertEqual(self.compare()["hybrid"]["review"], {
            "all_disagreements": 2, "matched_disagreements": 1, "both_wrong_on_disagreement": 1,
        })

    def test_serial_time_is_paired_by_name_and_peaks_are_separate(self):
        self.yolo["issues"] = {"a": ["flagged"]}
        self.crops["issues"] = {"a": ["fallback"], "c": ["flagged"]}
        hybrid = self.compare()["hybrid"]
        # Per-image sums are 210, 20, 30. Adding the two medians would give 20.
        self.assertEqual(hybrid["median_ms"], 30)
        self.assertEqual(hybrid["p95_ms"], 210)
        self.assertEqual(hybrid["peak_mib"], 1200)
        self.assertEqual(hybrid["issue_images"], 2)

    def test_p95_uses_nearest_rank(self):
        truth = {str(i): [] for i in range(1, 21)}
        sample = run(truth, {name: int(name) for name in truth})
        rows = summarize(truth, sample, sample, sample)
        self.assertEqual(rows["yolo"]["p95_ms"], 19)
        self.assertEqual(rows["hybrid"]["p95_ms"], 38)

    def test_empty_outputs_are_scored_including_flagged_photos(self):
        rows = self.compare()
        qwen = rows["qwen"]
        self.assertEqual(qwen["images"], 3)
        self.assertEqual(qwen["issue_images"], 1)
        self.assertEqual(qwen["counts"]["overall"]["mae"], 1)
        self.assertEqual(qwen["recall"], 0)
        for key in ("agreement", "precision", "kappa"):
            self.assertIsNone(qwen[key])
        self.assertIn("0 / 0 | — | — |", table(rows))

    def test_wrong_photo_set_and_reordered_crops_rejected(self):
        for key in ("predictions", "latency_ms"):
            self.qwen[key]["other"] = self.qwen[key].pop("c")
            with self.assertRaises(ValueError):
                self.compare()
            self.qwen[key]["c"] = self.qwen[key].pop("other")
        self.crops["predictions"]["a"].reverse()
        with self.assertRaisesRegex(ValueError, "preserve YOLO boxes"):
            self.compare()

    def test_reject_invalid_measurements(self):
        for ms in (-1, False, float("inf"), float("nan")):
            self.crops["latency_ms"]["a"] = ms
            with self.assertRaisesRegex(ValueError, "latency"):
                self.compare()
        self.crops["latency_ms"]["a"] = 200
        self.qwen["gpu"]["peak_mib"] = 10
        with self.assertRaisesRegex(ValueError, "GPU"):
            self.compare()

    def test_refuse_mixed_runs_or_stale_outputs(self):
        self.crops["metadata"] = {"digest": "different"}
        with self.assertRaisesRegex(ValueError, "digest"):
            self.compare()
        self.yolo["metadata"] = {"manifest_sha256": "other"}
        with self.assertRaisesRegex(ValueError, "manifests"):
            self.compare()
        with TemporaryDirectory() as folder:
            (Path(folder) / "crops.partial.json").touch()
            with self.assertRaisesRegex(ValueError, "incomplete"):
                read_runs(Path(folder))


ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "results" / "bench"


@unittest.skipUnless((BENCH / "summary.json").exists(), "No published three-way benchmark")
class PublishedComparisonTests(unittest.TestCase):
    def test_saved_metrics_and_readme(self):
        truth = read(ROOT / "results" / "reference.json")
        yolo, qwen, crops = read_runs(BENCH)
        rows = summarize(truth, yolo, qwen, crops)
        self.assertEqual(rows, read(BENCH / "summary.json"))
        original = read(ROOT / "results" / "improved.json")
        self.assertEqual(yolo["predictions"], {
            name: [{k: r[k] for k in ("box", "cls", "score")} for r in detections]
            for name, detections in original.items()
        })
        paired = rows["hybrid"]["paired_grades"]
        self.assertEqual(sum(paired.values()), rows["yolo"]["matches"])
        self.assertEqual(paired["fixed_by_qwen"] - paired["broken_by_qwen"],
                         rows["hybrid"]["correct"] - rows["yolo"]["correct"])
        selected = read(ROOT / "results" / "metrics.json")["improved"]
        for key in ("counts", "confusion"):
            self.assertEqual(rows["yolo"][key], selected[key])
        self.assertIn(table(rows), (ROOT / "README.md").read_text(encoding="utf-8"))
