"""Recompute the checked-in results without downloading photos or running inference."""

from importlib.util import find_spec
from pathlib import Path
import unittest

from ripecount import sam
from ripecount.edge import summarize
from ripecount.report import tables
from ripecount.metrics import evaluate
from ripecount.evaluate import filter_scores, read
from ripecount.warehouse import prepare, preview


ROOT = Path(__file__).resolve().parents[1] / "results"


@unittest.skipUnless((ROOT / "selection.json").exists(), "No reference run in the Colab source bundle")
class PublishedRunTests(unittest.TestCase):
    def test_recalculate_both_test_scores(self):
        expected = read(ROOT / "metrics.json")
        selection = read(ROOT / "selection.json")
        truth = read(ROOT / "reference.json")
        self.assertEqual(sorted(truth), read(ROOT / "manifest.json")["splits"]["test"])
        self.assertEqual(len(truth), 161)
        self.assertEqual(sum(map(len, truth.values())), 1996)
        for setting, threshold in (("baseline", "baseline"), ("improved", "selected")):
            predictions = read(ROOT / f"{setting}.json")
            self.assertEqual(filter_scores(predictions, selection[threshold]), predictions)
            self.assertEqual(evaluate(truth, predictions), expected[setting])

    def test_photo_errors_and_net_shortfall_in_readme(self):
        truth = read(ROOT / "reference.json")
        readme = (ROOT.parent / "README.md").read_text(encoding="utf-8")
        for setting, over, under in (("baseline", 193, 262), ("improved", 102, 260)):
            with self.subTest(setting=setting):
                predictions = read(ROOT / f"{setting}.json")
                differences = [len(predictions[k]) - len(labels) for k, labels in truth.items()]
                self.assertEqual(sum(d for d in differences if d > 0), over)
                self.assertEqual(sum(-d for d in differences if d < 0), under)
                counts = evaluate(truth, predictions)["counts"]["overall"]
                self.assertAlmostEqual(counts["mae"], (over + under) / 161)
                self.assertAlmostEqual(counts["bias_pct"], 100 * (over - under) / 1996)
                self.assertIn(f"{over} + {under} = {over + under} | {under} − {over} = {under - over}", readme)

    def test_markdown_and_gallery_are_from_the_same_run(self):
        metrics = read(ROOT / "metrics.json")
        report = tables(read(ROOT / "selection.json"), metrics)
        self.assertIn(report, (ROOT.parent / "README.md").read_text(encoding="utf-8"))
        self.assertEqual(read(ROOT / "gallery/gallery.json"), metrics["improved"]["failures"][:12])
        self.assertEqual(sum(read(ROOT / "gallery/summary.json").values()), 12)

    def test_onnx_summary_covers_the_same_held_out_images(self):
        rows = read(ROOT / "edge.json")["rows"]
        self.assertEqual([(r["model"], r["size"]) for r in rows],
                         [("nano", 416), ("nano", 640), ("small", 416), ("small", 640)])
        labels = read(ROOT / "reference.json")
        for row in rows:
            self.assertEqual([s["image"] for s in row["samples"]], sorted(labels))
            for sample in row["samples"]:
                self.assertEqual(sample["actual"], len(labels[sample["image"]]))
            for key, value in summarize(row["samples"]).items():
                self.assertAlmostEqual(value, row[key])

    def test_summary_matches_model_totals(self):
        stats = read(ROOT / "metrics.json")["improved"]
        db = preview(*prepare(ROOT / "improved.json"))
        self.addCleanup(db.close)
        row = db.execute(
            "SELECT sum(photos), sum(total), sum(unripe), sum(half_ripe), sum(ripe) FROM block_daily"
        ).fetchone()
        totals = tuple(stats["counts"][k]["predicted"] for k in ("overall", "unripe", "half-ripe", "ripe"))
        self.assertEqual(row, (stats["images"], *totals))

    @unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools for mask verification")
    def test_sam_sample_and_mask_matches(self):
        report = read(ROOT / "sam/results.json")
        reference = read(ROOT / "sam/reference.json")
        proposals = read(ROOT / "sam/prelabels.json")
        test = read(ROOT / "reference.json")
        names = sam.select_images(test, 20)
        self.assertEqual(list(reference), names)
        self.assertEqual(list(proposals), names)
        self.assertEqual((report["prompt"], report["confidence"], report["mask_iou"]), ("tomato", 0.25, 0.5))
        scores = {}
        for name in names:
            labels, shape = reference[name]["labels"], reference[name]["shape"]
            self.assertEqual([{"cls": x["cls"], "box": x["box"]} for x in labels], test[name])
            actual, _ = sam.encode_masks(labels, [], shape)
            masks = []
            for item in proposals[name]:
                self.assertGreaterEqual(item["score"], report["confidence"])
                mask = item["segmentation"]
                self.assertEqual(mask["size"], shape)
                masks.append({"size": shape, "counts": mask["counts"].encode("ascii")})
            scores[name] = sam.score_image(actual, masks)
        self.assertEqual(scores, report["per_image"])
        self.assertEqual(sam.summarize(list(scores.values())), report["summary"])
        self.assertIn(sam.table(report["summary"]).strip(), (ROOT.parent / "README.md").read_text("utf-8"))
