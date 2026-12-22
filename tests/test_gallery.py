import csv
import json
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

from ripecount.gallery import build_gallery, refresh


class GalleryTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.out = self.root / "gallery"

    def test_perfect_results_do_not_invent_failures(self):
        counts = build_gallery({"a": []}, {"a": []}, self.root, self.out)
        self.assertEqual(sum(counts.values()), 0)
        self.assertTrue((self.out / "index.html").exists())

    def test_bad_csv_categories_are_rejected(self):
        build_gallery({"a": []}, {"a": []}, self.root, self.out)
        path = self.out / "categories.csv"
        for rows in ["a,unkown,", "a,other,\na,edge,", "a,other,oops,comma"]:
            path.write_text("image,category,note\n" + rows, encoding="utf-8")
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                refresh(self.out)

    @unittest.skipUnless(find_spec("PIL"), "Image rendering requires Pillow")
    def test_rank_limit_review_and_rerender(self):
        from PIL import Image

        fruit = {"cls": 1, "box": [25, 25, 45, 45]}
        truth = {"a.jpg": [fruit], "b.jpg": [fruit, fruit]}
        preds = {"a.jpg": [], "b.jpg": []}
        for name in truth:
            Image.new("RGB", (80, 80), "white").save(self.root / name)
        counts = build_gallery(truth, preds, self.root, self.out, limit=1)
        self.assertEqual(counts["unreviewed"], 1)
        with (self.out / "categories.csv").open(encoding="utf-8", newline="") as stream:
            self.assertEqual(list(csv.DictReader(stream)), [
                {"image": "b.jpg", "category": "unreviewed", "note": ""}
            ])
        self.assertNotEqual((self.out / "1-labels.jpg").read_bytes(),
                            (self.out / "1-model.jpg").read_bytes())
        (self.out / "categories.csv").write_text(
            "image,category,note\nb.jpg,occluded,<leaf>\n", encoding="utf-8"
        )
        self.assertEqual(refresh(self.out)["occluded"], 1)
        counts = build_gallery(truth, preds, self.root, self.out)
        self.assertEqual(counts["occluded"], 1)
        self.assertEqual(counts["unreviewed"], 1)
        self.assertEqual(sum(counts.values()), 2)
        self.assertEqual(json.loads((self.out / "summary.json").read_text()), counts)
        html = (self.out / "index.html").read_text(encoding="utf-8")
        self.assertIn("&lt;leaf&gt;", html)
        self.assertIn("CC BY-NC-SA 4.0", html)
