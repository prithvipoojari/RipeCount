"""Small in-memory cases for conversion and validation-only model selection."""

import unittest
from types import SimpleNamespace

from ripecount.prepare import categories, convert, split_names
from ripecount.evaluate import filter_scores, select_threshold, unpack


class ConversionTests(unittest.TestCase):
    def test_separate_official_test_and_repeatable_validation(self):
        training = [f"{i}.jpg" for i in range(643)]
        split = split_names(training, ["held-out.jpg"])
        self.assertEqual(split, split_names(training[::-1], ["held-out.jpg"]))
        self.assertEqual(split["test"], ["held-out.jpg"])
        self.assertEqual(len(split["val"]), 129)
        self.assertEqual(sorted(split["train"] + split["val"]), sorted(training))
        with self.assertRaises(ValueError):
            split_names(training, ["9.jpg"])

    def test_coco_ids_do_not_determine_grade(self):
        coco = {"categories": [
            {"id": 87, "name": "b_half_ripened"}, {"id": 4, "name": "l_fully_ripened"},
            {"id": 1, "name": "l_half_ripened"}, {"id": 33, "name": "b_green"},
        ]}
        self.assertEqual(categories(coco), {87: 1, 4: 2, 1: 1, 33: 0})

    def test_independent_axes_and_clipping(self):
        ann = {"category_id": 4, "bbox": [20, 5, 82, 35],
               "segmentation": [[20, 5, 101, 30, 22, 40]]}
        obj, row = convert(ann, {4: 2}, (100, 50), (50, 25))
        self.assertEqual(obj, {"cls": 2, "box": [10, 2.5, 50, 20], "polygon": [10, 2.5, 50, 15, 11, 20]})
        self.assertEqual(list(map(float, row.split())), [2, .2, .1, 1, .6, .22, .8])

    def test_no_silent_split_or_loss_of_instances(self):
        for bad in ([], [[0, 1, 2, 3]], [[0, 0, 1, 0, 1, 1]] * 2, [[0, 1, 2, float("nan"), 1, 0]]):
            ann = {"category_id": 4, "bbox": [0, 0, 1, 1], "segmentation": bad}
            with self.assertRaises(ValueError):
                convert(ann, {4: 2}, (10, 10), (10, 10))


class SelectionTests(unittest.TestCase):
    def test_aggregate_cancellation_does_not_win(self):
        labels = {"one": [{}], "two": [{}]}
        predictions = {"one": [{"score": .1}, {"score": .9}], "two": []}
        selected, rows = select_threshold(labels, predictions)
        self.assertEqual(selected, .25)
        self.assertEqual(rows[0]["mae"], 1)
        self.assertEqual(min(r["mae"] for r in rows), .5)

    def test_threshold_inclusive_and_empties_preserved(self):
        labels = {"one": [{}], "two": []}
        preds = {"one": [{"score": .2}], "two": [{"score": .16}]}
        self.assertEqual(select_threshold(labels, preds)[0], .2)
        self.assertEqual(filter_scores(preds, .2), {"one": [{"score": .2}], "two": []})
        self.assertEqual(unpack(SimpleNamespace(boxes=[])), [])
        with self.assertRaises(ValueError):
            select_threshold(labels, {"one": []})

    def test_missing_mask_is_an_error(self):
        with self.assertRaises(ValueError):
            unpack(SimpleNamespace(boxes=[{}], masks=None))
