"""Small, hand-computable examples for every grower-facing quantity."""

import json
import unittest

from ripecount.metrics import box_iou, cohen_kappa, evaluate, match_iou


def fruit(cls, x=0):
    return {"cls": cls, "box": [x, 0, x + 10, 10]}


class MatchingTests(unittest.TestCase):
    def test_continuous_box_iou(self):
        square = [0, 0, 10, 10]
        self.assertEqual(box_iou(square, square), 1)
        self.assertEqual(box_iou(square, [10, 0, 20, 10]), 0)
        self.assertAlmostEqual(box_iou(square, [5, 0, 15, 10]), 1 / 3)
        self.assertEqual(box_iou(square, [0, 0, 5, 10]), 0.5)

    def test_inclusive_cutoff_and_one_to_one(self):
        self.assertEqual(match_iou([[0.5, 0.49], [0.4, 0.49999]]), [(0, 0)])
        self.assertEqual(match_iou([[0.75, 0.99]]), [(0, 1)])
        self.assertEqual(match_iou([[0.75], [0.99]]), [(1, 0)])
        self.assertEqual(match_iou([[1, 1], [1, 1]]), [(0, 0), (1, 1)])
        self.assertEqual(match_iou([]), [])
        self.assertEqual(match_iou([[], []]), [])

    def test_cluster_can_require_reassignment(self):
        # Greedily keeping the first pair at 0.90 would lose the second fruit.
        self.assertEqual(match_iou([[0.90, 0.8], [0.65, 0.25]]), [(0, 1), (1, 0)])

    def test_overlapping_fruit_match_once_even_when_grades_disagree(self):
        # The middle prediction can match either fruit. The left one can only match the first.
        truth = {"cluster": [fruit(0, 3), fruit(2, 7)]}
        guesses = {"cluster": [fruit(0, 4), fruit(2, 0)]}
        result = evaluate(truth, guesses)
        self.assertEqual((result["matches"], result["missed"], result["extra"]), (2, 0, 0))
        self.assertEqual(result["confusion"], [[0, 0, 1], [0, 0, 0], [1, 0, 0]])
        self.assertEqual(result["counts"]["overall"]["mae"], 0)

    def test_invalid_inputs(self):
        for box in ([0, 0, 1], [0, 1, 2, 1], [10, 0, 0, 10], [0, 0, float("inf"), 1]):
            with self.subTest(box=box), self.assertRaises(ValueError):
                box_iou(box, [0, 0, 1, 1])
        for matrix in ([[0.1], []], [[-0.1]], [[1.01]], [[float("nan")]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                match_iou(matrix)
        with self.assertRaises(ValueError):
            match_iou([], threshold=1.1)


class AgreementTests(unittest.TestCase):
    def test_kappa(self):
        self.assertEqual(cohen_kappa([[5, 0], [0, 1]]), 1)
        self.assertEqual(cohen_kappa([[2, 2], [3, 3]]), 0)
        self.assertEqual(cohen_kappa([[0, 4], [4, 0]]), -1)
        self.assertAlmostEqual(cohen_kappa([[4, 1], [2, 3]]), 0.4)
        self.assertIsNone(cohen_kappa([[0, 0], [0, 0]]))
        self.assertIsNone(cohen_kappa([[0, 0], [0, 3]]))
        for matrix in ([], [[1, 2]], [[-1]], [[0.5]]):
            with self.subTest(matrix=matrix), self.assertRaises(ValueError):
                cohen_kappa(matrix)

    def test_class_blind_matching_keeps_wrong_grades(self):
        truth = {"a": [fruit(0), fruit(1, 20), fruit(2, 40), fruit(2, 60)]}
        preds = {"a": [fruit(2, 40), fruit(2), fruit(1, 20), fruit(0, 80)]}
        result = evaluate(truth, preds)
        self.assertEqual(result["matches"], 3)
        self.assertEqual((result["missed"], result["extra"]), (1, 1))
        self.assertEqual(result["confusion"], [[0, 0, 1], [0, 1, 0], [0, 0, 1]])
        self.assertEqual(result["kappa"], 0.5)
        self.assertEqual(result["counts"]["overall"]["mae"], 0)
        self.assertEqual(result["failures"][0]["misgraded"], 1)


class CountTests(unittest.TestCase):
    def test_cancellation_and_empty_images(self):
        truth = {"a": [fruit(0), fruit(2, 20)], "b": [], "c": []}
        preds = {"a": [fruit(2, 20)], "b": [fruit(2)], "c": []}
        result = evaluate(truth, preds)
        counts = result["counts"]
        self.assertEqual(result["images"], 3)
        self.assertEqual(counts["overall"]["percent_error"], 0)
        self.assertEqual(counts["overall"]["mae"], 2 / 3)
        self.assertEqual(counts["unripe"]["mae"], 1 / 3)
        self.assertEqual(counts["unripe"]["bias_pct"], -100)
        self.assertEqual(counts["unripe"]["percent_error"], 100)
        self.assertEqual(counts["ripe"]["bias_pct"], 100)
        self.assertEqual(counts["ripe"]["predicted"], 2)
        self.assertEqual(counts["ripe"]["actual"], 1)
        self.assertIsNone(counts["half-ripe"]["percent_error"])
        self.assertEqual([row["image"] for row in result["failures"]], ["a", "b"])
        json.dumps(result, allow_nan=False)

    def test_without_labels(self):
        result = evaluate({"a": []}, {"a": [fruit(0)]})
        self.assertEqual(result["extra"], 1)
        self.assertEqual(result["counts"]["overall"]["mae"], 1)
        self.assertIsNone(result["counts"]["overall"]["percent_error"])
        self.assertIsNone(result["kappa"])

    def test_failure_ranking(self):
        truth = {"c": [fruit(0), fruit(1, 20)], "a": [fruit(0)], "b": [fruit(0)]}
        preds = {"a": [], "b": [fruit(0), fruit(0, 20), fruit(0, 40)], "c": [fruit(2)]}
        rows = evaluate(truth, preds)["failures"]
        self.assertEqual([row["image"] for row in rows], ["b", "c", "a"])
        self.assertEqual([row["abs_error"] for row in rows], [2, 1, 1])

    def test_bad_data_does_not_disappear(self):
        for truth, preds in (({}, {}), ({"x": []}, {}), ({"x": []}, {"y": []})):
            with self.assertRaises(ValueError):
                evaluate(truth, preds)
        for item in (fruit(-1), fruit(True), fruit(3), fruit(1) | {"score": float("nan")}, {}):
            with self.subTest(item=item), self.assertRaises(ValueError):
                evaluate({"x": []}, {"x": [item]})
