import json
import unittest
from importlib.util import find_spec
from unittest.mock import Mock

from ripecount import sam


class SamTests(unittest.TestCase):
    def test_sampling_ignores_file_and_label_order(self):
        truth = {"c": [], "b": [], "a": []}
        sample = sam.select_images(truth, 2)
        self.assertEqual(len(set(sample)), 2)
        self.assertEqual(sample, sam.select_images({"a": [1], "b": [], "c": []}, 2))
        self.assertEqual(set(sam.select_images(truth, 0)), set(truth))
        with self.assertRaises(ValueError):
            sam.select_images(truth, -1)

    def test_pooled_rates_and_empty_images(self):
        misses = sam.score_image([{}, {}], [])
        extras = sam.score_image([], [{}])
        self.assertIsNone(sam.summarize([misses])["precision"])
        self.assertIsNone(sam.summarize([extras])["recall"])
        summary = sam.summarize([misses, extras, {"matches": 2, "add": 0, "delete": 0}])
        self.assertEqual(summary["precision"], 2 / 3)
        self.assertEqual(summary["recall"], 0.5)
        self.assertEqual(summary["fixes"], 3)


@unittest.skipUnless(find_spec("pycocotools"), "Install pycocotools for COCO mask tests.")
class MaskTests(unittest.TestCase):
    def test_half_overlap_qualifies_and_duplicate_is_deleted(self):
        import numpy as np

        label = {"polygon": [0, 0, 4, 0, 4, 2, 0, 2]}
        half = np.array([[1, 1, 0, 0], [1, 1, 0, 0]], dtype=bool)
        actual, proposals = sam.encode_masks([label], [half, half], (2, 4))
        self.assertEqual(sam.score_image(actual, proposals), {"matches": 1, "add": 0, "delete": 1})
        half[0, 0] = False
        self.assertEqual(sam.score_image(*sam.encode_masks([label], [half], (2, 4))),
                         {"matches": 0, "add": 1, "delete": 1})
        with self.assertRaises(ValueError):
            sam.encode_masks([label], [half], (4, 2))

    def test_disjoint_parts_stay_one_fruit_and_prelabels_round_trip(self):
        import numpy as np
        from pycocotools import mask as coco

        label = {"segments": [[0, 0, 1, 0, 1, 2, 0, 2], [3, 0, 4, 0, 4, 2, 3, 2]]}
        mask = np.array([[1, 0, 0, 1], [1, 0, 0, 1]], dtype=bool)
        actual, _ = sam.encode_masks([label], [], (2, 4))
        np.testing.assert_array_equal(coco.decode(actual[0]), mask)
        predictor, result = Mock(), Mock(orig_shape=(2, 4))
        predictor.return_value = [result]
        result.masks.data.cpu.return_value.numpy.return_value = [mask]
        result.boxes.conf.tolist.return_value = [0.8]
        score, proposals = sam.prelabel(predictor, "test.jpg", [label])
        predictor.assert_called_once_with(text=["tomato"])
        self.assertEqual(score, {"matches": 1, "add": 0, "delete": 0})
        rle = json.loads(json.dumps(proposals))[0]["segmentation"]
        np.testing.assert_array_equal(coco.decode(rle), mask)
