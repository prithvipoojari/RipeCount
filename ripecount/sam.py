"""Score SAM 3 pre-labels on a fixed, held-out sample at mask IoU >= 0.50."""

import argparse
import json
import os
import random
from pathlib import Path

from .metrics import match_iou
from .prepare import sha256


PROMPT = "tomato"
SEED = 42
CONF = 0.25
SIZE = 1008
NMS_IOU = 0.70


def select_images(truth, limit):
    if not truth or limit < 0:
        raise ValueError("Provide a nonempty test set and a nonnegative image limit.")
    names = sorted(truth)
    random.Random(SEED).shuffle(names)
    return names[:limit] if limit else names


def encode_masks(labels, masks, shape):
    """Union the pieces of each fruit, preserving separate touching instances."""
    import numpy as np
    from pycocotools import mask as coco

    height, width = shape
    actual = []
    for label in labels:
        parts = label.get("segments") or [label["polygon"]]
        actual.append(coco.merge(coco.frPyObjects(parts, height, width)))

    predictions = []
    for mask in masks:
        if mask.shape != (height, width):
            raise ValueError("SAM masks must be aligned to the original photo.")
        predictions.append(coco.encode(np.asfortranarray(mask, dtype=np.uint8)))
    return actual, predictions


def pair_masks(actual, predictions):
    """COCO returns detection rows. Our matcher expects reference rows."""
    if not actual or not predictions:
        return []
    from pycocotools import mask as coco

    ious = coco.iou(predictions, actual, [0] * len(actual))
    return match_iou(ious.T.tolist(), threshold=0.5)


def score_image(actual, predictions):
    pairs = pair_masks(actual, predictions)
    return {
        "matches": len(pairs),
        "add": len(actual) - len(pairs),
        "delete": len(predictions) - len(pairs),
    }


def summarize(scores):
    matches = sum(s["matches"] for s in scores)
    add = sum(s["add"] for s in scores)
    delete = sum(s["delete"] for s in scores)
    actual, proposals = matches + add, matches + delete
    return {
        "images": len(scores),
        "actual": actual,
        "proposals": proposals,
        "matches": matches,
        "precision": matches / proposals if proposals else None,
        "recall": matches / actual if actual else None,
        "add": add,
        "delete": delete,
        "fixes": add + delete,
    }


def prelabel(predictor, path, labels):
    predictor.reset_image()
    predictor.set_image(str(path))
    result, = predictor(text=[PROMPT])
    masks = [] if result.masks is None else result.masks.data.cpu().numpy()
    actual, proposals = encode_masks(labels, masks, result.orig_shape)
    score = score_image(actual, proposals)
    scores = [] if result.boxes is None else result.boxes.conf.tolist()
    # COCO's compressed run lengths are bytes in Python, ASCII strings in JSON.
    encoded = [
        {"segmentation": {"size": rle["size"], "counts": rle["counts"].decode("ascii")},
         "score": confidence}
        for rle, confidence in zip(proposals, scores, strict=True)
    ]
    return score, encoded


def table(summary):
    def rate(value):
        return f"{value:.1%}" if value is not None else "undefined"

    return (
        f"SAM 3, prompt \"{PROMPT}\", confidence {CONF}, mask IoU >= 0.50\n\n"
        "| Images | Labels | Proposals | Matches | Precision | Recall | Add | Delete | Fixes |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n"
        f"| {summary['images']} | {summary['actual']} | {summary['proposals']} | "
        f"{summary['matches']} | {rate(summary['precision'])} | {rate(summary['recall'])} | "
        f"{summary['add']} | {summary['delete']} | {summary['fixes']} |\n\n"
        "Fixes count mask additions and deletions. Boundary review and ripeness grading remain.\n"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--weights", type=Path, default=Path("sam3.pt"))
    parser.add_argument("--out", type=Path, default=Path("runs/sam"))
    parser.add_argument("--limit", type=int, default=20, help="Use 0 for the entire test split.")
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    args = parser.parse_args()
    if not args.weights.is_file():
        parser.error("Request access at https://huggingface.co/facebook/sam3 and download sam3.pt.")
    truth = json.loads((args.data / "test.json").read_text(encoding="utf-8"))
    names = select_images(truth, args.limit)

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    import torch
    import ultralytics
    from PIL import Image
    from ultralytics.models.sam import SAM3SemanticPredictor

    checkpoint_hash = sha256(args.weights)
    predictor = SAM3SemanticPredictor(overrides={
        "model": str(args.weights), "task": "segment", "mode": "predict",
        "conf": CONF, "iou": NMS_IOU, "imgsz": SIZE, "device": args.device,
        "save": False, "verbose": False,
    })
    scores, proposals, reference = {}, {}, {}
    for index, name in enumerate(names, start=1):
        print(f"[{index}/{len(names)}] {name}", flush=True)
        path = args.data / "images" / "test" / name
        scores[name], proposals[name] = prelabel(predictor, path, truth[name])
        # Retain the mask canvas even for a photo with zero proposals.
        with Image.open(path) as image:
            reference[name] = {"shape": [image.height, image.width], "labels": truth[name]}

    summary = summarize(list(scores.values()))
    report = {
        "prompt": PROMPT, "confidence": CONF, "size": SIZE, "mask_iou": 0.5, "seed": SEED,
        "box_nms_iou": NMS_IOU, "weights_sha256": checkpoint_hash,
        "ultralytics": ultralytics.__version__, "torch": str(torch.__version__),
        "dtype": str(predictor.torch_dtype), "device": str(predictor.device),
        "summary": summary, "per_image": scores,
    }
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "prelabels.json").write_text(json.dumps(proposals), encoding="utf-8")
    (args.out / "reference.json").write_text(json.dumps(reference), encoding="utf-8")
    (args.out / "results.md").write_text(table(summary), encoding="utf-8")
    print(table(summary))


if __name__ == "__main__":
    main()
