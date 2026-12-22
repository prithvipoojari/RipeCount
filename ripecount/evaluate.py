"""Compare a fixed 512 px baseline with 640 px at a validation-selected confidence."""

import argparse
import json
import os
from pathlib import Path

from .gallery import build_gallery
from .metrics import CLASSES, evaluate
from .prepare import OUTPUT, sha256

BASELINE = 0.25
BASELINE_SIZE = 512
GRID = tuple(i / 100 for i in range(5, 81, 5))
NMS = {"iou": 0.70, "max_det": 300, "agnostic_nms": True, "rect": False}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def filter_scores(candidates, threshold):
    return {k: [item for item in v if item["score"] >= threshold] for k, v in candidates.items()}


def select_threshold(labels, predictions):
    """Choose minimum image MAE, breaking ties by distance to 0.25 then lower cutoff."""
    if not labels or labels.keys() != predictions.keys():
        raise ValueError("Validation predictions and labels must cover identical image sets")
    rows = []
    for threshold in GRID:
        selected = filter_scores(predictions, threshold)
        error = sum(abs(len(labels[k]) - len(selected[k])) for k in labels)
        rows.append({"threshold": threshold, "mae": error / len(labels)})
    best = min(rows, key=lambda r: (r["mae"], abs(round(r["threshold"] * 100) - 25), r["threshold"]))
    return best["threshold"], rows


def unpack(result):
    """Match mask contours to boxes by Ultralytics' shared instance index."""
    boxes = result.boxes
    if not len(boxes):
        return []
    if result.masks is None or len(result.masks) != len(boxes):
        raise ValueError("Expected a segmentation mask for every detection")
    items = []
    for xyxy, cls, score, poly in zip(boxes.xyxy.tolist(), boxes.cls.tolist(),
                                      boxes.conf.tolist(), result.masks.xy, strict=True):
        # A one- or two-pixel component has a detection but no usable polygon.
        contour = [round(x, 2) for x in poly.reshape(-1).tolist()] if len(poly) >= 3 else []
        items.append({
            "cls": int(cls), "score": score, "box": xyxy,
            "polygon": contour,
        })
    return items


def infer(model, folder, size, device):
    results = model.predict(
        source=str(folder.resolve()), imgsz=size, conf=0.01, device=device,
        stream=True, batch=1, save=False, verbose=False, **NMS,
    )
    return {Path(result.path).name: unpack(result) for result in results}


def run(weights, size, device, out):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    from ultralytics import YOLO

    if not weights.is_file():
        raise FileNotFoundError(f"Missing trained weights {weights}. Run python -m ripecount.train.")
    model = YOLO(str(weights))
    if model.task != "segment" or model.names != dict(enumerate(CLASSES)):
        raise ValueError("Use a RipeCount checkpoint with the expected class order")
    manifest = read(OUTPUT / "manifest.json")
    val = read(OUTPUT / "val.json")
    if set(val) != set(manifest["splits"]["val"]) or set(val) & set(manifest["splits"]["test"]):
        raise ValueError("Invalid validation split")
    out.mkdir(exist_ok=True, parents=True)
    validation_images = OUTPUT / "images/val"
    initial = infer(model, validation_images, BASELINE_SIZE, device)
    initial_threshold, initial_sweep = select_threshold(val, initial)
    candidates = initial if size == BASELINE_SIZE else infer(model, validation_images, size, device)
    threshold, sweep = select_threshold(val, candidates)
    selection = {
        "weights_sha256": sha256(weights), "manifest_sha256": sha256(OUTPUT / "manifest.json"),
        "baseline_size": BASELINE_SIZE, "baseline": BASELINE, "nms": NMS,
        "baseline_best_threshold": initial_threshold, "baseline_validation": initial_sweep,
        "size": size, "selected": threshold, "validation": sweep,
    }
    save(out / "selection.json", selection)
    print(f"Frozen {size}px threshold {threshold:.2f} on {len(val)} validation images", flush=True)

    # Read test labels only after the entire comparison has been specified.
    test = read(OUTPUT / "test.json")
    if set(test) != set(manifest["splits"]["test"]):
        raise ValueError("Test labels disagree with the split manifest")
    report = {}
    for name, pixels, cutoff in (("baseline", BASELINE_SIZE, BASELINE), ("improved", size, threshold)):
        candidates = infer(model, OUTPUT / "images/test", pixels, device)
        predictions = filter_scores(candidates, cutoff)
        report[name] = evaluate(test, predictions)
        save(out / f"{name}.json", predictions)
        print(name, report[name]["counts"], "kappa", report[name]["kappa"])
    save(out / "metrics.json", report)
    build_gallery(test, predictions, OUTPUT / "images/test", out / "gallery")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runs/nano/weights/best.pt"))
    parser.add_argument("--size", type=int, default=640)
    parser.add_argument("--device", default="0")
    parser.add_argument("--out", type=Path, default=Path("runs/eval"))
    run(**vars(parser.parse_args()))
