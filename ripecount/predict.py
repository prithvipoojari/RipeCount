"""Run a trained segmentation model on one new photo and save its overlay and counts."""

import argparse
import os
from collections import Counter
from pathlib import Path

from .evaluate import read, save, unpack
from .metrics import CLASSES
from .prepare import sha256


def predict(image, weights, selection, out, device):
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    from ultralytics import YOLO

    config = read(selection)
    if sha256(weights) != config["weights_sha256"]:
        raise ValueError("The validation threshold belongs to a different checkpoint")
    if not image.is_file() or image.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
        raise ValueError("Supply one local JPEG, PNG or WebP photo")
    out.mkdir(exist_ok=True, parents=True)
    overlay = out / f"{image.stem}-overlay.jpg"
    result, = YOLO(str(weights)).predict(
        source=str(image.resolve()), conf=config["selected"], imgsz=config["size"],
        device=device, verbose=False, save=False, **config["nms"],
    )
    items = unpack(result)
    result.save(filename=str(overlay))
    save(out / f"{image.stem}.json", {image.name: items})
    counts = Counter(CLASSES[obj["cls"]] for obj in items)
    print(f"{len(items)} visible tomatoes | " + " | ".join(f"{name} {counts[name]}" for name in CLASSES))
    print(overlay)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--weights", type=Path, default=Path("runs/nano/weights/best.pt"))
    parser.add_argument("--selection", type=Path, default=Path("runs/eval/selection.json"))
    parser.add_argument("--out", type=Path, default=Path("runs/photos"))
    parser.add_argument("--device", default="cpu")
    predict(**vars(parser.parse_args()))
