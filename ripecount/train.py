"""Fine-tune a pretrained YOLO11 segmentation model. The test split is never used here."""

import argparse
import json
import os
from pathlib import Path

from .prepare import OUTPUT, sha256

MODELS = {"nano": "yolo11n-seg.pt", "small": "yolo11s-seg.pt"}


def train(variant, epochs=10, size=512, batch=8, device="0", workers=0):
    yaml = OUTPUT / "tomato.yaml"
    run = Path("runs") / variant
    if not yaml.is_file():
        raise FileNotFoundError("Run python -m ripecount.prepare first")
    if (run / "weights" / "best.pt").exists():
        raise FileExistsError(f"Move {run} aside before starting a fresh experiment.")
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    os.environ.setdefault("YOLO_AUTOINSTALL", "false")
    import torch
    import ultralytics
    from ultralytics import YOLO

    model = YOLO(MODELS[variant])
    # Hue changes can turn a correct ripeness label into a wrong one.
    model.train(
        data=str(yaml.resolve()), epochs=epochs, batch=batch, imgsz=size,
        device=device, workers=workers, seed=42, deterministic=True, patience=0,
        project=str(run.resolve().parent), name=variant, exist_ok=True,
        hsv_h=0.0, hsv_s=0.25, hsv_v=0.2, close_mosaic=min(3, epochs // 3),
        plots=False, save=True, val=True, split="val", verbose=False,
    )
    best = run / "weights" / "best.pt"
    meta = {
        "model": MODELS[variant], "epochs": epochs, "size": size, "batch": batch,
        "weights_sha256": sha256(best), "manifest_sha256": sha256(OUTPUT / "manifest.json"),
        "ultralytics": ultralytics.__version__, "torch": str(torch.__version__),
        "device": torch.cuda.get_device_name() if device != "cpu" else "cpu",
    }
    (run / "experiment.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("Selected by validation fitness", best)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=MODELS, default="nano")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--size", type=int, default=512)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--device", default="0", help="CUDA index or cpu")
    parser.add_argument("--workers", type=int, default=0, help="0 avoids Windows spawn overhead")
    train(**vars(parser.parse_args()))
