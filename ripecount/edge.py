"""Export four static ONNX models and measure batch-one CPU latency and count MAE."""

import argparse
import json
import math
import os
import platform
import shutil
import statistics
import tempfile
import time
from pathlib import Path


SIZES = (416, 640)
WARMUPS = 3
PREDICT = {
    "conf": 0.25, "iou": 0.7, "agnostic_nms": True, "max_det": 300,
    "device": "cpu", "dnn": False, "batch": 1, "rect": False,
    "verbose": False, "save": False,
}


def export(checkpoint, target, size):
    """Ultralytics writes next to the .pt. Stage a copy to protect older exports."""
    from ultralytics import YOLO

    with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
        staged = Path(tmp) / "model.pt"
        shutil.copyfile(checkpoint, staged)
        model = YOLO(str(staged))
        if model.task != "segment" or len(model.names) != 3:
            raise ValueError(f"Expected a trained three-class segmentation model at {checkpoint}.")
        parameters = sum(p.numel() for p in model.model.parameters())
        path = model.export(
            format="onnx", imgsz=size, device="cpu", batch=1,
            dynamic=False, simplify=False, opset=17,
        )
        shutil.copyfile(path, target)
    return parameters


def summarize(samples):
    if not samples:
        raise ValueError("A benchmark needs at least one test photo.")
    times = sorted(s["ms"] for s in samples)
    return {
        "images": len(samples),
        "median_ms": statistics.median(times),
        "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        "mae": statistics.mean(abs(s["actual"] - s["predicted"]) for s in samples),
    }


def benchmark(model, size, truth, load):
    """Read images outside the timer. Include Ultralytics pre- and postprocessing."""
    if not truth:
        raise ValueError("No test images found.")
    first = load(min(truth))
    for _ in range(WARMUPS):
        model.predict(first, imgsz=size, **PREDICT)
    session = model.predictor.model.session
    if session.get_providers() != ["CPUExecutionProvider"]:
        raise RuntimeError("This comparison requires the ONNX Runtime CPU provider only.")
    if session.get_inputs()[0].shape != [1, 3, size, size]:
        raise RuntimeError(f"Expected a static batch-one ONNX graph at {size} px.")

    samples = []
    for name in sorted(truth):
        image = load(name)
        start = time.perf_counter()
        result, = model.predict(image, imgsz=size, **PREDICT)
        elapsed = (time.perf_counter() - start) * 1000
        samples.append({
            "image": name, "ms": elapsed,
            "actual": len(truth[name]), "predicted": len(result.boxes),
        })
    return {**summarize(samples), "samples": samples}


def table(report):
    lines = [
        f"ONNX Runtime {report['onnxruntime']} on {report['cpu']}. "
        f"Batch one, confidence {PREDICT['conf']}, {report['rows'][0]['images']} test images.",
        "",
        "| Model | Input (px) | MB | Median (ms) | p95 (ms) | Count MAE |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in report["rows"]:
        lines.append(
            f"| {row['model']} | {row['size']} | {row['mb']:.1f} | "
            f"{row['median_ms']:.1f} | {row['p95_ms']:.1f} | {row['mae']:.3f} |"
        )
    lines.extend([
        "",
        "CPU proxy only. Phone latency has not been measured. "
        "Timing includes preprocessing and mask postprocessing but excludes image decoding.",
    ])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/processed"))
    parser.add_argument("--out", type=Path, default=Path("runs/edge"))
    for model in ("nano", "small"):
        parser.add_argument(f"--{model}", type=Path, default=Path(f"runs/{model}/weights/best.pt"))
    args = parser.parse_args()
    for checkpoint in (args.nano, args.small):
        if not checkpoint.is_file():
            parser.error(f"Missing {checkpoint}. Train both model sizes before benchmarking.")
    truth = json.loads((args.data / "test.json").read_text(encoding="utf-8"))

    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    import cv2
    import onnxruntime
    import ultralytics

    def load(name):
        path = args.data / "images" / "test" / name
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        return image

    args.out.mkdir(exist_ok=True, parents=True)
    rows = []
    counts = {}
    for name, checkpoint in [("nano", args.nano), ("small", args.small)]:
        for size in SIZES:
            target = args.out / f"{name}-{size}.onnx"
            counts[name] = export(checkpoint, target, size)
            if name == "small" and counts["small"] <= counts["nano"]:
                raise ValueError("Expected the small model to have more parameters than nano.")
            model = ultralytics.YOLO(str(target), task="segment")
            rows.append({
                "model": name, "size": size, "parameters": counts[name],
                "mb": target.stat().st_size / 1_000_000,
                **benchmark(model, size, truth, load),
            })
            del model
    report = {
        "cpu": platform.processor() or platform.machine(), "os": platform.platform(),
        "omp_threads": os.getenv("OMP_NUM_THREADS"), "mkl_threads": os.getenv("MKL_NUM_THREADS"),
        "onnxruntime": onnxruntime.__version__, "ultralytics": ultralytics.__version__,
        "warmups": WARMUPS, "predict": PREDICT, "rows": rows,
    }
    (args.out / "results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (args.out / "results.md").write_text(table(report), encoding="utf-8")
    print(table(report))


if __name__ == "__main__":
    main()
