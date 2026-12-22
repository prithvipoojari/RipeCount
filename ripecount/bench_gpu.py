"""Measure the validation-selected YOLO detector on a single NVIDIA GPU."""

import argparse
import os
from pathlib import Path
import statistics
import threading
import time

from .evaluate import NMS, read, save
from .metrics import CLASSES
from .prepare import OUTPUT, sha256


class GPUMeter:
    """Sample NVML device-wide memory usage, including other processes."""

    def __init__(self, index=0, sample_interval_ms=10):
        if sample_interval_ms <= 0:
            raise ValueError("Sampling interval must be positive")
        self.index = index
        self.interval = sample_interval_ms

    def __enter__(self):
        import pynvml

        self.nvml = pynvml
        pynvml.nvmlInit()
        try:
            self.handle = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.name = pynvml.nvmlDeviceGetName(self.handle)
            self.baseline = self.peak = self._used()
            self.error = None
            self.stop = threading.Event()
            self.thread = threading.Thread(target=self._sample, daemon=True)
            self.thread.start()
            return self
        except BaseException:
            pynvml.nvmlShutdown()
            raise

    def _used(self):
        return self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used

    def _sample(self):
        try:
            while not self.stop.wait(self.interval / 1000):
                self.peak = max(self.peak, self._used())
        except Exception as exc:
            self.error = exc

    def __exit__(self, exc_type, exc, tb):
        self.stop.set()
        self.thread.join()
        try:
            if exc_type is None:
                if self.error:
                    raise RuntimeError("NVML sampling failed") from self.error
                self.peak = max(self.peak, self._used())
        finally:
            self.nvml.nvmlShutdown()

    def stats(self):
        return {
            "device": self.name, "sample_interval_ms": self.interval,
            "baseline_mib": self.baseline / 2**20, "peak_mib": self.peak / 2**20,
        }


def benchmark(model, selection, splits, load, synchronize):
    """Decode outside the timer. Keep the original NMS and post-NMS cutoff."""
    warmup = splits["val"][:3]
    test = splits["test"]
    if not warmup or not test or set(splits["val"]) & set(test) or len(set(test)) != len(test):
        raise ValueError("Expected distinct, nonempty validation and test splits")

    def detect(image):
        result, = model.predict(
            image, imgsz=selection["size"], conf=0.01, device="0", batch=1,
            verbose=False, save=False, **NMS,
        )
        rows = result.boxes.data.tolist()
        return [
            {"box": [x1, y1, x2, y2], "score": score, "cls": int(cls)}
            for x1, y1, x2, y2, score, cls in rows if score >= selection["selected"]
        ]

    for name in warmup:
        detect(load("val", name))
    if model.predictor.device.type != "cuda":
        raise RuntimeError("This benchmark requires CUDA")
    synchronize()
    predictions, latency = {}, {}
    for name in test:
        image = load("test", name)
        start = time.perf_counter()
        predictions[name] = detect(image)
        synchronize()
        latency[name] = (time.perf_counter() - start) * 1000
    return {
        "predictions": predictions, "latency_ms": latency,
        "metadata": {
            "warmup": warmup, "batch": 1, "candidate_conf": 0.01,
            **{k: selection[k] for k in ("size", "selected", "nms", "weights_sha256", "manifest_sha256")},
        },
    }


def run(weights, selection, data, out):
    selection = read(selection)
    manifest = data / "manifest.json"
    if (selection["weights_sha256"] != sha256(weights)
            or selection["manifest_sha256"] != sha256(manifest)
            or selection["nms"] != NMS):
        raise ValueError("Weights, split manifest or NMS differ from the validation run")
    splits = read(manifest)["splits"]
    os.environ.setdefault("YOLO_CONFIG_DIR", str(Path(".ultralytics").resolve()))
    import cv2
    import torch
    import ultralytics

    def load(split, name):
        path = data / "images" / split / name
        image = cv2.imread(str(path))
        if image is None:
            raise ValueError(f"Could not decode {path}")
        return image

    with GPUMeter() as meter:
        model = ultralytics.YOLO(str(weights))
        if model.task != "segment" or model.names != dict(enumerate(CLASSES)):
            raise ValueError("Expected a RipeCount segmentation checkpoint")
        report = benchmark(model, selection, splits, load, torch.cuda.synchronize)
    report["metadata"].update(torch=torch.__version__, ultralytics=ultralytics.__version__)
    report["gpu"] = meter.stats()
    out.parent.mkdir(parents=True, exist_ok=True)
    save(out, report)
    timings = report["latency_ms"].values()
    print(f"{len(timings)} images, median {statistics.median(timings):.2f} ms", report["gpu"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--weights", type=Path, default=Path("runs/nano/weights/best.pt"))
    parser.add_argument("--selection", type=Path, default=Path("runs/eval/selection.json"))
    parser.add_argument("--data", type=Path, default=OUTPUT)
    parser.add_argument("--out", type=Path, default=Path("runs/bench/yolo.json"))
    run(**vars(parser.parse_args()))
