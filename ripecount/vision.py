"""Run local Qwen3-VL on whole photos or numbered grids of YOLO crops."""

import argparse
from base64 import b64encode
from http.client import HTTPConnection
import json
from math import ceil, floor, sqrt
from pathlib import Path
import re
import time

from . import ollama
from .bench_gpu import GPUMeter
from .evaluate import read, save
from .prepare import OUTPUT, sha256


MODEL = "qwen3-vl:4b-instruct"
GRADES = (
    "Judge the visible tomato skin, ignoring glare, shadows and the green cap. "
    "Use grade 0 for unripe (green or whitish, less than 30% red), "
    "1 for half-ripe (mixed green, orange or developing red, 30% to under 90% red), "
    "2 for ripe (at least 90% red)."
)
FULL_PROMPT = (
    "Locate every visible tomato in this greenhouse photo, including small, partially "
    "occluded and edge tomatoes. Give a tight bounding box around the visible part of "
    "each tomato. Separate touching tomatoes. Count each once. " + GRADES +
    ' Return only JSON {"fruit":[[x1,y1,x2,y2,grade], ...]} in reading order. '
    "Use integer coordinates normalized to 0-1000, from top left to bottom right, "
    "relative to the image width and height respectively. Use an empty array for no tomatoes. "
    "Never repeat a box. Stop as soon as all visible tomatoes have been listed."
)
CROP_PROMPT = (
    "These are {count} numbered crops arranged left to right, top to bottom. "
    "Grade the tomato at the center of each numbered crop independently. Ignore "
    "other tomatoes, the background and unnumbered empty cells. " + GRADES +
    ' Return JSON with key "grades", an array of exactly {count} integers in number order. '
    "Start with crop 1. Use only 0, 1 or 2."
)
FULL_FORMAT = {
    "type": "object", "additionalProperties": False, "required": ["fruit"],
    "properties": {"fruit": {"type": "array", "items": {
        "type": "array", "minItems": 5, "maxItems": 5, "items": {"type": "integer"},
    }}},
}
CROP_FORMAT = {
    "type": "object", "additionalProperties": False, "required": ["grades"],
    "properties": {"grades": {"type": "array", "items": {"type": "integer", "enum": [0, 1, 2]}}},
}
CROP_SIDE = 192
GRID_CAPACITY = 9
REPEATED_BOX = re.compile(r"(\[\s*\d+(?:\s*,\s*\d+){4}\s*\])(?:\s*,\s*\1){2}")


def config(stage):
    crop = stage == "crops"
    return {
        "model": MODEL,
        "prompt": CROP_PROMPT if crop else FULL_PROMPT,
        "format": CROP_FORMAT if crop else FULL_FORMAT,
        "options": {"temperature": 0, "seed": 42, "num_ctx": 4096,
                    "num_predict": 96 if crop else 3072, "repeat_penalty": 1.0 if crop else 1.08},
        "input": f"{CROP_SIDE}px long side, up to {GRID_CAPACITY} crops" if crop else "prepared photo",
    }


def looping(text):
    """Stop generation when the model emits the identical detection three times in a row."""
    return REPEATED_BOX.search(text[-256:]) is not None


def decode_response(response, full):
    text = response["message"]["content"]
    reason = response.get("done_reason")
    if full and reason in ("length", "repetition"):
        # Retain complete rows before an interrupted final row. Never invent a coordinate.
        end = text.rfind("]")
        if end >= 0:
            # The outer array may already be closed when generation stops.
            for suffix in ("}", "]}"):
                try:
                    return json.loads(text[:end + 1] + suffix), f"partial output ({reason})"
                except json.JSONDecodeError:
                    continue
    if reason != "stop":
        return None, "incomplete output"
    try:
        return json.loads(text), None
    except json.JSONDecodeError:
        return None, "invalid JSON"


def request(image, settings):
    """Transport failures stop the run. Model output errors count against the model."""
    import cv2

    ok, data = cv2.imencode(".png", image, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise ValueError("Failed to encode image")
    full = "fruit" in settings["format"]["properties"]
    response = ollama.chat({
        "model": settings["model"],
        "format": settings["format"], "options": settings["options"],
        "messages": [{"role": "user", "content": settings["prompt"],
                      "images": [b64encode(data).decode("ascii")]}],
    }, stop=looping if full else None)
    return decode_response(response, full)


def parse_boxes(answer, width, height):
    if not isinstance(answer, dict) or not isinstance(answer.get("fruit"), list):
        return [], ["missing fruit array"]
    items, issues, seen = [], [], set()
    for i, row in enumerate(answer["fruit"]):
        if not (isinstance(row, list) and len(row) == 5 and all(type(x) is int for x in row)
                and 0 <= row[0] < row[2] <= 1000 and 0 <= row[1] < row[3] <= 1000
                and row[4] in (0, 1, 2)):
            issues.append(f"invalid detection at index {i}")
            continue
        box = tuple(row[:4])
        if box in seen:
            issues.append(f"duplicate box at index {i}")
            continue
        seen.add(box)
        items.append({"cls": row[4], "box": [n * side / 1000 for n, side in
                                             zip(row[:4], [width, height, width, height])]})
    return items, issues


def crop_image(image, box):
    import cv2

    height, width = image.shape[:2]
    x1, y1, x2, y2 = box
    x1, y1 = max(0, floor(x1)), max(0, floor(y1))
    x2, y2 = min(width, ceil(x2)), min(height, ceil(y2))
    if x1 >= x2 or y1 >= y2:
        raise ValueError("Empty detector crop")
    scale = CROP_SIDE / max(x2 - x1, y2 - y1)
    size = (max(1, round((x2 - x1) * scale)), max(1, round((y2 - y1) * scale)))
    method = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    return cv2.resize(image[y1:y2, x1:x2], size, interpolation=method)


def grid(image, detections):
    """Place numbered crops on a neutral background without covering tomato pixels."""
    import cv2
    import numpy as np

    columns = ceil(sqrt(len(detections)))
    tile = CROP_SIDE + 32
    sheet = np.full((ceil(len(detections) / columns) * tile, columns * tile, 3), 48, np.uint8)
    for i, detection in enumerate(detections):
        row, col = divmod(i, columns)
        crop = crop_image(image, detection["box"])
        h, w = crop.shape[:2]
        y = row * tile + 28 + (CROP_SIDE - h) // 2
        x = col * tile + (tile - w) // 2
        sheet[y:y+h, x:x+w] = crop
        cv2.putText(sheet, str(i + 1), (col * tile + 15, row * tile + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    return sheet


def grade_batch(image, settings, detections):
    count = len(detections)
    schema = settings["format"]
    grades = {**schema["properties"]["grades"], "minItems": count, "maxItems": count}
    batch = {**settings, "prompt": settings["prompt"].format(count=count),
             "format": {**schema, "properties": {"grades": grades}}}
    answer, error = request(grid(image, detections), batch)
    labels = answer.get("grades") if isinstance(answer, dict) else None
    if error or not isinstance(labels, list) or len(labels) != count:
        return [None] * count, error or "wrong number of grades"
    return labels, None


def predict(image, settings, detections=None):
    if detections is None:
        answer, error = request(image, settings)
        if error and answer is None:
            return [], [error]
        height, width = image.shape[:2]
        rows, issues = parse_boxes(answer, width, height)
        if error:
            issues.insert(0, error)
        return rows, issues
    items, issues = [], []
    for start in range(0, len(detections), GRID_CAPACITY):
        group = detections[start:start + GRID_CAPACITY]
        grades, error = grade_batch(image, settings, group)
        for i, (detection, grade) in enumerate(zip(group, grades, strict=True), start):
            if type(grade) is not int or grade not in (0, 1, 2):
                issues.append(f"crop {i}: {error or 'invalid grade'}, kept YOLO grade")
                grade = detection["cls"]
            items.append({"box": detection["box"], "cls": grade})
    return items, issues


def load(split, name):
    import cv2

    path = OUTPUT / "images" / split / name
    image = cv2.imread(str(path))
    if image is None:
        raise ValueError(f"Could not decode {path}")
    return image


def model_info():
    conn = HTTPConnection("127.0.0.1", 11434, timeout=10)
    try:
        conn.request("GET", "/api/version")
        version = json.load(conn.getresponse())["version"]
        conn.request("GET", "/api/tags")
        models = json.load(conn.getresponse())["models"]
    finally:
        conn.close()
    for model in models:
        if model["name"] == MODEL:
            return {"ollama": version, "digest": model["digest"],
                    "quantization": model["details"]["quantization_level"]}
    raise ValueError(f"Run 'ollama pull {MODEL}' before benchmarking")


def checkpoint(path, run):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(run, allow_nan=False), encoding="utf-8")
    pending.replace(path)


def benchmark(stage, folder):
    manifest = OUTPUT / "manifest.json"
    splits = read(manifest)["splits"]
    test, warmup = splits["test"], splits["val"][:3]
    if len(warmup) != 3 or not test or len(set(test)) != len(test) or set(test) & set(splits["val"]):
        raise ValueError("Invalid evaluation split")
    settings = config(stage)
    metadata = {**settings, **model_info(), "manifest_sha256": sha256(manifest), "warmup": warmup}
    detector = None
    if stage == "crops":
        source = folder / "yolo.json"
        yolo = read(source)
        detector = yolo["predictions"]
        if set(detector) != set(test) or metadata["manifest_sha256"] != yolo["metadata"]["manifest_sha256"]:
            raise ValueError("YOLO predictions must use the same test split")
        metadata["detector_sha256"] = sha256(source)
        val = read(OUTPUT / "val.json")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{stage}.json"
    progress = folder / f"{stage}.partial.json"
    run = {"metadata": metadata, "predictions": {}, "latency_ms": {}, "issues": {}}
    if progress.exists():
        run = read(progress)
        if (run["metadata"] != metadata or run["predictions"].keys() != run["latency_ms"].keys()
                or list(run["predictions"]) != test[:len(run["latency_ms"])]):
            raise ValueError("Incompatible checkpoint. Use a fresh --folder for a new run.")
    with GPUMeter() as meter:
        for name in warmup:
            _, errors = predict(load("val", name), settings, val[name] if detector is not None else None)
            if errors:
                raise ValueError(f"Invalid warmup response for {name}: {errors}")
        print(f"{stage} warmed up. Measuring {len(test)} photos.", flush=True)
        for index, name in enumerate(test, start=1):
            if name in run["predictions"]:
                continue
            image = load("test", name)
            boxes = detector[name] if detector is not None else None
            start = time.perf_counter()
            rows, issues = predict(image, settings, boxes)
            elapsed = (time.perf_counter() - start) * 1000
            run["latency_ms"][name] = elapsed
            run["predictions"][name] = rows
            if issues:
                run["issues"][name] = issues
            stats = meter.stats()
            if "gpu" in run:
                stats["peak_mib"] = max(stats["peak_mib"], run["gpu"]["peak_mib"])
                stats["baseline_mib"] = run["gpu"]["baseline_mib"]
            run["gpu"] = stats
            checkpoint(progress, run)
            print(f"{stage} {index}/{len(test)} {name} {elapsed:.0f} ms", flush=True)
    run["gpu"]["peak_mib"] = max(run["gpu"]["peak_mib"], meter.stats()["peak_mib"])
    checkpoint(progress, run)
    progress.replace(path)
    print(f"Wrote {path}. {len(run['issues'])} photos with output issues.", flush=True)


def single_photo(stage, image, boxes, folder):
    import cv2
    from .metrics import CLASSES

    if not image.is_file():
        raise ValueError("Supply a local photo")
    frame = cv2.imread(str(image))
    if frame is None:
        raise ValueError("Could not read photo")
    if (stage == "crops") != (boxes is not None):
        raise ValueError("For crop grading, supply --boxes with the YOLO prediction JSON")
    detections = read(boxes)[image.name] if boxes else None
    rows, issues = predict(frame, config(stage), detections)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{image.stem}-{stage}.json"
    save(path, {image.name: rows})
    print(f"{len(rows)} tomatoes | " + " | ".join(
        f"{name} {sum(row['cls'] == i for row in rows)}" for i, name in enumerate(CLASSES)))
    print(path)
    for issue in issues:
        print(f"Warning: {issue}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["qwen", "crops"])
    parser.add_argument("--folder", type=Path, default=Path("runs/bench"))
    parser.add_argument("--image", type=Path, help="Run a single local photo instead of the benchmark")
    parser.add_argument("--boxes", type=Path, help="Detector JSON for a single photo in crops mode")
    args = parser.parse_args()
    if args.image:
        single_photo(args.stage, args.image, args.boxes, args.folder)
    elif args.boxes:
        parser.error("--boxes requires --image")
    else:
        benchmark(args.stage, args.folder)
