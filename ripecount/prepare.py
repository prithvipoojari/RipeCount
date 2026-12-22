"""Download the mixed LaboroTomato archive and build a reproducible YOLO segmentation dataset."""

import argparse
import hashlib
import io
import json
import math
import shutil
import time
import urllib.request
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

URL = "https://s3.ap-northeast-1.amazonaws.com/assets.laboro.ai/laborotomato/laboro_tomato.zip"
ARCHIVE = Path("data/laboro_tomato.zip")
OUTPUT = Path("data/processed")
SHA256 = "0645b37864ac4610050f88b8e9163b5d8ed1c64159b357f0c93ba8e26e66b6a7"
SOURCE_CLASSES = {"green": 0, "half_ripened": 1, "fully_ripened": 2}
NAMES = ("unripe", "half-ripe", "ripe")
LONG_SIDE = 960


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download(target):
    """Resume interrupted downloads without ever extracting arbitrary ZIP paths."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_suffix(".zip.part")
    for attempt in range(4):
        offset = partial.stat().st_size if partial.exists() else 0
        request = urllib.request.Request(URL, headers={"Range": f"bytes={offset}-"})
        print(f"Downloading LaboroTomato from byte {offset:,}", flush=True)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                mode = "ab" if response.status == 206 else "wb"
                with partial.open(mode) as out:
                    shutil.copyfileobj(response, out, 1024 * 1024)
            if zipfile.is_zipfile(partial):
                partial.replace(target)
                return
        except OSError:
            if attempt == 3:
                raise
        time.sleep(2 ** attempt)
    raise OSError(f"Incomplete download at {partial}")


def split_names(training, test):
    """Rank filenames by a stable, salted hash. Only the official train list is split."""
    if set(training) & set(test) or len(set(training + test)) != len(training) + len(test):
        raise ValueError("Duplicate image filename within or across splits")
    ranked = sorted(training, key=lambda n: hashlib.sha256(f"ripecount-v1/{n}".encode()).digest())
    cut = round(len(ranked) * 0.2)
    return {"train": sorted(ranked[cut:]), "val": sorted(ranked[:cut]), "test": sorted(test)}


def categories(coco):
    mapping = {}
    for cat in coco["categories"]:
        prefix, _, stage = cat["name"].partition("_")
        if prefix not in ("b", "l") or stage not in SOURCE_CLASSES:
            raise ValueError(f"Unexpected LaboroTomato category {cat}")
        mapping[cat["id"]] = SOURCE_CLASSES[stage]
    return mapping


def convert(ann, mapping, original, resized):
    """Keep pixel units for evaluation and normalize polygon vertices for YOLO."""
    if ann.get("iscrowd") or not isinstance(ann["segmentation"], list) or len(ann["segmentation"]) != 1:
        raise ValueError(f"Expected one polygon per fruit at annotation {ann.get('id')}")
    polygon = ann["segmentation"][0]
    x, y, w, h = ann["bbox"]
    if len(polygon) < 6 or len(polygon) % 2 or not all(map(math.isfinite, [*polygon, x, y, w, h])):
        raise ValueError("Invalid polygon or box")

    def unit(coords):
        return [min(1.0, max(0.0, c / original[i % 2])) for i, c in enumerate(coords)]

    def pixels(normalized):
        return [round(c * resized[i % 2], 4) for i, c in enumerate(normalized)]

    norm = unit(polygon)
    box = pixels(unit([x, y, x + w, y + h]))
    if box[0] >= box[2] or box[1] >= box[3] or len(set(zip(norm[::2], norm[1::2]))) < 3:
        raise ValueError(f"Degenerate instance at annotation {ann.get('id')}")
    cls = mapping[ann["category_id"]]
    row = str(cls) + " " + " ".join(f"{v:.7f}" for v in norm)
    return {"cls": cls, "box": box, "polygon": pixels(norm)}, row


def write_image(raw, meta, path):
    from PIL import Image, ImageOps

    expected = (meta["width"], meta["height"])
    with Image.open(io.BytesIO(raw)) as img:
        # Decode at reduced resolution, then resize once. Discard EXIF so all readers agree.
        img.draft("RGB", (LONG_SIDE * 3 // 4, LONG_SIDE * 3 // 4))
        img = ImageOps.exif_transpose(img)
        if abs(img.width / img.height - expected[0] / expected[1]) > 0.002:
            raise ValueError(f"Image orientation disagrees with COCO for {path}")
        target = tuple(round(v * LONG_SIDE / max(expected)) for v in expected)
        img.convert("RGB").resize(target, Image.Resampling.LANCZOS).save(path, quality=95)
        return target


def prepare(archive=ARCHIVE, out=OUTPUT):
    if not archive.exists():
        download(archive)
    digest = sha256(archive)
    if digest != SHA256:
        raise ValueError(f"Unexpected archive SHA-256 {digest}. Check {archive} and the release.")
    print("Archive SHA-256", digest, flush=True)
    with zipfile.ZipFile(archive) as z:
        records, names = {}, {}
        for part in ("train", "test"):
            obj = json.loads(z.read(f"laboro_tomato/annotations/{part}.json"))
            mapping = categories(obj)
            by_id = defaultdict(list)
            for ann in obj["annotations"]:
                by_id[ann["image_id"]].append(ann)
            names[part] = []
            for img in obj["images"]:
                name = img["file_name"]
                if Path(name).name != name or not name.lower().endswith(".jpg"):
                    raise ValueError(f"Unexpected filename {name}")
                names[part].append(name)
                records[name] = part, img, by_id.pop(img["id"], []), mapping
            if by_id:
                raise ValueError("Orphan annotations")
            print(part, len(names[part]), "images,", len(obj["annotations"]), "instances", mapping)
        splits = split_names(names["train"], names["test"])
        stats = {}
        seen = {}
        for split, files in splits.items():
            images = out / "images" / split
            labels = out / "labels" / split
            for directory in (images, labels):
                directory.mkdir(parents=True, exist_ok=True)
            if {p.name for p in images.glob("*.jpg")} - set(files):
                raise ValueError(f"Unexpected images in {images}. Use a clean output directory.")
            truth, counts = {}, Counter()
            for i, name in enumerate(files, 1):
                part, img, anns, mapping = records[name]
                raw = z.read(f"laboro_tomato/{part}/{name}")
                key = hashlib.sha256(raw).hexdigest()
                if seen.setdefault(key, split) != split:
                    raise ValueError(f"Identical image file across splits at {name}")
                size = write_image(raw, img, images / name)
                rows, truth[name] = [], []
                for ann in anns:
                    item, line = convert(ann, mapping, (img["width"], img["height"]), size)
                    truth[name].append(item)
                    counts[NAMES[item["cls"]]] += 1
                    rows.append(line)
                (labels / Path(name).with_suffix(".txt")).write_text("\n".join(rows), encoding="utf-8")
                if i % 100 == 0:
                    print(split, i, "/", len(files), flush=True)
            (out / f"{split}.json").write_text(json.dumps(truth, separators=(",", ":")), encoding="utf-8")
            stats[split] = {"images": len(files), "instances": counts.total(), **counts}
            print(split, stats[split], flush=True)
    manifest = {"archive_sha256": digest, "long_side": LONG_SIDE, "stats": stats, "splits": splits}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    yaml = f"path: {json.dumps(out.resolve().as_posix())}\n"
    yaml += "train: images/train\nval: images/val\ntest: images/test\n"
    (out / "tomato.yaml").write_text(yaml + f"names: {json.dumps(NAMES)}\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    args = parser.parse_args()
    prepare(args.archive)
