"""Load a single test prediction snapshot with explicitly simulated provenance."""

import argparse
from datetime import date, timedelta
import json
import math
import os
from pathlib import Path
import sqlite3


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PREDICTIONS = Path("runs/eval/improved.json")
GRADES = ("unripe", "half-ripe", "ripe")


def unique_keys(pairs):
    result = {}
    for name, value in pairs:
        if name in result:
            raise ValueError(f"Duplicate JSON key {name!r}")
        result[name] = value
    return result


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def prepare(path):
    """Validate the entire input before any database write."""
    data = json.loads(Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_keys)
    if not isinstance(data, dict) or not data:
        raise ValueError("Expected a nonempty JSON object of filename to detections")
    images, detections = [], []
    for i, (name, fruit) in enumerate(sorted(data.items())):
        if not name.strip() or "\x00" in name or not isinstance(fruit, list):
            raise ValueError(f"Invalid image record {name!r}")
        day = date(2026, 6, 1) + timedelta(days=(i // 3) % 5)
        images.append((name, i % 3 + 1, day.isoformat()))
        for j, det in enumerate(fruit, 1):
            if not isinstance(det, dict):
                raise ValueError(f"Invalid detection in {name} at position {j}")
            cls, score = det.get("cls"), det.get("score")
            box, polygon = det.get("box"), det.get("polygon")
            if not (
                type(cls) is int and 0 <= cls < len(GRADES)
                and finite(score) and 0 <= score <= 1
                and isinstance(box, list) and len(box) == 4 and all(map(finite, box))
                and box[0] < box[2] and box[1] < box[3]
                and isinstance(polygon, list) and all(map(finite, polygon))
                and (not polygon or (len(polygon) >= 6 and len(polygon) % 2 == 0))
            ):
                raise ValueError(f"Invalid detection in {name} at position {j}")
            detections.append((name, j, GRADES[cls], score, list(map(float, box)),
                               list(map(float, polygon))))
    return images, detections


def setting(key):
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env", interpolate=False)
    if not os.getenv(key):
        raise ValueError(f"Set {key} in .env or the process environment")
    return os.environ[key]


def connect(*, reader):
    import psycopg

    password = setting("READER_PASSWORD" if reader else "LOADER_PASSWORD")
    return psycopg.connect(
        host="127.0.0.1", port=int(os.getenv("RIPECOUNT_PORT") or 5433),
        dbname="ripecount", user="rc_reader" if reader else "rc_loader",
        password=password, connect_timeout=5,
    )


def load(images, detections):
    """Readers see either the last complete run or this complete run."""
    with connect(reader=False) as db, db.cursor() as cur:
        cur.execute("SELECT pg_advisory_xact_lock(20260601)")
        cur.execute("DELETE FROM public.images")  # Cascades to prior detections.
        cur.executemany(
            "INSERT INTO public.images (filename, block_id, observed_on) VALUES (%s,%s,%s)",
            images,
        )
        cur.executemany(
            """INSERT INTO public.detections
               (filename, instance_id, ripeness, score, box_xyxy, polygon_xy)
               VALUES (%s,%s,%s,%s,%s,%s)""",
            detections,
        )


def preview(images, detections):
    """Run the same view over just the fields it needs in a transient local DB."""
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE images (filename, block_id, observed_on, simulated DEFAULT 1)")
    db.execute("CREATE TABLE detections (filename, ripeness)")
    db.executemany("INSERT INTO images (filename, block_id, observed_on) VALUES (?,?,?)", images)
    db.executemany("INSERT INTO detections VALUES (?,?)", ((d[0], d[2]) for d in detections))
    db.executescript((ROOT / "sql/02_summary.sql").read_text(encoding="utf-8"))
    db.execute("PRAGMA query_only = ON")
    return db


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path, nargs="?", default=DEFAULT_PREDICTIONS)
    parser.add_argument("--preview", action="store_true", help="Use in-memory SQLite only")
    args = parser.parse_args()
    images, detections = prepare(args.predictions)
    if args.preview:
        db = preview(images, detections)
    else:
        load(images, detections)
        db = connect(reader=True)
    print(f"{len(images)} test images, {len(detections)} predictions. Simulated blocks and dates.")
    with db:
        cursor = db.execute("SELECT * FROM block_daily ORDER BY block_id, observed_on")
        print(*(c[0] for c in cursor.description), sep="\t")
        for row in cursor:
            print(*row, sep="\t")
    db.close()


if __name__ == "__main__":
    main()
