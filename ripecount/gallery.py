"""Render worst failures for human review. Refresh after editing categories.csv."""

import argparse
import csv
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from .metrics import CLASSES, evaluate

CATEGORIES = {
    "clustered": "Overlapping fruit",
    "occluded": "Blocked by leaves or stems",
    "edge": "Cut off by the frame",
    "lighting": "Shadows, glare or color cast",
    "other": "Other or unclear",
    "unreviewed": "Awaiting review",
}
COLORS = ("#48e6c1", "#ffcc41", "#ff6683")
FIELDS = ("image", "category", "note")


def _render(source, objects, output):
    from PIL import Image, ImageDraw, ImageFont

    with Image.open(source) as image:
        width, height = image.size
        image.thumbnail((1100, 1000))
        photo = image.convert("RGB")
    sx, sy = photo.width / width, photo.height / height
    draw = ImageDraw.Draw(photo)
    font = ImageFont.load_default(size=16)
    for obj in objects:
        x, y, right, bottom = obj["box"]
        color = COLORS[obj["cls"]]
        box = (x * sx, y * sy, right * sx, bottom * sy)
        draw.rectangle(box, outline="#132122", width=4)
        draw.rectangle(box, outline=color, width=2)
        letter = "UHR"[obj["cls"]]
        left = max(0, min(x * sx, photo.width - 18))
        top = max(0, y * sy - 18)
        draw.rectangle((left, top, left + 17, top + 18), fill=color)
        draw.text((left + 2, top - 1), letter, fill="#132122", font=font)
    photo.save(output, quality=91)


def _reviews(path):
    reviews = {}
    if not path.exists():
        return reviews
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if tuple(reader.fieldnames or ()) != FIELDS:
            raise ValueError(f"{path}: expected columns {', '.join(FIELDS)}")
        for row in reader:
            if None in row or row["note"] is None or row["category"] not in CATEGORIES:
                raise ValueError(f"{path}, line {reader.line_num}: check columns and category")
            if row["image"] in reviews:
                raise ValueError(f"{path}: duplicate image {row['image']}")
            reviews[row["image"]] = row
    return reviews


def _card(rank, stats, note):
    return f"""
    <article>
      <h3>#{rank} &nbsp; {escape(stats['image'])}</h3>
      <p>Absolute error <b>{stats['abs_error']}</b> &nbsp; · &nbsp;
      Missed {stats['missed']} &nbsp; · &nbsp; Extra {stats['extra']} &nbsp; · &nbsp;
      Misgraded {stats['misgraded']}</p>
      <div class="pair">
        <a href="{rank}-labels.jpg">Labels · {stats['actual']}
          <img loading="lazy" src="{rank}-labels.jpg" alt="Label boxes"></a>
        <a href="{rank}-model.jpg">Model · {stats['predicted']}
          <img loading="lazy" src="{rank}-model.jpg" alt="Model boxes"></a>
      </div>
      <p>{escape(note)}</p>
    </article>"""


def refresh(output_dir):
    """Group reviewed images by a single primary factor, keeping their global ranks."""
    path = Path(output_dir)
    failures = json.loads((path / "gallery.json").read_text(encoding="utf-8"))
    reviews = _reviews(path / "categories.csv")
    groups = defaultdict(list)
    for rank, stats in enumerate(failures, 1):
        name = stats["image"]
        if name not in reviews:
            raise ValueError(f"Missing categories.csv entry for {name}")
        row = reviews[name]
        groups[row["category"]].append(_card(rank, stats, row["note"]))
    counts = {key: len(groups[key]) for key in CATEGORIES}
    menu = "".join(f'<li><a href="#{key}">{key}</a> &nbsp; <b>{n}</b></li>'
                   for key, n in counts.items())
    legend = "".join(f'<b style="background:{color}">{name[0].upper()} · {name}</b> '
                     for color, name in zip(COLORS, CLASSES))
    sections = "".join(f'<h2 id="{key}">{title} ({counts[key]})</h2>{"".join(groups[key])}'
                       for key, title in CATEGORIES.items() if counts[key])
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width">
<title>RipeCount · Failure review</title>
<style>
body {{max-width:1350px;margin:3em auto;padding:0 4%;background:#f6f7f1;color:#16332b;
       font:16px/1.55 system-ui,sans-serif;overflow-wrap:anywhere}}
h1,h2,h3 {{line-height:1.2}} h2 {{margin-top:2em}}
article {{padding:1em 1.4em;margin:1em 0;background:white;border:1px solid #dae3da;border-radius:12px}}
ul {{display:flex;gap:10px;flex-wrap:wrap;list-style:none;padding:0}}
li,div b {{padding:4px 9px;background:#e0eae2;border-radius:5px}}
a {{color:#165848}} .pair {{display:grid;grid-template-columns:1fr 1fr;gap:12px}}
img {{width:100%;display:block;margin-top:.4em}} footer {{margin:3em 0;font-size:.9em}}
@media(max-width:700px) {{.pair {{grid-template-columns:100%}}}}
</style>
<h1>RipeCount · Failure review</h1>
<p>Showing {len(failures)} images ranked by absolute count error. Ties use the sum of
missed, extra and misgraded fruit. Grading uses one-to-one box matches at IoU ≥ 0.5.</p>
<p>Choose one primary factor per image in <code>categories.csv</code> using the category names below.
Add a note for secondary factors. Run <code>python -m ripecount.gallery PATH_TO_THIS_FOLDER</code>
to refresh. Counts describe this selection only. A visible factor does not establish causation.</p>
<ul>{menu}</ul><div>{legend}</div>
{sections}
<footer>Adapted from <a href="https://github.com/laboroai/LaboroTomato">LaboroTomato</a>
by Laboro.AI Inc. Source photographs and adaptations (resizing and box overlays) are licensed
under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.</footer>
</html>"""
    (path / "summary.json").write_text(json.dumps(counts, indent=2), encoding="utf-8")
    (path / "index.html").write_text(html, encoding="utf-8")
    return counts


def build_gallery(truth, preds, image_dir, output_dir, limit=12):
    """Write side-by-side JPEGs, review CSV, HTML and counts. Keep existing reviews."""
    if type(limit) is not int or limit < 1:
        raise ValueError("Gallery limit must be a positive integer")
    failures = evaluate(truth, preds)["failures"][:limit]
    path = Path(output_dir)
    path.mkdir(parents=True, exist_ok=True)
    reviews = _reviews(path / "categories.csv")
    for rank, stats in enumerate(failures, 1):
        name = stats["image"]
        if not name or Path(name).name != name:
            raise ValueError(f"Expected a filename, got {name!r}")
        source = Path(image_dir) / name
        _render(source, truth[name], path / f"{rank}-labels.jpg")
        _render(source, preds[name], path / f"{rank}-model.jpg")
        reviews.setdefault(name, {"image": name, "category": "unreviewed", "note": ""})
    with (path / "categories.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(reviews.values())
    (path / "gallery.json").write_text(json.dumps(failures, indent=2), encoding="utf-8")
    return refresh(path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    print(json.dumps(refresh(parser.parse_args().output_dir), indent=2))
