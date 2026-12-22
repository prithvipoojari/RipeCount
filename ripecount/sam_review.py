"""Create an offline side-by-side review of the saved SAM masks and references."""

import argparse
from base64 import b64encode
from html import escape
from pathlib import Path

from .evaluate import read
from .sam import encode_masks, pair_masks


def outlines(masks, matched, action):
    """Trace contours for display only. Scoring uses the original COCO masks."""
    import cv2
    from pycocotools import mask as coco

    paths = []
    for index, mask in enumerate(masks):
        parts, _ = cv2.findContours(coco.decode(mask), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        path = "".join("M" + " ".join(f"{x},{y}" for x, y in part[:, 0]) + "Z" for part in parts)
        kind = "match" if index in matched else action
        paths.append(f'<path class="{kind}" d="{path}"><title>{kind} · {index + 1}</title></path>')
    return "".join(paths)


def card(index, photo, ref, proposals):
    height, width = ref["shape"]
    labels, _ = encode_masks(ref["labels"], [], ref["shape"])
    masks = [p["segmentation"] for p in proposals]
    pairs = pair_masks(labels, masks)
    left = outlines(labels, {i for i, _ in pairs}, "add")
    right = outlines(masks, {j for _, j in pairs}, "delete")
    image = b64encode(photo.read_bytes()).decode("ascii")
    add, delete = len(labels) - len(pairs), len(masks) - len(pairs)
    return f"""
    <article>
    <h2>{escape(photo.name)}</h2>
    <p>{len(pairs)} matched · {add} to add · {delete} to delete</p>
    <div><b>Reference · {len(labels)}</b><b>SAM 3 · {len(masks)}</b></div>
    <svg viewBox="0 0 {width * 2 + 10} {height}" role="img" aria-label="Reference at left and proposals at right">
      <defs><image id="p{index}" width="{width}" height="{height}" href="data:image/jpeg;base64,{image}"/></defs>
      <use href="#p{index}"/>{left}
      <g transform="translate({width + 10},0)"><use href="#p{index}"/>{right}</g>
    </svg></article>"""


def build(folder, photos):
    reference, proposals = read(folder / "reference.json"), read(folder / "prelabels.json")
    report = read(folder / "results.json")
    scores, counts = report["per_image"], report["summary"]
    if scores.keys() != reference.keys() or scores.keys() != proposals.keys():
        raise ValueError("Reference masks, proposals and scores must cover the same photos")
    names = sorted(scores, key=lambda k: -(scores[k]["add"] + scores[k]["delete"]))
    if any(Path(n).name != n or not n.lower().endswith(".jpg") for n in names):
        raise ValueError("Expected local JPEG filenames")
    cards = "".join(card(i, photos / n, reference[n], proposals[n]) for i, n in enumerate(names))
    html = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>RipeCount · SAM 3 mask review</title>
<style>
body {{font:16px/1.5 system-ui,sans-serif; margin:2rem auto; max-width:980px; padding:0 3%; color:#16332b; background:#f3f5ed}}
h1,h2,p {{margin:.35rem 0}} h1 {{font-size:clamp(26px,5vw,40px)}} h2 {{font-size:1.05rem}}
article {{background:white; margin:1rem 0; padding:1rem; border-radius:12px; border:1px solid #d8ded5}}
article div {{display:grid;grid-template-columns:1fr 1fr;gap:6px;margin:1rem 0 .4rem}}
svg {{width:100%;display:block}} path {{stroke:currentColor;stroke-width:3;fill:currentColor;fill-opacity:.26;fill-rule:evenodd}}
.match {{color:#36f7d1}} .add {{color:#ffd33a;stroke-dasharray:7 3}} .delete {{color:#ff69ae}}
aside {{position:sticky;top:0;background:#11342d;color:white;padding:.75rem;border-radius:8px;z-index:1}}
label,aside b {{display:inline-block;margin-right:1rem}} input,label {{cursor:pointer}}
body:has(#issues:checked) path.match, body:has(#raw:checked) path {{display:none}}
a {{color:#12523f}}
</style>
<h1>SAM 3 mask review</h1>
<p>RipeCount · {len(names)} held-out photos · prompt “{escape(report["prompt"])}” · mask IoU ≥ {report["mask_iou"]:.2f}</p>
<p>Most edits first. Inspect the boundaries and grade each tomato separately. Detections outside the references
can include real fruit, so verify each suggested deletion.</p>
<aside>
<b class="match">Matched {counts["matches"]}</b><b class="add">Add {counts["add"]}</b><b class="delete">Delete {counts["delete"]}</b>
<label><input id="issues" type="checkbox"> Hide matches</label><label><input id="raw" type="checkbox"> Photos only</label>
</aside>
{cards}
<footer>Resized photos and mask overlays adapted from <a href="https://github.com/laboroai/LaboroTomato">LaboroTomato by Laboro.AI Inc.</a>
under <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.
Proposals from <a href="https://huggingface.co/facebook/sam3">Meta SAM 3</a>.</footer>
</html>"""
    (folder / "review.html").write_text(html, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("runs/sam"))
    parser.add_argument("--photos", type=Path, default=Path("data/processed/images/test"))
    build(**vars(parser.parse_args()))
