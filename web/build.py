"""Assemble the browser demo from an explicit allowlist. Run after npm ci --prefix web."""

import json
from importlib.metadata import distribution
from pathlib import Path
from shutil import copyfile

import onnx

WEB = Path(__file__).resolve().parent
ROOT = WEB.parent
DIST = WEB / "dist"
MODULES = WEB / "node_modules"


def prepare():
    for folder in ("ort", "samples", "licenses"):
        (DIST / folder).mkdir(exist_ok=True, parents=True)
    for name in ("index.html", "style.css", "app.js", "inference.js", "tomato.svg", "samples.json"):
        copyfile(WEB / name, DIST / name)
    for photo in json.loads((WEB / "samples.json").read_text("utf-8")):
        path = ROOT / "data/processed/images" / photo["split"] / photo["file"]
        copyfile(path, DIST / "samples" / path.name)
    for name in ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"):
        copyfile(MODULES / "onnxruntime-web/dist" / name, DIST / "ort" / name)
    fonts = MODULES / "@fontsource-variable/dm-sans"
    copyfile(fonts / "files/dm-sans-latin-wght-normal.woff2", DIST / "dm-sans.woff2")
    copyfile(fonts / "LICENSE", DIST / "licenses/dm-sans.txt")
    ort = distribution("onnxruntime")
    for name in ("LICENSE", "ThirdPartyNotices.txt"):
        copyfile(ort.locate_file(f"onnxruntime/{name}"), DIST / "licenses" / f"ort-{name}")
    ultra = distribution("ultralytics")
    license_file = next(f for f in ultra.files if f.name == "LICENSE" and ".dist-info/" in str(f))
    copyfile(ultra.locate_file(license_file), DIST / "licenses/ultralytics.txt")

    # Keep the weights and license intact and remove local training paths from metadata.
    model = onnx.load(ROOT / "runs/edge/nano-640.onnx")
    for item in model.metadata_props:
        if item.key == "description":
            item.value = "RipeCount YOLO11n-seg trained on LaboroTomato"
    if any(":\\" in item.value or "/Users/" in item.value for item in model.metadata_props):
        raise ValueError("Review the export for local paths before publishing")
    onnx.checker.check_model(model)
    onnx.save(model, DIST / "tomato.onnx")
    print("Built demo in", DIST)


if __name__ == "__main__":
    prepare()
