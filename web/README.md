# RipeCount browser demo

The page runs YOLO11n-seg on the visitor’s device using ONNX Runtime Web in a Web Worker. It uses one WebAssembly thread and the same 640 px input size and 0.35 confidence threshold as the selected laptop experiment. Browser image decoding, resizing and numerical precision can change individual predictions. The benchmark panel reports the saved laptop experiment.

The page accepts JPG, PNG and WebP files up to 25 MB. It scales large photos to a maximum long side of 2,048 pixels while preserving the whole frame. The five [LaboroTomato examples](https://github.com/laboroai/LaboroTomato) use the fixed crops in [samples.json](samples.json). The page runs the detector on each displayed crop. A sample can yield a different count than the full photo.

Select a tomato to inspect its confidence or a grade to highlight the group. Every download includes all detections. The CSV and JSON use pixel coordinates relative to the analyzed canvas, starting at the top left. Boxes use `[x1, y1, x2, y2]`. Each JSON polygon is a flat sequence of x and y pairs. A single tomato can have multiple visible regions.

## Run locally

Use Node.js 22 or newer and the Python environment from the [project setup](../README.md#reproduce-the-project). First prepare the dataset and run the [ONNX export](../README.md#generate-sam-3-pre-labels-and-export-onnx-models) for `runs/edge/nano-640.onnx`. The browser demo needs the prepared example images and the nano export. It runs independently of Ollama, PostgreSQL and SAM 3.

From the repository root, run

```sh
npm ci --prefix web
python web/build.py
python -m http.server 4173 --bind 127.0.0.1 --directory web/dist
```

Open [the local demo](http://127.0.0.1:4173/). The build copies the local runtime, font, license notices, five examples and a copy of the model with its training path removed. Serve only `web/dist/` over HTTP or HTTPS. The initial load includes the 11.6 MB model and the WebAssembly runtime.

## Verify

In a second terminal, run

```sh
node --test tests/inference.test.mjs
node web/smoke.mjs
```

The smoke test uses Chrome. Set `CHROME_PATH` to your browser executable if it is outside the default Windows installation. Pass an optional demo URL to test a deployed build. The test checks both desktop and mobile layouts, all example counts against their grade totals, inspection, filters, language switching, file handling and downloads. It checks for unexpected network requests during local file analysis and export. Screenshots stay in the ignored `web/test-output/` directory.

The sample photos are cropped and resized adaptations of LaboroTomato © 2020 Laboro.AI Inc. under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). This project is a noncommercial demonstration. See the [project credits](../README.md) and [Ultralytics license](https://www.ultralytics.com/license).
