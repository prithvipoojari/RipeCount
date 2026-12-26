# RipeCount

**[Try the live demo](https://prithvipoojari.github.io/RipeCount/)** · [Browser demo source and setup](web/README.md) · [Technologies used](#technologies-used) · [About me](#about-me)

Choose one of five sample photos or open your own. Select a tomato to see its predicted grade and confidence, then download the annotated photo, CSV or JSON. The detector runs in your browser, so photos stay on your device. No sign-in or API key is required.

**How far off would a tomato count be, and would the grader agree about which fruit are ripe?** RipeCount draws an instance mask for each visible tomato, assigns one of three ripeness grades and measures both errors against LaboroTomato annotations. The project treats those annotations as proxies for hand counts and expert grades.

[Local Qwen setup](docs/local.md) · [Labeling guide](docs/labeling.md) · [Failure review](results/gallery/README.md) · [Colab notebook](notebooks/RipeCount.ipynb) · [Experiment log](docs/log.md)

| Test image · IMG_1224 | Predicted masks · 2 unripe, 1 half-ripe, 2 ripe |
|---|---|
| <img src="results/IMG_1224.jpg" width="310" alt="Five tomatoes on the vine"> | <img src="results/IMG_1224-overlay.jpg" width="310" alt="Five segmented tomatoes with grades and scores"> |

This example shows all three grades. See the [largest error](#failure-gallery) for a dense cluster the same model undercounted. In a [laptop comparison](#yolo11n-seg-and-qwen3-vl-4b-on-an-8-gb-laptop-gpu), the average count was off by 2.25 tomatoes per photo with YOLO and 4.09 with Qwen3-VL 4B.

## Technologies used

| Part of the project | Technologies | What they do |
|---|---|---|
| Tomato detection | Python, PyTorch, Ultralytics YOLO11n-seg and YOLO11s-seg | Train on LaboroTomato masks and predict a separate outline and ripeness grade for each visible tomato. |
| Evaluation | NumPy, Pillow, pycocotools, SAM 3, Qwen3-VL 4B | Measure count errors and grade agreement, audit proposed masks, and compare YOLO with a local vision-language model. |
| Browser demo | HTML, CSS, JavaScript, Web Workers, ONNX Runtime Web, WebAssembly | Run the exported YOLO11n-seg model on the visitor’s device and draw the results on a canvas. |
| Grower queries | PostgreSQL, Docker Compose, Ollama, Qwen3 4B | Answer English and Spanish questions about simulated blocks using read-only SQL. The built-in parser also works without Ollama. |
| Testing | Python unittest, Node.js, Playwright, GitHub Actions | Check the saved results, compare database answers and test the browser demo on desktop and mobile layouts. |

## From photo to grower answer

```mermaid
flowchart TD
    A[LaboroTomato COCO] --> B[Convert polygons and freeze splits]
    B --> C[Train YOLO11n-seg and YOLO11s-seg]
    C --> D[Choose nano confidence on validation]
    D --> E[Save test detections and masks]
    E --> F[Count error, grade agreement and failure gallery]
    C --> G[ONNX CPU benchmark]
    B --> H[SAM 3 pre-label audit]
    E --> I[Simulated blocks and dates]
    I --> J[(PostgreSQL)]
    J --> K[Read-only counts and alert queries]
    L[English or Spanish question] --> M[Local Qwen3 or built-in parser selects tool and filters]
    M --> K
    K --> N[Answer with counts and scope]
    B --> O[Qwen3-VL on whole photos]
    E --> P[Qwen3-VL on each detected tomato]
    E --> Q[Compare counts, grades, latency and GPU memory]
    O --> Q
    P --> Q
```

## What the model got right and wrong

**Mean absolute count error fell by 20.4%, while total undercount grew from 3.46% to 7.92%.** An extra tomato in one photo can offset a missing tomato in another when counting the whole set. Both mistakes still count toward per-photo error.

| Setting | Sum of overcounts | Sum of undercounts | Absolute errors summed across photos | Shortfall across the full set |
|---|---:|---:|---:|---:|
| 512 px, confidence 0.25 | 193 | 262 | 193 + 262 = 455 | 262 − 193 = 69 |
| 640 px, confidence 0.35 | 102 | 260 | 102 + 260 = 362 | 260 − 102 = 158 |

Dividing 455 and 362 by 161 photos gives **2.83 and 2.25 tomatoes per photo**. At 640 px with the new cutoff, overcounts fell by 91 while undercounts fell by just two. With fewer extras to offset the misses, the net shortfall grew from 69 to 158 of the 1,996 labeled tomatoes.

The 640 px model counted exactly right in 52 of 161 photos. It agreed with 1,507 of 1,600 matched grades. **Half-ripe fruit were the hardest to grade** among matches. Of 270, the model called 24 unripe and 32 ripe. A grower using these counts for planning would need to check dense clusters and the middle grade.

Validation MAE was 2.705 at 512 px and 2.109 at 640 px. Both the image size and confidence changed, so the comparison measures their combined effect. [Recompute the test results](tests/test_snapshot.py) from the saved [reference boxes](results/reference.json), [baseline predictions](results/baseline.json) and [selected predictions](results/improved.json).

### Count error across 161 test photos

Baseline **512 px at 0.25**. Comparison **640 px at 0.35**.

| Grade | Labels | Baseline count | Selected count | Baseline MAE | Selected MAE | Baseline total error | Selected total error |
|---|---:|---:|---:|---:|---:|---:|---:|
| overall | 1,996 | 1,927 | 1,838 | 2.826 | 2.248 | 3.46% | 7.92% |
| unripe | 1,316 | 1,283 | 1,236 | 2.118 | 1.752 | 2.51% | 6.08% |
| half-ripe | 339 | 306 | 274 | 0.801 | 0.863 | 9.73% | 19.17% |
| ripe | 341 | 338 | 328 | 0.814 | 0.764 | 0.88% | 3.81% |

### Ripeness on one-to-one box matches

| Setting | Matched | Missed | Extra | Correct grades | Agreement | Cohen’s κ |
|---|---:|---:|---:|---:|---:|---:|
| Baseline | 1,573 | 423 | 354 | 1,484 | 94.3% | 0.891 |
| Selected | 1,600 | 396 | 238 | 1,507 | 94.2% | 0.885 |

Rows show reference grades. Columns show the model’s grade at the selected confidence.

| Reference | Unripe | Half-ripe | Ripe |
|---|---:|---:|---:|
| unripe | 1039 | 8 | 1 |
| half-ripe | 24 | 214 | 32 |
| ripe | 1 | 27 | 254 |

### How to read the numbers

- **Count MAE** averages the absolute difference in each photo, including photos with zero predictions. **Total error** is 100 × |sum of predictions − sum of labels| / sum of labels. An undercount can cancel an overcount in the total. The JSON also gives signed bias. A zero denominator is undefined.
- **Ripeness agreement** first pairs predictions and labels using box intersection over union (IoU) ≥ 0.50, regardless of grade. Each fruit can contribute once. Highest overlaps go first, with reassignment to recover additional pairs in clusters. The matching maximizes the number of valid pairs. A wrong grade stays in the confusion matrix. Cohen’s κ adjusts agreement for chance given the grade frequencies. Misses and extras are reported separately because κ only describes matched fruit.
- **Masks** separate touching fruit and distinguish fruit pixels from surrounding leaves. YOLO training uses polygon masks. The grading comparison uses boxes so that imperfect mask edges do not directly decide the grade sample. SAM pre-label quality uses mask IoU.

### YOLO11n-seg and Qwen3-VL 4B on an 8 GB laptop GPU

**On this RTX 4060 Laptop GPU with 8 GB of VRAM, fine-tuned YOLO11n-seg had lower per-photo count error and lower median latency than the quantized Qwen3-VL 4B Instruct model.** This result covers one small local model, one prompt setup and 161 LaboroTomato photos. Gemini and other hosted multimodal models were never tested. Their accuracy, latency and cost on these photos remain open questions.

YOLO11n-seg was fine-tuned on LaboroTomato. Qwen received the task description and images without task-specific training. The whole-photo pass located and graded tomatoes. The hybrid passed batches of up to nine numbered YOLO crops to Qwen and kept all 1,838 boxes fixed.

| Method | Count | Count MAE | Correct grades / matches | Agreement | Cohen's kappa | Median (ms) | p95 (ms) | Peak (MiB) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| YOLO11n-seg | 1,838 | 2.248 | 1,507 / 1,600 | 94.2% | 0.885 | 38.8 | 53.7 | 1,684 |
| Qwen3-VL 4B | 2,134 | 4.087 | 1,077 / 1,415 | 76.1% | 0.551 | 3,138.2 | 14,482.5 | 5,565 |
| YOLO + Qwen crops | 1,838 | 2.248 | 1,389 / 1,600 | 86.8% | 0.744 | 1,175.0 | 4,512.6 | 5,458 |

**Localization.** YOLO matched 1,600 of 1,996 labels and whole-photo Qwen matched 1,415. Qwen was closer on the dataset total (+6.91% versus −7.92%) but averaged 4.087 errors per photo, compared with 2.248 for YOLO. The graders saw different matched samples. Qwen hit the token limit on four photos, repeated detections until stopped on four and produced duplicate boxes on three others. The scorer kept all 161 photos and counted valid, distinct boxes.

**Grading the same fruit.** Among the 1,600 matches, Qwen corrected 44 YOLO mistakes and changed 162 correct grades to wrong ones. It called 119 of the 270 half-ripe tomatoes ripe. YOLO made that error 32 times. Every crop returned a valid grade. The hybrid cannot improve total counts because it reuses the same boxes.

For example, all three methods located the five tomatoes in [IMG_1224](results/IMG_1224.jpg). Whole-photo Qwen called the half-ripe tomato ripe. Both YOLO and the crop grader agreed with its label.

**Could a third grader help?** The local models disagreed on 261 of 1,838 crops (14.2%). Of the 213 disagreements with matched labels, YOLO was right on 162, Qwen on 44 and neither on 7. One follow-up would send only disagreements to an independent reviewer, choose a decision rule on validation and measure its accuracy, cost and latency on new photos. No cloud model was used here.

Timings start with a decoded photo after warmup. The hybrid sums separately measured detector and crop times per photo. Its peak is the higher of those two runs. GPU memory includes other processes. Read the [measurement details and limitations](docs/local.md) or [inspect the per-photo predictions](results/bench). The comparison applies to this prompt, model, dataset and laptop.

Replay the table without running any models.

```powershell
python -m ripecount.compare --bench results/bench --out replay.json
```

### Failure gallery

| IMG_1137 · 126 reference fruit | 36 detections · undercount of 90 |
|---|---|
| <img src="results/gallery/1-labels.jpg" width="310" alt="Many tiny labeled tomatoes along a trough"> | <img src="results/gallery/1-model.jpg" width="310" alt="Model misses most of the distant clusters"> |

This image accounts for 90 of 362 absolute count errors. All 12 reviewed photos together account for 195. In [IMG_1122](results/gallery/4-model.jpg), several extra boxes appear to cover real green tomatoes outside the [reference annotations](results/gallery/4-labels.jpg). Recheck these with a second labeler before treating every extra box as a hallucination.

| Primary factor from AI visual review | Clustered | Leaves or stems | Frame edge | Lighting | Other |
|---|---:|---:|---:|---:|---:|
| Photos | 4 | 3 | 1 | 1 | 3 |

The [gallery](results/gallery/README.md) ranks the 12 largest absolute count errors. The tiebreaker is missed + extra + misgraded fruit. Each review records one primary visible factor and a note. These counts describe the selected failures, and the visible factors are hypotheses about why the model failed. The HTML gallery in `runs/eval/gallery/index.html` can be refreshed after editing `categories.csv` with `python -m ripecount.gallery runs/eval/gallery`.

### How much labeling work remained?

SAM 3 found **178 of 186 labeled tomatoes**, but only 178 of its 504 proposals matched a reference. The experiment used 20 fixed test photos sampled with seed 42, the prompt **tomato** and one-to-one mask matching. The detector and grader were never trained on these proposals.

SAM 3, prompt "tomato", confidence 0.25, mask IoU >= 0.50

| Images | Labels | Proposals | Matches | Precision | Recall | Add | Delete | Fixes |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 186 | 504 | 178 | 35.3% | 95.7% | 8 | 326 | 334 |

Fixes count mask additions and deletions. Boundary review and ripeness grading remain.

The estimate averages **16.7 edits per photo** to reproduce these labels. In IMG_1122, SAM matched all 20 labels and proposed 49 more masks. Some cover visible tomatoes in the upper right and below the main bunch that have no reference. A labeler should inspect extras before deleting them. Deleting a proposal and drawing a new mask take different amounts of time, so these results cannot establish time saved.

Open the [interactive mask review](results/sam/review.html) locally and toggle **Hide matches** to see only proposed fixes. [Per-photo results](results/sam/results.json), [pre-labels](results/sam/prelabels.json) and [reference polygons](results/sam/reference.json) let the tests replay the comparison without gated weights. For a new inference run, [request access from Meta](https://huggingface.co/facebook/sam3) and follow the [SAM 3 setup instructions](docs/edge.md).

### CPU speed versus count error

ONNX Runtime 1.32.0 on an AMD Ryzen 7 7435HS laptop CPU. Each configuration processed all 161 test images at batch one after three warmups. Timing covers preprocessing, inference, suppression and mask processing. File decoding is excluded. Confidence stays at 0.25 across all four rows, which differs from the 0.35 used in the 640 px grower comparison.

| Model | Input (px) | MB | Median (ms) | p95 (ms) | Count MAE |
|---|---:|---:|---:|---:|---:|
| nano | 416 | 11.5 | 35.9 | 62.0 | 2.975 |
| nano | 640 | 11.6 | 72.1 | 98.8 | 2.503 |
| small | 416 | 40.4 | 58.2 | 78.1 | 2.876 |
| small | 640 | 40.5 | 135.6 | 152.5 | 2.832 |

Moving nano from 416 to 640 px approximately doubled median latency and reduced MAE by 0.472. The larger network had better validation mask mAP and higher count error at 640 px in this benchmark. The metrics answer different questions. [Per-photo timings and counts](results/edge.json) describe this laptop only. Phone speed, memory use and sustained performance remain unmeasured.

## Reproduce the project

### Review without training

Python 3.11+ is required. Run commands from the repository root. The saved test predictions support both questions without downloading images or setting up a database. The local parser recognizes a limited vocabulary and uses the same summary SQL in memory.

```powershell
python -m ripecount.assistant --predictions results/improved.json "How many ripe tomatoes are in block 3?"
python -m ripecount.assistant --predictions results/improved.json "¿Cuántos tomates maduros hay en el bloque 3?"
```

The 640 px output produced 1,838 detections. A local PostgreSQL 17.12 check returned the same answer as the in-memory preview. None of the 15 simulated block-days met the 60% rule. A separate synthetic case verified that exactly 3 ripe out of 5 triggers an alert.

> **Simulated block 3, all dates.** The model detected 651 tomatoes in 53 photos (104 ripe, 87 half-ripe, 460 unripe). Ripe share · 104/651 (16.0%).
>
> **Bloque 3 simulado, todas las fechas.** El modelo detectó 651 tomates en 53 fotos (104 maduros, 87 semimaduros, 460 verdes). Proporción de maduros · 104/651 (16.0%).

### Prepare the data and train YOLO

**Colab.** Run `python -m ripecount.bundle` locally. Upload [RipeCount.ipynb](notebooks/RipeCount.ipynb) to Colab, select a GPU runtime, and provide `ripecount-source.zip` when prompted. The notebook downloads the dataset and returns the trained checkpoints and evaluation files as ZIPs. Extract the final archive at the project root. GPU availability varies.

**Windows.** For a fresh local setup, use a [PyTorch build compatible with your GPU](https://pytorch.org/get-started/locally/). The following CUDA 13.0 command matches the measured laptop run. The environment in this workspace is already installed. Activating it in VS Code also works by selecting `.venv\Scripts\python.exe` as the interpreter.

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
python -m pip install -r requirements.txt
python -m ripecount.prepare
python -m ripecount.train --variant nano
```

The converter verifies the mixed release ZIP, reads the two COCO files, scales images to a 960-pixel long side and writes one normalized [YOLO polygon row](https://docs.ultralytics.com/datasets/segment/) per tomato. The original `b_` and `l_` size prefixes are discarded. Green maps to 0, half-ripened to 1 and fully ripened to 2. Reference boxes and contours use the resized image’s pixel coordinates.

| Fixed split | Photos | Unripe | Half-ripe | Ripe | Total fruit |
|---|---:|---:|---:|---:|---:|
| Train | 514 | 4,183 | 1,074 | 1,077 | 6,334 |
| Validation | 129 | 951 | 243 | 253 | 1,447 |
| Test | 161 | 1,316 | 339 | 341 | 1,996 |

Only the 643 original training photos are split, by a stable SHA-256 ranking of filenames. The official test partition is preserved. The [manifest](results/manifest.json) records the exact membership. The converter checks for repeated filenames and byte-identical photos across splits. Near-duplicate views of a plant could remain.

Both [YOLO11 segmentation](https://docs.ultralytics.com/tasks/segment/) variants start from pretrained weights. The fixed recipe uses 10 epochs, 512 px, batch 8, seed 42 and no hue shift because color is the grade signal. Validation fitness combines box and mask mAP over IoUs from 0.50 to 0.95. The best validation checkpoint is saved at `runs/<variant>/weights/best.pt`. Training refuses to overwrite an existing best checkpoint.

These are the logged epoch 10 **validation** metrics for the local RTX 4060 Laptop GPU run. The model with the best validation fitness within each training run was retained. The count evaluation above always uses nano. [Recorded dependencies](results/windows-packages.txt) accompany the experiment.

| Training history | Box mAP50 | Box mAP50–95 | Mask mAP50 | Mask mAP50–95 |
|---|---:|---:|---:|---:|
| [YOLO11n-seg](results/nano.csv) | 0.798 | 0.637 | 0.789 | 0.590 |
| [YOLO11s-seg](results/small.csv) | 0.836 | 0.688 | 0.826 | 0.640 |

### Evaluate counts and inspect failures

```powershell
python -m ripecount.evaluate
python -m ripecount.report
python -m ripecount.predict data/processed/images/test/IMG_1224.jpg
python -m unittest discover -s tests -v
```

The nano baseline uses 512 px at confidence 0.25. The 512 px validation sweep also selected 0.25, leaving no change to evaluate. The follow-up compares the same checkpoint at 640 px, giving small fruit more pixels. At each resolution, scores from 0.05 through 0.80 in 0.05 steps compete on validation count MAE. Ties favor the cutoff closest to 0.25, then the lower one. Both use class-agnostic non-maximum suppression at 0.70 box IoU and a cap of 300 detections. The [selection file](results/selection.json) is written before loading the test labels for the comparison. The 640 px output is named `improved.json` regardless of the outcome.

The local evaluation directory contains full baseline and selected predictions, including scores, boxes and mask contours. For a smaller repository, the reference and baseline files under `results/` omit contours. `ripecount.predict` accepts a local JPEG, PNG or WebP and writes an annotated photo and JSON under `runs/photos`. [GitHub Actions](.github/workflows/tests.yml) runs the tests on push and pull request. A lightweight test environment only needs Pillow, NumPy and pycocotools.

### Generate SAM 3 pre-labels and export ONNX models

```powershell
python -m ripecount.train --variant small
python -m ripecount.edge
# After access approval, install the tokenizer and supply sam3.pt as described in docs/edge.md
python -m ripecount.sam --weights sam3.pt
python -m ripecount.sam_review
python -m ripecount.report
```

Each CPU export uses static FP32 ONNX, batch one. The [benchmark protocol](docs/edge.md) fixes model sizes and resolutions in advance. Report all four configurations. Choose a deployment operating point on separate validation data and measure on the actual phone. `runs/report.md` collects the latest measured tables.

### Query PostgreSQL in English and Spanish

[Set up PostgreSQL and local Qwen](docs/analytics.md). The loader assigns **simulated** blocks 1–3 and June 1–5, 2026 to test photos. `images` retains photos with zero predictions. `detections` stores each instance. The `block_daily` view groups counts by block, date and grade. A block-day with at least one detection triggers an illustrative alert at 60% ripe.

```powershell
# After creating .env with different local DB passwords
docker compose up -d --wait
python -m ripecount.warehouse results/improved.json
python -m ripecount.assistant "Which blocks have alerts?"
# With Ollama running and qwen3:4b downloaded
python -m ripecount.assistant --ollama "¿Cuántos tomates maduros hay en el bloque 3?"
```

With `--ollama`, local Qwen3 4B selects a counts query, an alerts query or a refusal. Python validates the plan, binds the filters to fixed SQL and formats the returned numbers. The database account can read only the summary view. The model receives the question and routing instructions. Photos, database credentials and query results stay out of its prompt. Omit the flag to use the built-in parser. Both paths work without a cloud key.

## Limitations

A single public farm dataset does not represent the range of growers’ phones, lighting, cultivars or camera angles. Repeated views may count the same physical fruit twice. The target is visible fruit per photo. The results cannot establish unique yield, flavor, harvest readiness, independent expert agreement or on-device performance. The simulated farm history has no operational meaning.

## What broke and what I did next

The first validation sweep chose the baseline threshold, so I tested a larger input size with a validation-selected cutoff. It helped typical per-photo error but left a pronounced undercount in dense clusters. The next experiment would compare full-frame and tiled inference on validation and measure duplicate detections at tile boundaries. [The experiment log](docs/log.md) records setup issues, database checks and remaining access gates.

## About me

I’m **Prithvi Manjunath Poojari**, an MS in Computer Science student at Northeastern University. I work on computer vision and language model applications. In RipeCount, I explored whether a small vision-language model running on a laptop could improve [YOLO’s ripeness grades](#yolo11n-seg-and-qwen3-vl-4b-on-an-8-gb-laptop-gpu).

[Portfolio](https://prithvipoojari.com/) · [LinkedIn](https://www.linkedin.com/in/prithvipoojari/) · [GitHub](https://github.com/prithvipoojari) · [Get in touch](https://prithvipoojari.com/#contact)

## Attribution

[LaboroTomato](https://github.com/laboroai/LaboroTomato) © Laboro.AI Inc., 2020. The dataset, resized examples, adapted labels and annotated gallery are provided under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). Changes include resizing, grade consolidation, a new train/validation split, coordinate conversion and overlays. This demonstration is for noncommercial use. Contact Laboro.AI for commercial use. The dataset creator does not endorse this project. See [Ultralytics licensing](https://www.ultralytics.com/license) for the model framework and [Meta’s model card](https://huggingface.co/facebook/sam3) for SAM 3 terms. The [GitHub Pages branch](https://github.com/prithvipoojari/RipeCount/tree/gh-pages) includes the exported ONNX model for browser inference. Training checkpoints, credentials and the full dataset stay out of Git.
