# Run the local models

RipeCount uses [Qwen3-VL 4B Instruct](https://ollama.com/library/qwen3-vl:4b-instruct) to locate or grade tomatoes and [Qwen3 4B](https://ollama.com/library/qwen3:4b) to interpret questions. The two models run separately. The Python client connects directly to Ollama at `127.0.0.1:11434`. No hosted model account or API key is needed.

## Start Ollama

**On the prepared Windows laptop**, the portable program is under `data\ollama` and both downloads live in `data\ollama-models`. If Ollama is already listening, skip startup. To restart it after a reboot, run this from the repo root in a PowerShell window and leave that window open.

```powershell
.\scripts\serve-local.cmd
```

The launcher sets the project model directory, disables Ollama cloud features, binds to loopback and allows one loaded model and one request at a time. Verify that both models are available in a second window.

```powershell
.\data\ollama\ollama.exe list
```

**On a fresh machine**, [install Ollama](https://docs.ollama.com/) and start its server. With a standalone CLI, set `OLLAMA_NO_CLOUD=1` in the server environment and run `ollama serve`. With the Windows portable archive you can instead extract the [official Windows AMD64 ZIP](https://github.com/ollama/ollama/releases) under `data\ollama`, use the launcher above and substitute `.\data\ollama\ollama.exe` for `ollama` below. Pull just the models you need. Only installation and downloads require an internet connection.

```powershell
ollama pull qwen3-vl:4b-instruct
ollama pull qwen3:4b
```

## Try one photo and one question

Use the repository Python environment with the [project dependencies](../requirements.txt) installed. The sample photo and its YOLO predictions ship in Git. The following commands do not train anything.

```powershell
python -m ripecount.vision qwen --image results/IMG_1224.jpg
python -m ripecount.vision crops --image results/IMG_1224.jpg --boxes results/improved.json
python -m ripecount.assistant --ollama --predictions results/improved.json "How many ripe tomatoes are in block 3?"
```

The first command saves whole-photo predictions. The second uses the boxes for that filename in the supplied JSON and saves new grades in the same order. Use the exact same photo and pixel dimensions that produced the boxes. Both write to `runs/bench`. The third queries the saved YOLO snapshot using the [read-only assistant](analytics.md). The language model selects a query and filters. SQL computes the answers.

## Reproduce the comparison

To replay the published scores from saved predictions, use Python 3.11+ from the repository root. This command needs no GPU, Ollama server, model downloads or dataset.

```powershell
python -m ripecount.compare --bench results/bench --out replay.json
```

To repeat **inference**, first [prepare the dataset, train nano and run the validation sweep](../README.md#reproduce-the-project). Use one NVIDIA GPU with a CUDA PyTorch environment. The scripts measure device 0 using NVML. Close other GPU workloads. Run `ollama ps` and stop any resident model with `ollama stop MODEL_NAME` before measuring the detector.

```powershell
python -m ripecount.bench_gpu
python -m ripecount.vision qwen
ollama stop qwen3-vl:4b-instruct
python -m ripecount.vision crops
python -m ripecount.compare
```

The detector verifies the split, checkpoint and suppression settings against `runs/eval/selection.json`. Vision runs checkpoint each completed image under `runs/bench`. Repeat the interrupted command to resume with the same model, prompt and inputs. The final scorer requires all three runs to cover the exact reference image set and the hybrid to preserve every box in order. The default labels come from `results/reference.json`. To score your local labels, pass `--reference data/processed/test.json`.

## What each model sees

**Detector.** YOLO11n-seg uses the original 640 px validation-selected setting. It generates candidates at confidence 0.01, applies class-agnostic suppression at IoU 0.70 and keeps scores of 0.35 or higher for the published run. The timing includes the segmentation predictor and transferring box results to the CPU. The comparison uses boxes and excludes tracing mask contours.

**Whole photo.** Qwen3-VL receives one prepared photo with a 960 px long side, encoded losslessly as PNG. It predicts a normalized box and grade for each tomato without seeing YOLO output or a reference count. The client maps the [0–1,000 coordinate range](https://github.com/QwenLM/Qwen3-VL/blob/main/cookbooks/2d_grounding.ipynb) to the actual width and height. It rejects invalid rows and retains the first occurrence of each exact box.

On validation, one response repeated a box indefinitely. The final prompt asks the model to stop after listing each fruit once. Generation uses a repetition penalty of 1.08 and stops after three consecutive identical detections. If repetition or the token limit interrupts the response, only complete rows before the cutoff can count. An unusable response scores as zero detections. These events are recorded by filename under `issues`. A transport error interrupts the run for resumption.

**Crop grading.** Each YOLO box is rounded outward and clipped to the image. The crop is resized to 192 px on its longest side. To limit processing overhead, the client packs up to nine crops from the same photo in a numbered grid. The model gives one grade per number. It sees neighboring tiles and any background inside the box. It receives no YOLO grades, scores, masks or reference labels. A wrong number of grades would invalidate the whole grid. The client flags each unavailable grade and retains the original YOLO grade for that detection.

Both prompts use the same [color conventions](labeling.md). The vision runs use temperature 0, seed 42, a 4,096-token context and structured output. The maximum generated lengths are 3,072 tokens for a whole photo and 96 for a grid. The saved runs record the prompt, schema, Ollama version, quantization and model digest. Model tags and GPU timings can change.

The original YOLO test results were already known. Prompt and output-handling checks used validation images only. The detector and the two Qwen paths use the same 161 test files, with no relabeling or deletion of hard photos. The experiment is a follow-up on a public benchmark. A new farm and unseen camera setup would be a stronger test of generalization.

The whole-photo process stopped after saving 151 images. The same command resumed from its checkpoint after repeating the validation warmups. The report includes one timing per image and the higher sampled memory peak across the two sessions. The pause and repeated warmups are excluded from photo latency.

## Reading the timings

- All stages start from decoded images, process one photo at a time and warm up on three validation photos. Timings exclude model loading, file reads and saving. They include preprocessing, inference and conversion to box or grade predictions. The Ollama timings also include PNG and base64 encoding, localhost HTTP and JSON parsing.
- The hybrid uses two separate stages. Sum a photo’s measured detector and crop times before computing the median and nearest-rank p95. This estimates serial processing with both stages warm. It excludes model swaps and does not measure simultaneous residency.
- NVML samples total device memory in use every 10 ms. Peaks include startup, warmup, Windows and other processes. Short spikes can fall between samples. The hybrid peak is the larger of the two separate stage peaks. Each run records its baseline and peak in MiB.
- The comparison measures an application on one laptop. Input dimensions, training, output formats and runtime overhead differ. A fine-tuned segmenter gets examples from this dataset. The vision-language model receives instructions without task-specific fine-tuning. Its pretraining data may include public images.
