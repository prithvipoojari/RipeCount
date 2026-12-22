# SAM 3 pre-labels and ONNX CPU benchmarks

## Would the pre-labels help a grader?

**Reproducing this run requires access to SAM 3.** Sign in to [Meta’s SAM 3 page](https://huggingface.co/facebook/sam3), review the terms and request access. Once approved, [download the pinned checkpoint](https://huggingface.co/facebook/sam3/resolve/3c879f39826c281e95690f02c7821c4de09afae7/sam3.pt?download=true) and put `sam3.pt` in the project root. [Ultralytics’ SAM 3 instructions](https://docs.ultralytics.com/models/sam-3#installation) describe the access gate and CLIP tokenizer dependency. Leave the weights and credentials out of Git.

Verify the downloaded file with `Get-FileHash sam3.pt -Algorithm SHA256`. The expected digest for this revision is `9999e2341ceef5e136daa386eecb55cb414446a00ac2b55eb2dfd2f7c3cf8c9e`.

With the project dependencies installed and a GPU available, run from the repository root.

```powershell
python -m pip install git+https://github.com/ultralytics/CLIP.git@90b7aac257b617c8fe7c17bffe4196b8bc9fd26a
python -m ripecount.sam --weights sam3.pt --device 0
python -m ripecount.sam_review
```

The script shuffles sorted test filenames with seed 42 and takes up to 20. Specify `--limit 0` for the entire split. Fix the sample, prompt and threshold before looking at results. The text predictor asks for **tomato** at 1008 px and confidence 0.25. Each reference fruit can have several visible pieces, which we combine into one mask before scoring. Neither grade nor box overlap affects this score.

- A match requires intersection over union of at least 0.50 between the two masks. Each fruit and proposal can be used once.
- Precision divides matches by proposed masks. Recall divides matches by labeled fruit. Counts are pooled across images. A zero denominator gives an undefined rate.
- The edit estimate adds one deletion per extra proposal and one drawing per missed fruit. A poor mask below threshold counts as both. A labeler might repair it in one edit. Accepted masks still need inspection and a ripeness grade. Measuring time saved would require a separate study.

Inspect the table in `runs/sam/results.md` and image-level counts in `results.json`. The adjacent `prelabels.json` maps each filename to scored masks encoded as COCO run lengths. Use `pycocotools.mask.decode(proposal["segmentation"])` to recover a mask without merging neighboring tomatoes. The reference file preserves the photo dimensions and source polygons. During prediction, SAM removes duplicate proposals using box NMS at 0.70. The subsequent matching step uses mask IoU at 0.50.

Open `runs/sam/review.html` locally. The left panel shows reference masks and the right panel shows proposals. Hide matches to inspect potential additions in yellow and deletions in pink. Toggle the photos alone to check whether an extra prediction covers visible fruit that lacks a reference. Display contours are traced for inspection. The metric uses the full binary masks.

## How do model size and resolution affect count error?

Copy both trained checkpoints to `runs/nano/weights/best.pt` and `runs/small/weights/best.pt` on the laptop. Use the same prepared dataset and keep other CPU-intensive tasks idle.

```powershell
python -m ripecount.edge
```

The [Ultralytics ONNX exporter](https://docs.ultralytics.com/integrations/onnx) produces one static FP32 graph for each model at 416 and 640 pixels. Each graph runs on ONNX Runtime’s CPU provider. Three untimed warmups precede one pass over the full test split in sorted order. The timer starts after image decoding and covers the whole prediction call, including resizing, inference, suppression and mask processing. Every row uses batch size one, confidence 0.25, class-agnostic suppression at box IoU 0.70 and a cap of 300 detections.

Compare median and 95th percentile latency with count MAE in `runs/edge/results.md`. The p95 value is the observation at rank `ceil(0.95 × N)` in ascending order. The adjacent `results.json` records environment details and every timing and count. Report all four rows. Make deployment choices on validation data. **Laptop CPU measurements only approximate a phone.** A phone still needs compatible preprocessing, mask decoding and direct measurements of latency, memory and power.
