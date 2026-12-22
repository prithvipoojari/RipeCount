"""Score saved YOLO, whole-photo Qwen and crop-grading runs without loading models."""

import argparse
import math
import statistics
from pathlib import Path

from .evaluate import read, save
from .metrics import evaluate, match_boxes
from .report import number


def _measurement(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _score(truth, run, detector=None):
    """Combine serial stage timings per photo before computing percentiles."""
    metrics = evaluate(truth, run["predictions"])
    del metrics["failures"]  # The summary keeps aggregates. Individual runs retain all boxes.
    times = run["latency_ms"]
    if times.keys() != truth.keys() or not all(map(_measurement, times.values())):
        raise ValueError("Expected one finite nonnegative latency per reference photo")
    gpu = run["gpu"]
    if (not all(_measurement(gpu.get(k)) for k in ("baseline_mib", "peak_mib", "sample_interval_ms"))
            or gpu["baseline_mib"] > gpu["peak_mib"] or not gpu["sample_interval_ms"]):
        raise ValueError("Invalid sampled GPU memory or sampling interval")
    peak = gpu["peak_mib"]
    issues = run.get("issues", {})
    if (not isinstance(issues, dict) or not issues.keys() <= truth.keys()
            or any(not isinstance(row, list) or not all(isinstance(s, str) for s in row)
                   for row in issues.values())):
        raise ValueError("Expected issue messages grouped by reference photo")
    flagged = {name for name in issues if issues[name]}

    if detector is not None:
        for name, regraded in run["predictions"].items():
            detections = detector["predictions"][name]
            if [d["box"] for d in detections] != [d["box"] for d in regraded]:
                raise ValueError(f"{name}: crop grading must preserve YOLO boxes in order")
        times = {name: ms + detector["latency_ms"][name] for name, ms in times.items()}
        # The models ran separately. The peak describes the busier stage, including other apps.
        peak = max(peak, detector["gpu"]["peak_mib"])
        flagged.update(name for name, notes in detector.get("issues", {}).items() if notes)

    total = metrics["counts"]["overall"]
    matches = metrics["matches"]
    correct = sum(row[i] for i, row in enumerate(metrics["confusion"]))
    ordered = sorted(times.values())
    return {
        **metrics,
        "precision": matches / total["predicted"] if total["predicted"] else None,
        "recall": matches / total["actual"] if total["actual"] else None,
        "correct": correct,
        "agreement": correct / matches if matches else None,
        "median_ms": statistics.median(ordered),
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1],
        "peak_mib": peak,
        "issue_images": len(flagged),
    }


def summarize(truth, yolo, qwen, crops):
    manifests = {r.get("metadata", {}).get("manifest_sha256") for r in (yolo, qwen, crops)}
    if len(manifests) != 1:
        raise ValueError("Run manifests do not match")
    for field in ("model", "digest", "ollama"):
        if qwen.get("metadata", {}).get(field) != crops.get("metadata", {}).get(field):
            raise ValueError(f"Vision runs disagree on {field}")
    summary = {
        "yolo": _score(truth, yolo),
        "qwen": _score(truth, qwen),
        "hybrid": _score(truth, crops, detector=yolo),
    }
    # Both graders saw exactly these matched fruit, so we can count wins and losses directly.
    paired = {"both_correct": 0, "both_wrong": 0, "fixed_by_qwen": 0, "broken_by_qwen": 0}
    review = {"all_disagreements": 0, "matched_disagreements": 0, "both_wrong_on_disagreement": 0}
    for name, labels in truth.items():
        original, regraded = yolo["predictions"][name], crops["predictions"][name]
        review["all_disagreements"] += sum(
            a["cls"] != b["cls"] for a, b in zip(original, regraded, strict=True))
        for i, j in match_boxes(labels, original):
            actual = labels[i]["cls"]
            if original[j]["cls"] == actual:
                key = "both_correct" if regraded[j]["cls"] == actual else "broken_by_qwen"
            else:
                key = "fixed_by_qwen" if regraded[j]["cls"] == actual else "both_wrong"
            paired[key] += 1
            if original[j]["cls"] != regraded[j]["cls"]:
                review["matched_disagreements"] += 1
                review["both_wrong_on_disagreement"] += key == "both_wrong"
    summary["hybrid"]["paired_grades"] = paired
    summary["hybrid"]["review"] = review
    return summary


def table(summary):
    lines = [
        "| Method | Count | Count MAE | Correct grades / matches | Agreement | Cohen's kappa | Median (ms) | p95 (ms) | Peak (MiB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for key, method in (("yolo", "YOLO11n-seg"), ("qwen", "Qwen3-VL 4B"), ("hybrid", "YOLO + Qwen crops")):
        row = summary[key]
        overall = row["counts"]["overall"]
        lines.append(
            f'| {method} | {overall["predicted"]:,} | {overall["mae"]:.3f} | '
            f'{row["correct"]:,} / {row["matches"]:,} | {number(row["agreement"], ".1%")} | '
            f'{number(row["kappa"], ".3f")} | {row["median_ms"]:,.1f} | '
            f'{row["p95_ms"]:,.1f} | {row["peak_mib"]:,.0f} |'
        )
    return "\n".join(lines)


def read_runs(folder):
    if any(folder.glob("*.partial.json")):
        raise ValueError("An incomplete benchmark is present. Resume that stage before scoring.")
    return [read(folder / f"{name}.json") for name in ("yolo", "qwen", "crops")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, default=Path("runs/bench"))
    parser.add_argument("--reference", type=Path, default=Path("results/reference.json"))
    parser.add_argument("--out", type=Path, help="Defaults to summary.json in the benchmark directory")
    args = parser.parse_args()
    runs = read_runs(args.bench)
    summary = summarize(read(args.reference), *runs)
    save(args.out or args.bench / "summary.json", summary)
    print(table(summary))


if __name__ == "__main__":
    main()
