"""Render evaluation tables from disk, without any model or GPU dependency."""

from pathlib import Path

from .evaluate import read
from .metrics import CLASSES


def number(value, fmt):
    return format(value, fmt) if value is not None else "—"


def tables(selection, metrics):
    base, selected = metrics["baseline"], metrics["improved"]
    count_lines = [
        f'### Count error across {selected["images"]} test photos',
        "",
        f'Baseline **{selection["baseline_size"]} px at {selection["baseline"]:.2f}**. '
        f'Comparison **{selection["size"]} px at {selection["selected"]:.2f}**.',
        "",
        "| Grade | Labels | Baseline count | Selected count | Baseline MAE | Selected MAE | Baseline total error | Selected total error |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for grade in ("overall", *CLASSES):
        a, b = base["counts"][grade], selected["counts"][grade]
        pct = [number(row["percent_error"], ".2f") + "%" if row["actual"] else "—" for row in (a, b)]
        count_lines.append(
            f'| {grade} | {a["actual"]:,} | {a["predicted"]:,} | {b["predicted"]:,} | '
            f'{a["mae"]:.3f} | {b["mae"]:.3f} | {pct[0]} | {pct[1]} |'
        )

    agreement = [
        "### Ripeness on one-to-one box matches",
        "",
        "| Setting | Matched | Missed | Extra | Correct grades | Agreement | Cohen’s κ |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, row in (("Baseline", base), ("Selected", selected)):
        correct = sum(r[i] for i, r in enumerate(row["confusion"]))
        total = row["matches"]
        rate = number(correct / total if total else None, ".1%")
        agreement.append(
            f'| {label} | {total:,} | {row["missed"]:,} | {row["extra"]:,} | '
            f'{correct:,} | {rate} | {number(row["kappa"], ".3f")} |'
        )
    confusion = [
        "Rows show reference grades. Columns show the model’s grade at the selected confidence.",
        "",
        "| Reference | Unripe | Half-ripe | Ripe |",
        "|---|---:|---:|---:|",
    ]
    for grade, row in zip(CLASSES, selected["confusion"], strict=True):
        confusion.append(f"| {grade} | " + " | ".join(map(str, row)) + " |")
    return "\n\n".join("\n".join(lines) for lines in (count_lines, agreement, confusion))


def main():
    path = Path("runs/eval")
    report = tables(read(path / "selection.json"), read(path / "metrics.json"))
    comparison = Path("runs/bench/summary.json")
    if comparison.exists():
        from .compare import table

        report += "\n\n### Local vision comparison\n\n" + table(read(comparison))
    for title, folder in (("ONNX CPU benchmark", "edge"), ("SAM 3 pre-labels", "sam")):
        results = Path("runs") / folder / "results.md"
        if results.exists():
            report += f"\n\n### {title}\n\n" + results.read_text(encoding="utf-8").strip()
    dest = Path("runs/report.md")
    dest.write_text(report + "\n", encoding="utf-8")
    print(dest)


if __name__ == "__main__":
    main()
