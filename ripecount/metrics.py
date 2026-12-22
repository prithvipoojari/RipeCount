"""Grower-facing evaluation. Boxes use continuous pixel coordinates (x1, y1, x2, y2)."""

from collections import Counter
from math import isfinite

CLASSES = ("unripe", "half-ripe", "ripe")


def _number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def _check_box(box):
    if (not isinstance(box, (list, tuple)) or len(box) != 4 or
            not all(map(_number, box)) or box[0] >= box[2] or box[1] >= box[3]):
        raise ValueError(f"Expected a finite xyxy box with positive area, got {box!r}")


def _overlap(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return intersection / (area_a + area_b - intersection)


def box_iou(a, b):
    """Intersection area divided by union area. Touching edges have zero overlap."""
    _check_box(a)
    _check_box(b)
    return _overlap(a, b)


def match_iou(matrix, threshold=0.5):
    """Return one-to-one (label, prediction) indices at IoU >= threshold.

    Start with highest overlap, breaking ties by input order. In a cluster,
    reassign a pair only when this allows an additional match. This maximizes
    the number of matches, with no guarantee of maximum summed IoU.
    """
    if not _number(threshold) or not 0 <= threshold <= 1:
        raise ValueError("IoU threshold must be between 0 and 1")
    edges = []
    neighbors = [[] for _ in matrix]
    for i, row in enumerate(matrix):
        if len(row) != len(matrix[0]):
            raise ValueError("IoU matrix must be rectangular")
        for j, overlap in enumerate(row):
            if not _number(overlap) or not 0 <= overlap <= 1:
                raise ValueError("IoUs must be finite numbers between 0 and 1")
            if overlap >= threshold:
                edges.append((-overlap, i, j))

    owner = {}  # prediction index -> label index
    paired = set()
    for _, i, j in sorted(edges):
        neighbors[i].append(j)
        if i not in paired and j not in owner:
            owner[j] = i
            paired.add(i)

    def assign(i, visited):
        for j in neighbors[i]:
            if j in visited:
                continue
            visited.add(j)
            if j not in owner or assign(owner[j], visited):
                owner[j] = i
                return True
        return False

    for i in range(len(matrix)):
        if i not in paired:
            assign(i, set())
    return sorted((i, j) for j, i in owner.items())


def match_boxes(labels, predictions):
    """Pair already validated boxes without using their ripeness grades."""
    return match_iou([[_overlap(a["box"], b["box"]) for b in predictions] for a in labels])


def cohen_kappa(confusion):
    """Unweighted agreement beyond chance. Undefined with no pairs or chance = 1."""
    if (not confusion or any(len(row) != len(confusion) for row in confusion)
            or any(type(n) is not int or n < 0 for row in confusion for n in row)):
        raise ValueError("Expected a square matrix of nonnegative integer counts")
    total = sum(map(sum, confusion))
    correct = sum(row[i] for i, row in enumerate(confusion))
    # Multiply numerator and denominator by total squared to avoid rounding p_e.
    chance = sum(sum(row) * sum(col) for row, col in zip(confusion, zip(*confusion)))
    if total * total == chance:
        return None
    return (total * correct - chance) / (total * total - chance)


def _check_instances(name, instances):
    if not isinstance(instances, list):
        raise ValueError(f"{name}: expected a list of fruit, possibly empty")
    for instance in instances:
        if (not isinstance(instance, dict) or type(instance.get("cls")) is not int
                or not 0 <= instance["cls"] < len(CLASSES)):
            raise ValueError(f"{name}: expected a class ID in 0..{len(CLASSES) - 1}")
        _check_box(instance.get("box"))
        if "score" in instance:
            score = instance["score"]
            if not _number(score) or not 0 <= score <= 1:
                raise ValueError(f"{name}: score must be between 0 and 1")


def evaluate(truth, preds):
    """Compare two image-name -> list of fruit mappings, including empty images.

    Percent error uses the absolute difference of dataset totals. Bias preserves
    the sign. Both are undefined (JSON null) when the actual total is zero.
    Mismatched grades count as matches for localization and off-diagonal entries
    for agreement. Missing and extra fruit affect counts but stay out of kappa.
    """
    if not truth or truth.keys() != preds.keys():
        raise ValueError("Use identical nonempty image sets. Record no detections as [].")
    counts = {name: {"actual": 0, "predicted": 0, "mae": 0} for name in ("overall", *CLASSES)}
    confusion = [[0] * len(CLASSES) for _ in CLASSES]
    failures = []
    matches = 0
    for name in sorted(truth):
        labels, guesses = truth[name], preds[name]
        _check_instances(name, labels)
        _check_instances(name, guesses)
        actual = Counter(CLASSES[obj["cls"]] for obj in labels)
        predicted = Counter(CLASSES[obj["cls"]] for obj in guesses)
        actual["overall"], predicted["overall"] = len(labels), len(guesses)
        for stage, stats in counts.items():
            stats["actual"] += actual[stage]
            stats["predicted"] += predicted[stage]
            stats["mae"] += abs(actual[stage] - predicted[stage])

        # Match before looking at classes so wrong grades remain visible.
        pairs = match_boxes(labels, guesses)
        matches += len(pairs)
        misgraded = 0
        for i, j in pairs:
            a, b = labels[i]["cls"], guesses[j]["cls"]
            confusion[a][b] += 1
            misgraded += a != b
        missed, extra = len(labels) - len(pairs), len(guesses) - len(pairs)
        if missed or extra or misgraded:
            failures.append({
                "image": name, "actual": len(labels), "predicted": len(guesses),
                "abs_error": abs(len(labels) - len(guesses)),
                "missed": missed, "extra": extra, "misgraded": misgraded,
            })

    for stats in counts.values():
        stats["mae"] /= len(truth)
        total = stats["actual"]
        bias = 100 * (stats["predicted"] - total) / total if total else None
        stats["bias_pct"] = bias
        stats["percent_error"] = abs(bias) if bias is not None else None
    failures.sort(key=lambda f: (-f["abs_error"], -f["missed"] - f["extra"] - f["misgraded"]))
    return {
        "counts": counts, "images": len(truth), "matches": matches,
        "missed": counts["overall"]["actual"] - matches,
        "extra": counts["overall"]["predicted"] - matches,
        "confusion": confusion, "kappa": cohen_kappa(confusion), "failures": failures,
    }
