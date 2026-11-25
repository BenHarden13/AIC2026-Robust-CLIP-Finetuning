"""Evaluate a prediction CSV against a labeled validation CSV (micro, macro, per-class)."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path


def load_csv(path: Path) -> dict[str, int]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.reader(f))
    if rows and rows[0][0].lower() in {"filename", "name"}:
        rows = rows[1:]
    result = {Path(r[0]).name: int(r[1]) for r in rows if r}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate filenames detected in {path}")
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pred", required=True, type=Path)
    ap.add_argument("--labels", required=True, type=Path)
    ap.add_argument("--output", type=Path, default=Path("validation_metrics.json"))
    args = ap.parse_args()

    pred = load_csv(args.pred)
    truth = load_csv(args.labels)
    missing = set(truth) - set(pred)
    if missing:
        raise ValueError(f"Missing {len(missing)} validation predictions")

    per_class = defaultdict(lambda: [0, 0])
    for name, label in truth.items():
        per_class[label][1] += 1
        per_class[label][0] += int(pred[name] == label)

    result = {
        "samples": len(truth),
        "correct": sum(v[0] for v in per_class.values()),
        "classes": len(per_class),
        "micro_accuracy": sum(v[0] for v in per_class.values()) / len(truth),
        "macro_accuracy": sum(v[0] / v[1] for v in per_class.values()) / len(per_class),
        "per_class": {
            f"{k:04d}": {"correct": v[0], "n": v[1]}
            for k, v in sorted(per_class.items())
        },
    }
    args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "per_class"}, indent=2))


if __name__ == "__main__":
    main()
