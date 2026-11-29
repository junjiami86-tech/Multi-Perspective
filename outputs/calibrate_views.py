#!/usr/bin/env python3
"""Keep a polarity override only when it beats staying neutral on the train split."""

import argparse
import json
from pathlib import Path

LABELS = ("negative", "neutral", "positive")


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def scores(rows):
    if not rows:
        return 0.0, 0.0
    correct = sum(row["predicted"] == row["actual"] for row in rows)
    f1s = []
    for label in LABELS:
        tp = sum(row["predicted"] == label and row["actual"] == label for row in rows)
        fp = sum(row["predicted"] == label and row["actual"] != label for row in rows)
        fn = sum(row["predicted"] != label and row["actual"] == label for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return correct / len(rows), sum(f1s) / len(f1s)


def precision_on(rows, polarity):
    chosen = [row for row in rows if row.get("proposal") == polarity]
    if not chosen:
        return 0.0, 0.0, 0
    flip = sum(row["actual"] == polarity for row in chosen) / len(chosen)
    stay = sum(row["actual"] == "neutral" for row in chosen) / len(chosen)
    return flip, stay, len(chosen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    rows = load_jsonl(args.predictions)
    train_rows = [row for row in rows if row.get("split") == "train"]
    if not train_rows:
        raise SystemExit(f"No train rows in {args.predictions}")

    allowed = {}
    for polarity in ("positive", "negative"):
        flip, stay, count = precision_on(train_rows, polarity)
        allowed[polarity] = bool(count) and flip > stay
        print(
            f"[train {polarity}] n={count} flip_precision={flip:.4f} "
            f"stay_neutral_precision={stay:.4f} apply={allowed[polarity]}"
        )

    calibrated = []
    for row in rows:
        updated = dict(row)
        proposal = row.get("proposal") or ""
        single = (row.get("single_view") or {}).get("predicted") or row.get("predicted")
        if proposal in allowed and allowed[proposal]:
            updated["predicted"] = proposal
        else:
            updated["predicted"] = single
        updated["projection"] = "calibrated_quote"
        calibrated.append(updated)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for row in calibrated:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"wrote {args.out}")

    for split in ("train", "dev", "test"):
        group = [row for row in calibrated if row.get("split") == split]
        if not group:
            continue
        accuracy, macro_f1 = scores(group)
        print(f"[{split}] n={len(group)} Acc={accuracy:.4f} MacroF1={macro_f1:.4f}")
    accuracy, macro_f1 = scores([row for row in calibrated if row.get("split") in ("dev", "test")])
    print(f"[dev+test] n={sum(row.get('split') in ('dev', 'test') for row in calibrated)} Acc={accuracy:.4f} MacroF1={macro_f1:.4f}")


if __name__ == "__main__":
    main()
