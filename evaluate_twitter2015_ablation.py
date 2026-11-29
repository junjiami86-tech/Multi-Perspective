#!/usr/bin/env python3
"""Offline dev ablations for saved Twitter2015 multi-perspective predictions."""

import argparse
import json
from collections import Counter
from pathlib import Path

LABELS = ("negative", "neutral", "positive")
VIEWS = ("psychologist", "experiencer", "bystander")


def scores(rows, prediction_key):
    if not rows:
        return 0.0, 0.0
    correct = sum(row[prediction_key] == row["actual"] for row in rows)
    f1s = []
    for label in LABELS:
        tp = sum(row[prediction_key] == label and row["actual"] == label for row in rows)
        fp = sum(row[prediction_key] == label and row["actual"] != label for row in rows)
        fn = sum(row[prediction_key] != label and row["actual"] == label for row in rows)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1s.append(2 * precision * recall / (precision + recall) if precision + recall else 0.0)
    return correct / len(rows), sum(f1s) / len(f1s)


def vote(row, views, tie_fallback):
    counts = Counter(row["perspectives"][view]["predicted"] for view in views)
    highest = max(counts.values())
    winners = [label for label, count in counts.items() if count == highest]
    if len(winners) == 1:
        return winners[0]
    return tie_fallback(row)


def view_labels(row):
    return [row.get("perspectives", {}).get(view, {}).get("predicted", "unknown") for view in VIEWS]


def consensus_else_single(row, single_label):
    """Use the shared three-view label when all perspectives agree; otherwise keep the single-prompt label."""
    labels = view_labels(row)
    if all(label in LABELS for label in labels) and len(set(labels)) == 1:
        return labels[0]
    return single_label


def revised_projection(row, single_label):
    """Keep a unanimous label, keep positive when only the bystander dissents, and use the single-prompt label for every other disagreement."""
    labels = view_labels(row)
    if all(label in LABELS for label in labels) and len(set(labels)) == 1:
        return labels[0]
    if labels == ["positive", "positive", "neutral"]:
        return "positive"
    return single_label


RULES = {
    "consensus_else_single": consensus_else_single,
    "revised_projection": revised_projection,
}


def align_key(row):
    return (row.get("split"), row.get("image_id"), row.get("aspect"), row.get("text"))


def load_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def fuse_predictions(multi_rows, single_rows, rule_name):
    choose = RULES[rule_name]
    single_by_key = {align_key(row): row for row in single_rows}
    fused = []
    missing = 0
    for row in multi_rows:
        single = single_by_key.get(align_key(row))
        if single is None:
            missing += 1
            single_label = "unknown"
        else:
            single_label = single.get("predicted", "unknown")
        updated = dict(row)
        updated["projection_predicted"] = row.get("predicted", "unknown")
        updated["single_predicted"] = single_label
        updated["predicted"] = choose(row, single_label)
        updated["projection"] = rule_name
        fused.append(updated)
    if missing:
        raise SystemExit(f"{missing} multi-view rows have no matching single-view prediction")
    return fused


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("predictions", type=Path)
    parser.add_argument("--split", default="dev")
    parser.add_argument("--single-predictions", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--rule", choices=tuple(RULES), default="revised_projection")
    args = parser.parse_args()

    rows = load_jsonl(args.predictions)
    if args.single_predictions:
        fused = fuse_predictions(rows, load_jsonl(args.single_predictions), args.rule)
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            with args.out.open("w", encoding="utf-8") as handle:
                for row in fused:
                    handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"wrote {args.out}")
        report_rows = fused if args.split == "all" else [row for row in fused if row.get("split") == args.split]
        if not report_rows:
            raise SystemExit(f"No rows for {args.split} in {args.predictions}")
        splits = [] if args.split != "all" else sorted({row.get("split") for row in fused})
        groups = [("overall", report_rows)] if args.split != "all" else [("overall", fused)]
        groups.extend((split, [row for row in fused if row.get("split") == split]) for split in splits)
        for name, group in groups:
            acc, f1 = scores(group, "predicted")
            agreed = sum(len(set(view_labels(row))) == 1 for row in group)
            print(f"[{name}] n={len(group)} Acc={acc:.4f} MacroF1={f1:.4f} agreed={agreed}")
        return

    rows = [row for row in rows if row.get("split") == args.split]
    if not rows:
        raise SystemExit(f"No rows for {args.split} in {args.predictions}")

    def valid_views(row):
        return all(row.get("perspectives", {}).get(v, {}).get("predicted") in LABELS for v in VIEWS)

    usable_rows = [row for row in rows if valid_views(row)]
    results = {}
    for view in VIEWS:
        results[view] = [row.get("perspectives", {}).get(view, {}).get("predicted", "unknown") for row in rows]
    results["projection_all"] = [row.get("predicted", "unknown") for row in rows]
    results["vote_psychologist_experiencer"] = [
        vote(row, VIEWS[:2], lambda r: r["perspectives"]["psychologist"]["predicted"]) if valid_views(row) else "unknown" for row in rows
    ]
    results["vote_psychologist_bystander"] = [
        vote(row, (VIEWS[0], VIEWS[2]), lambda r: r["perspectives"]["psychologist"]["predicted"]) if valid_views(row) else "unknown" for row in rows
    ]
    results["vote_experiencer_bystander"] = [
        vote(row, VIEWS[1:], lambda r: r["perspectives"]["experiencer"]["predicted"]) if valid_views(row) else "unknown" for row in rows
    ]
    results["vote_all"] = [
        vote(row, VIEWS, lambda r: r["perspectives"]["psychologist"]["predicted"]) if valid_views(row) else "unknown" for row in rows
    ]
    results["projection_on_disagreement"] = [
        (row["predicted"] if len({row["perspectives"][v]["predicted"] for v in VIEWS}) > 1
         else row["perspectives"]["psychologist"]["predicted"])
        if valid_views(row) else "unknown"
        for row in rows
    ]

    print(f"split={args.split} n={len(rows)} usable_three_view={len(usable_rows)}")
    for name, predictions in results.items():
        scored = [dict(row, ablation_prediction=prediction) for row, prediction in zip(rows, predictions)]
        acc, f1 = scores(scored, "ablation_prediction")
        print(f"{name:34s} Acc={acc:.4f} MacroF1={f1:.4f}")

    disagreements = [row for row in usable_rows if len({row["perspectives"][v]["predicted"] for v in VIEWS}) > 1]
    changed = [row for row in disagreements if row["predicted"] != row["perspectives"]["psychologist"]["predicted"]]
    improved = sum(row["predicted"] == row["actual"] and row["perspectives"]["psychologist"]["predicted"] != row["actual"] for row in changed)
    harmed = sum(row["predicted"] != row["actual"] and row["perspectives"]["psychologist"]["predicted"] == row["actual"] for row in changed)
    print(f"perspective_disagreement={len(disagreements)}/{len(rows)}")
    print(f"projection_changed_from_psychologist={len(changed)} helped={improved} harmed={harmed}")


if __name__ == "__main__":
    main()
