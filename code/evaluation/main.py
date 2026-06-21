"""
evaluation/main.py — Evaluate and compare strategy outputs against sample_claims.csv.

Usage:
    # Compare both strategies (requires both prediction files to exist)
    python evaluation/main.py

    # Evaluate a single strategy's predictions
    python evaluation/main.py --predictions ../sample_output.csv

    # Explicitly compare two files
    python evaluation/main.py --strategy-a ../sample_output.csv --strategy-b ../sample_output_b.csv

Generate predictions first:
    python main.py --sample              # → sample_output.csv   (Strategy A)
    python main.py --sample --strategy b # → sample_output_b.csv (Strategy B)
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from utils import load_csv_as_dicts

# Fields evaluated with exact string match
EXACT_FIELDS = [
    "claim_status",
    "evidence_standard_met",
    "valid_image",
    "severity",
    "issue_type",
    "object_part",
]

# Fields evaluated as order-insensitive sets
SET_FIELDS = [
    "risk_flags",
    "supporting_image_ids",
]

ALL_FIELDS = EXACT_FIELDS + SET_FIELDS


def parse_set_field(value: str) -> set[str]:
    if not value or value.strip().lower() == "none":
        return {"none"}
    return {v.strip() for v in value.split(";") if v.strip()}


def evaluate(ground_truth: list[dict], predictions: list[dict]) -> dict:
    """
    Compare predictions to ground truth row-by-row.
    Returns accuracy metrics dict.
    """
    n = len(ground_truth)
    if n == 0:
        return {"error": "No ground truth rows", "overall_accuracy": 0.0}

    pred_lookup = {(p["user_id"], p["image_paths"]): p for p in predictions}
    field_correct: dict[str, int] = {f: 0 for f in ALL_FIELDS}
    matched = 0
    per_row_results = []

    for gt in ground_truth:
        key = (gt["user_id"], gt["image_paths"])
        pred = pred_lookup.get(key)
        if pred is None:
            per_row_results.append({"user_id": gt["user_id"], "matched": False})
            continue

        matched += 1
        row_result = {"user_id": gt["user_id"], "matched": True, "fields": {}}

        for field in EXACT_FIELDS:
            gt_val = str(gt.get(field, "")).strip().lower()
            pred_val = str(pred.get(field, "")).strip().lower()
            correct = gt_val == pred_val
            if correct:
                field_correct[field] += 1
            row_result["fields"][field] = {"gt": gt_val, "pred": pred_val, "correct": correct}

        for field in SET_FIELDS:
            gt_set = parse_set_field(gt.get(field, ""))
            pred_set = parse_set_field(pred.get(field, ""))
            correct = gt_set == pred_set
            if correct:
                field_correct[field] += 1
            row_result["fields"][field] = {
                "gt": sorted(gt_set),
                "pred": sorted(pred_set),
                "correct": correct,
            }

        per_row_results.append(row_result)

    per_field_accuracy = {
        f: round(field_correct[f] / matched, 3) if matched > 0 else 0.0
        for f in ALL_FIELDS
    }
    overall = round(
        sum(field_correct.values()) / (matched * len(ALL_FIELDS)) if matched > 0 else 0.0,
        3,
    )

    return {
        "total": n,
        "matched": matched,
        "per_field_accuracy": per_field_accuracy,
        "overall_accuracy": overall,
        "per_row": per_row_results,
    }


def _strategy_label(name: str, results: dict) -> list[str]:
    lines = [
        f"Strategy {name}:",
        f"  Matched  : {results['matched']}/{results['total']}",
        f"  Overall  : {results['overall_accuracy']:.1%}",
    ]
    for field, acc in results["per_field_accuracy"].items():
        bar = "#" * int(acc * 25)
        lines.append(f"  {field:<35} {acc:.1%}  {bar}")
    return lines


def print_single_report(label: str, results: dict) -> None:
    print(f"\n{'=' * 62}")
    print(f"EVALUATION REPORT — {label}")
    print(f"{'=' * 62}")
    print(f"Total ground truth rows : {results['total']}")
    print(f"Matched predictions     : {results['matched']}")
    print()
    print("Per-field accuracy:")
    for field, acc in results["per_field_accuracy"].items():
        bar = "#" * int(acc * 30)
        print(f"  {field:<35} {acc:.1%}  {bar}")
    print()
    print(f"Overall accuracy: {results['overall_accuracy']:.1%}")
    print(f"{'=' * 62}")

    failures = [
        r for r in results.get("per_row", [])
        if r.get("matched") and any(not v["correct"] for v in r.get("fields", {}).values())
    ]
    if failures:
        print(f"\nMismatched rows ({len(failures)}):")
        for row in failures:
            print(f"\n  user_id: {row['user_id']}")
            for field, info in row["fields"].items():
                if not info["correct"]:
                    print(f"    {field}: expected={info['gt']}  got={info['pred']}")


def print_comparison_report(results_a: dict, results_b: dict) -> str:
    """Print a side-by-side comparison and return the winner label ('A' or 'B' or 'TIE')."""
    print(f"\n{'=' * 70}")
    print("STRATEGY COMPARISON")
    print(f"{'=' * 70}")
    print(f"{'Field':<35} {'Strategy A':>12} {'Strategy B':>12} {'Winner':>8}")
    print(f"{'-' * 35} {'-' * 12} {'-' * 12} {'-' * 8}")

    a_wins, b_wins = 0, 0
    for field in ALL_FIELDS:
        acc_a = results_a["per_field_accuracy"].get(field, 0.0)
        acc_b = results_b["per_field_accuracy"].get(field, 0.0)
        if acc_a > acc_b:
            winner = "A"
            a_wins += 1
        elif acc_b > acc_a:
            winner = "B"
            b_wins += 1
        else:
            winner = "TIE"
        print(f"  {field:<33} {acc_a:>11.1%} {acc_b:>12.1%} {winner:>8}")

    overall_a = results_a["overall_accuracy"]
    overall_b = results_b["overall_accuracy"]
    print(f"{'=' * 70}")
    print(f"  {'OVERALL':<33} {overall_a:>11.1%} {overall_b:>12.1%}")
    print(f"{'=' * 70}")

    margin = abs(overall_a - overall_b)
    if margin < 0.05:
        winner = "A"  # within 5% → prefer A (simpler, lower cost)
        verdict = f"WINNER: Strategy A (within 5% margin — prefer simpler/cheaper; Δ={margin:.1%})"
    elif overall_a >= overall_b:
        winner = "A"
        verdict = f"WINNER: Strategy A (overall {overall_a:.1%} vs {overall_b:.1%}; Δ={margin:.1%})"
    else:
        winner = "B"
        verdict = f"WINNER: Strategy B (overall {overall_b:.1%} vs {overall_a:.1%}; Δ={margin:.1%})"

    print(f"\n{verdict}")
    print(f"Field wins — A: {a_wins}  B: {b_wins}")
    return winner


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate claim predictions against ground truth and compare strategies"
    )
    parser.add_argument("--predictions", default=None, help="Single predictions CSV to evaluate.")
    parser.add_argument("--strategy-a", default=None, help="Strategy A predictions CSV.")
    parser.add_argument("--strategy-b", default=None, help="Strategy B predictions CSV.")
    parser.add_argument(
        "--ground-truth", default=None,
        help="Ground truth CSV. Defaults to dataset/sample_claims.csv.",
    )
    args = parser.parse_args()

    repo_root = Path(__file__).parent.parent.parent
    dataset_dir = repo_root / "dataset"

    gt_path = Path(args.ground_truth) if args.ground_truth else dataset_dir / "sample_claims.csv"
    if not gt_path.exists():
        print(f"[ERROR] Ground truth not found: {gt_path}")
        sys.exit(1)

    gt = load_csv_as_dicts(gt_path)

    # ── Single prediction mode ──────────────────────────────────────────────
    if args.predictions:
        pred_path = Path(args.predictions)
        if not pred_path.exists():
            print(f"[ERROR] Predictions file not found: {pred_path}")
            sys.exit(1)
        preds = load_csv_as_dicts(pred_path)
        results = evaluate(gt, preds)
        print_single_report(pred_path.name, results)
        return

    # ── Comparison mode ─────────────────────────────────────────────────────
    path_a = Path(args.strategy_a) if args.strategy_a else repo_root / "sample_output.csv"
    path_b = Path(args.strategy_b) if args.strategy_b else repo_root / "sample_output_b.csv"

    has_a = path_a.exists()
    has_b = path_b.exists()

    if not has_a and not has_b:
        print("[ERROR] No prediction files found.")
        print("Generate them first:")
        print("  python main.py --sample              # Strategy A")
        print("  python main.py --sample --strategy b # Strategy B")
        sys.exit(1)

    if has_a:
        print_single_report("Strategy A (Claude)", evaluate(gt, load_csv_as_dicts(path_a)))
    else:
        print("[SKIP] Strategy A predictions not found — run: python main.py --sample")

    if has_b:
        print_single_report("Strategy B (Gemini+DeepSeek)", evaluate(gt, load_csv_as_dicts(path_b)))
    else:
        print("[SKIP] Strategy B predictions not found — run: python main.py --sample --strategy b")

    if has_a and has_b:
        results_a = evaluate(gt, load_csv_as_dicts(path_a))
        results_b = evaluate(gt, load_csv_as_dicts(path_b))
        winner = print_comparison_report(results_a, results_b)
        print(f"\nUse strategy '{winner.lower()}' for your final output.csv.")


if __name__ == "__main__":
    main()
