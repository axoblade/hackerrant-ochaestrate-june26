"""
main.py — Unified pipeline entry point.

Full run (default):
  1. Liveness-check all API keys.
  2. Load shared data.
  3. Run Strategy A (Claude) on claims.csv          → output_a.csv
     Run Strategy B (Claude+Gemini+DeepSeek)        → output_b.csv
  4. Per-claim arbitration: agree → use A; disagree → DeepSeek → output.csv

Sample / eval run (--sample):
  1. Liveness-check all API keys.
  2. Load shared data.
  3. Run Strategy A on sample_claims.csv            → sample_output_a.csv
     Run Strategy B on sample_claims.csv            → sample_output_b.csv
  4. Accuracy judge vs ground truth → sample_output.csv (winner's predictions)

Usage:
    python main.py                    # full run on claims.csv
    python main.py --sample           # eval run on sample_claims.csv
    python main.py --batch            # full run using Anthropic Batch API for Strategy A
    python main.py --output out.csv   # custom path for final output
    python main.py --skip-liveness    # skip API key liveness checks
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

try:
    from dotenv import load_dotenv
    load_dotenv(dotenv_path=Path(__file__).parent.parent / ".env")
    load_dotenv(dotenv_path=Path(__file__).parent / ".env")
except ImportError:
    pass

from utils import load_csv_as_dicts, load_user_history, load_evidence_requirements, write_output_csv
from liveness import run_liveness_checks, strategy_a_ready, strategy_b_ready


# ---------------------------------------------------------------------------
# Argument parsing
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Multi-Modal Damage Claim Verifier",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--sample", action="store_true",
        help="Eval mode: run both strategies on sample_claims.csv and compare against ground truth.",
    )
    parser.add_argument(
        "--output", default=None,
        help="Custom path for the final output CSV (full run only). Default: output.csv.",
    )
    parser.add_argument(
        "--skip-liveness", action="store_true",
        help="Skip API key liveness checks.",
    )
    parser.add_argument(
        "--batch", action="store_true",
        help="Use Anthropic Batch API for Strategy A (full run only). 50%% cost reduction.",
    )
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _header(text: str) -> None:
    bar = "=" * 62
    print(f"\n{bar}")
    print(f"  {text}")
    print(bar)


def _section(text: str) -> None:
    print(f"\n── {text}")


def _run_strategy(
    strategy_name: str,
    claims: list[dict],
    user_history: dict,
    requirements: list[dict],
    dataset_dir: Path,
    output_path: Path,
    use_batch: bool = False,
) -> list[dict]:
    """Run one strategy on the given claims, write results to output_path, return results."""
    if strategy_name == "a" and use_batch:
        from pipeline import run_pipeline_batch
        print("  [Batch API — 50% cost reduction, polling for completion]")
        results = run_pipeline_batch(claims, user_history, requirements, dataset_dir)
    elif strategy_name == "a":
        from pipeline import run_pipeline
        results = asyncio.run(run_pipeline(claims, user_history, requirements, dataset_dir))
    else:
        from strategy_b import run_pipeline_b
        results = asyncio.run(run_pipeline_b(claims, user_history, requirements, dataset_dir))

    write_output_csv(results, output_path)
    print(f"  → {output_path}")
    return results


def _liveness_check(args: argparse.Namespace) -> tuple[dict, bool, bool]:
    """Run liveness checks and return (liveness_map, can_run_a, can_run_b)."""
    if not args.skip_liveness:
        _section("Phase 1 — API Key Liveness")
        liveness = run_liveness_checks(
            check_anthropic_key=True,
            check_google_key=True,
            check_deepseek_key=True,
        )
    else:
        print("\n[INFO] Liveness checks skipped (--skip-liveness).")
        liveness = {
            "anthropic": (True, "skipped"),
            "google": (True, "skipped"),
            "deepseek": (True, "skipped"),
        }

    can_run_a = strategy_a_ready(liveness)
    can_run_b = strategy_b_ready(liveness)

    if not can_run_a:
        print("\n[ERROR] ANTHROPIC_API_KEY is not live. Cannot continue.")
        print("        Set the key in .env or export ANTHROPIC_API_KEY=...")
        sys.exit(1)

    if not can_run_b:
        print("\n[WARN] One or more Strategy B keys are not live — Strategy B will be skipped.")

    return liveness, can_run_a, can_run_b


def _load_data(dataset_dir: Path) -> tuple[dict, list[dict]]:
    _section("Phase 2 — Loading shared data")
    user_history = load_user_history(dataset_dir / "user_history.csv")
    requirements = load_evidence_requirements(dataset_dir / "evidence_requirements.csv")
    print(f"  User history  : {len(user_history)} users")
    print(f"  Requirements  : {len(requirements)} rules")
    return user_history, requirements


# ---------------------------------------------------------------------------
# Full run — claims.csv with per-claim arbitration
# ---------------------------------------------------------------------------

def run_full(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).parent.parent
    dataset_dir = repo_root / "dataset"
    claims_path = dataset_dir / "claims.csv"
    output_path = Path(args.output) if args.output else repo_root / "output.csv"
    output_a_path = repo_root / "output_a.csv"
    output_b_path = repo_root / "output_b.csv"

    _header("Multi-Modal Evidence Review — Full Run")

    _, can_run_a, can_run_b = _liveness_check(args)
    user_history, requirements = _load_data(dataset_dir)

    if not claims_path.exists():
        print(f"[ERROR] claims.csv not found: {claims_path}")
        sys.exit(1)

    claims = load_csv_as_dicts(claims_path)
    print(f"  Claims        : {len(claims)} rows")

    # ── Phase 3: Run both strategies ─────────────────────────────────────────
    _section(f"Phase 3 — Strategy A (Claude)  [{len(claims)} claims]")
    results_a = _run_strategy(
        "a", claims, user_history, requirements, dataset_dir, output_a_path,
        use_batch=args.batch,
    )

    results_b = None
    if can_run_b:
        _section(f"Phase 3 — Strategy B (Claude + Gemini → DeepSeek)  [{len(claims)} claims]")
        results_b = _run_strategy(
            "b", claims, user_history, requirements, dataset_dir, output_b_path,
        )

    # ── Phase 4: Arbitrate ───────────────────────────────────────────────────
    if results_b is not None:
        _section("Phase 4 — Per-claim arbitration (A vs B → DeepSeek on disputes)")
        from arbitration import arbitrate_results
        final_results = arbitrate_results(results_a, results_b, user_history, requirements)
    else:
        print("\n[INFO] Strategy B unavailable — output.csv = Strategy A results.")
        final_results = results_a

    write_output_csv(final_results, output_path)

    _header("Full run complete")
    print(f"  output.csv   (final, arbitrated) → {output_path}")
    print(f"  output_a.csv (Strategy A ref)    → {output_a_path}")
    if results_b is not None:
        print(f"  output_b.csv (Strategy B ref)    → {output_b_path}")


# ---------------------------------------------------------------------------
# Sample / eval run — sample_claims.csv with accuracy judge
# ---------------------------------------------------------------------------

def run_sample(args: argparse.Namespace) -> None:
    repo_root = Path(__file__).parent.parent
    dataset_dir = repo_root / "dataset"
    sample_path = dataset_dir / "sample_claims.csv"
    sample_a_path = repo_root / "sample_output_a.csv"
    sample_b_path = repo_root / "sample_output_b.csv"
    sample_output_path = repo_root / "sample_output.csv"

    _header("Multi-Modal Evidence Review — Sample Eval")

    _, can_run_a, can_run_b = _liveness_check(args)
    user_history, requirements = _load_data(dataset_dir)

    if not sample_path.exists():
        print(f"[ERROR] sample_claims.csv not found: {sample_path}")
        sys.exit(1)

    sample_claims = load_csv_as_dicts(sample_path)
    print(f"  Sample claims : {len(sample_claims)} rows")

    # ── Phase 3: Run both strategies ─────────────────────────────────────────
    _section(f"Phase 3 — Strategy A (Claude)  [{len(sample_claims)} claims]")
    sample_results_a = _run_strategy(
        "a", sample_claims, user_history, requirements, dataset_dir, sample_a_path,
    )

    sample_results_b = None
    if can_run_b:
        _section(f"Phase 3 — Strategy B (Claude + Gemini → DeepSeek)  [{len(sample_claims)} claims]")
        sample_results_b = _run_strategy(
            "b", sample_claims, user_history, requirements, dataset_dir, sample_b_path,
        )

    # ── Phase 4: Accuracy judge ───────────────────────────────────────────────
    _section("Phase 4 — Accuracy judge vs ground truth")

    sys.path.insert(0, str(Path(__file__).parent / "evaluation"))
    from main import evaluate, print_single_report, print_comparison_report  # type: ignore

    ground_truth = load_csv_as_dicts(sample_path)
    preds_a = load_csv_as_dicts(sample_a_path)
    metrics_a = evaluate(ground_truth, preds_a)
    print_single_report("Strategy A (Claude)", metrics_a)

    if can_run_b and sample_b_path.exists():
        preds_b = load_csv_as_dicts(sample_b_path)
        metrics_b = evaluate(ground_truth, preds_b)
        print_single_report("Strategy B (Claude + Gemini → DeepSeek)", metrics_b)
        winner = print_comparison_report(metrics_a, metrics_b)
    else:
        winner = "A"
        print("\n  Strategy B not available — using Strategy A.")

    print(f"\n  ★ Winner: Strategy {winner}")

    winner_results = sample_results_a if winner == "A" else (sample_results_b or sample_results_a)
    write_output_csv(winner_results, sample_output_path)

    _header("Sample eval complete")
    print(f"  sample_output.csv   (winner: Strategy {winner}) → {sample_output_path}")
    print(f"  sample_output_a.csv (Strategy A ref)            → {sample_a_path}")
    if can_run_b:
        print(f"  sample_output_b.csv (Strategy B ref)            → {sample_b_path}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    if args.sample:
        run_sample(args)
    else:
        run_full(args)


if __name__ == "__main__":
    main()
