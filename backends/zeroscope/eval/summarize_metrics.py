"""Summarize ViCLIP and Action Binding of ZeroScope inference outputs."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path


ACTION_BINDING_MIN_SCORE = 1.0
ACTION_BINDING_MAX_SCORE = 4.0
VICLIP_METRIC = "viclip_text_alignment"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "inference_dirs",
        nargs="+",
        type=Path,
        help="Inference output directories containing inference_metrics.csv.",
    )
    return parser.parse_args()


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8") as csvfile:
        return list(csv.DictReader(csvfile))


def summarize_values(metric: str, values: list[float]) -> dict[str, str | int | float]:
    """Mean and sample standard deviation (ddof=1), as for the CogVideoX summaries."""
    mean = sum(values) / len(values)
    variance = (
        sum((value - mean) ** 2 for value in values) / (len(values) - 1)
        if len(values) > 1
        else 0.0
    )
    return {"metric": metric, "count": len(values), "mean": mean, "std": variance**0.5}


def normalize_action_binding_score(score: float) -> float:
    """Map a T2V-CompBench Action Binding score from 1-4 to 0-1, as in the paper."""
    normalized = (score - ACTION_BINDING_MIN_SCORE) / (
        ACTION_BINDING_MAX_SCORE - ACTION_BINDING_MIN_SCORE
    )
    return max(0.0, min(1.0, normalized))


def viclip_scores(inference_dir: Path) -> list[float]:
    metrics_path = inference_dir / "inference_metrics.csv"
    if not metrics_path.exists():
        print(f"[WARN] Missing {metrics_path}")
        return []
    return [float(row[VICLIP_METRIC]) for row in read_csv(metrics_path) if row.get(VICLIP_METRIC)]


def action_binding_scores(inference_dir: Path) -> list[float]:
    action_root = inference_dir / "t2v_compbench" / "action_binding"
    scores = []
    for path in sorted(action_root.glob("**/*_action_binding_score.csv")):
        for row in read_csv(path):
            if row.get("name", "").startswith("score:"):
                continue  # overall score that T2V-CompBench appends as the last row
            if row.get("Score"):
                scores.append(normalize_action_binding_score(float(row["Score"])))
    if not scores:
        print(f"[WARN] No action-binding scores under {action_root}")
    return scores


def summarize(inference_dir: Path) -> list[dict[str, str | int | float]]:
    """Write metrics_summary.csv in inference_dir and return its rows."""
    scores = {
        "action_binding": action_binding_scores(inference_dir),
        VICLIP_METRIC: viclip_scores(inference_dir),
    }
    rows = [summarize_values(metric, values) for metric, values in scores.items() if values]
    with (inference_dir / "metrics_summary.csv").open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["metric", "count", "mean", "std"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main() -> None:
    for inference_dir in parse_args().inference_dirs:
        print(inference_dir)
        for row in summarize(inference_dir):
            print(f"  {row['metric']}: {row['mean']:.3f} ± {row['std']:.3f} (n={row['count']})")


if __name__ == "__main__":
    main()
