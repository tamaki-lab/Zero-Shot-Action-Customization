from __future__ import annotations

import argparse
import csv
import gc
import importlib
import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

import torch
import yaml
from tqdm.auto import tqdm


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AWESOME_V2V_ROOT = REPO_ROOT / "awesome-diffusion-v2v"
DEFAULT_METRICS = [
    "aesthetic_score",
    "clip_consistency",
    "dino_consistency",
    "clip_text_alignment",
    "pick_score",
    "viclip_text_alignment",
]


def main() -> None:
    args = parse_args()
    records = load_records(args.records_file)
    if not records:
        raise ValueError(f"No records found: {args.records_file}")

    awesome_root = resolve_repo_path(args.awesome_v2v_root)
    if str(awesome_root) not in sys.path:
        sys.path.insert(0, str(awesome_root))

    args.output_path.mkdir(parents=True, exist_ok=True)
    batch_video_dir = args.output_path / "videos"
    index_file = args.output_path / "index.yaml"
    prepare_v2vbench_batch(records, batch_video_dir, index_file)

    metrics = args.metrics or DEFAULT_METRICS
    results = evaluate_v2vbench_metrics(metrics, batch_video_dir, index_file)
    raw_rows = flatten_results(results)
    raw_csv_path = args.output_path / f"{args.model_name}_v2vbench_scores.csv"
    summary_csv_path = args.output_path / f"{args.model_name}_v2vbench_summary.csv"
    write_raw_csv(raw_csv_path, raw_rows)
    write_summary_csv(summary_csv_path, raw_rows, metrics)
    print(summary_csv_path)


def evaluate_v2vbench_metrics(
    metrics: list[str],
    batch_video_dir: Path,
    index_file: Path,
) -> dict[str, dict[str, list[Any]]]:
    import v2vbench

    supported_metrics = set(v2vbench.EvaluatorWrapper.all_metrics)
    selected_metrics = [metric for metric in metrics if metric in supported_metrics]
    if not selected_metrics:
        raise ValueError(f"No supported V2VBench metrics selected: {metrics}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results: dict[str, dict[str, list[Any]]] = {}
    for metric in tqdm(selected_metrics):
        module = importlib.import_module(f".{metric}", package="v2vbench")
        evaluator_cls_name = "".join(
            part[:1].upper() + part[1:] for part in metric.split("_")
        )
        evaluator_cls = getattr(module, evaluator_cls_name)
        evaluator = evaluator_cls(
            index_file=index_file,
            edit_video_dir=batch_video_dir,
            reference_video_dir=None,
            edit_prompt=None,
            device=device,
        )
        result = evaluator()
        results[metric] = {
            "video_id": list(result.get("video_id") or []),
            "edit_id": list(result.get("edit_id") or []),
            "score": list(result.get("score") or []),
        }
        release_evaluator(evaluator, device)
    return results


def release_evaluator(evaluator: Any, device: torch.device) -> None:
    for attr_name in ["model", "tokenizer", "preprocessor", "processor", "padder"]:
        if hasattr(evaluator, attr_name):
            attr = getattr(evaluator, attr_name)
            if hasattr(attr, "to"):
                try:
                    attr.to("cpu")
                except Exception:
                    pass
    del evaluator
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def prepare_v2vbench_batch(
    records: list[dict[str, Any]],
    batch_video_dir: Path,
    index_file: Path,
) -> None:
    batch_video_dir.mkdir(parents=True, exist_ok=True)
    data = []
    for index, record in enumerate(records):
        video_path = resolve_repo_path(record["video_path"])
        if not video_path.is_file():
            raise FileNotFoundError(f"Video not found: {video_path}")

        video_id = unique_video_id(record, index)
        sample_dir = batch_video_dir / video_id
        sample_dir.mkdir(parents=True, exist_ok=True)
        link_path = sample_dir / "0.mp4"
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        try:
            link_path.symlink_to(video_path)
        except OSError:
            shutil.copy2(video_path, link_path)

        data.append(
            {
                "video_id": video_id,
                "edit": [
                    {
                        "prompt": str(
                            record.get("prompt") or record.get("generation_prompt") or ""
                        ).strip()
                    }
                ],
            }
        )
    index_file.write_text(yaml.safe_dump({"data": data}, sort_keys=False), encoding="utf-8")


def flatten_results(results: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for metric, result in results.items():
        video_ids = result.get("video_id") or []
        edit_ids = result.get("edit_id") or []
        scores = result.get("score") or []
        for video_id, edit_id, score in zip(video_ids, edit_ids, scores):
            rows.append(
                {
                    "metric": metric,
                    "video_id": video_id,
                    "edit_id": edit_id,
                    "score": float(score),
                }
            )
    return rows


def write_raw_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["metric", "video_id", "edit_id", "score"])
        writer.writeheader()
        writer.writerows(rows)


def write_summary_csv(path: Path, rows: list[dict[str, Any]], metrics: list[str]) -> None:
    by_metric = {metric: [] for metric in metrics}
    for row in rows:
        by_metric.setdefault(str(row["metric"]), []).append(float(row["score"]))

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["metric", "count", "mean", "std"])
        for metric in metrics:
            values = by_metric.get(metric, [])
            if not values:
                writer.writerow([metric, 0, "", ""])
                continue
            mean = sum(values) / len(values)
            if len(values) > 1:
                variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
            else:
                variance = 0.0
            writer.writerow([metric, len(values), mean, variance**0.5])


def load_records(records_file: Path) -> list[dict[str, Any]]:
    with records_file.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = data.get("records") or data.get("data")
    if not isinstance(data, list):
        raise ValueError("records file must contain a list or a mapping with records/data")
    return [record for record in data if isinstance(record, dict) and record.get("video_path")]


def unique_video_id(record: dict[str, Any], index: int) -> str:
    video_stem = Path(str(record["video_path"])).stem
    name = str(record.get("name") or video_stem).strip()
    safe = "".join(char if char.isalnum() or char in "-_" else "_" for char in name)
    return f"{index:04d}_{safe or video_stem}"


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated videos with V2VBench metrics.")
    parser.add_argument("--records-file", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--model-name", default="cogvideox_inference")
    parser.add_argument("--awesome-v2v-root", type=Path, default=DEFAULT_AWESOME_V2V_ROOT)
    parser.add_argument("--metrics", nargs="+", default=None)
    return parser.parse_args()


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
