from __future__ import annotations

import argparse
import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
ACTION_BINDING_MIN_SCORE = 1.0
ACTION_BINDING_MAX_SCORE = 4.0


@dataclass(frozen=True)
class RunSpec:
    motion_type: str
    method: str
    run_dir: Path


@dataclass(frozen=True)
class Summary:
    count: int
    mean: float | None
    std: float | None


def main() -> None:
    args = parse_args()
    rows = [summarize_run(parse_run(value)) for value in args.run]
    markdown = render_markdown(rows)

    output_path = resolve_repo_path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(markdown + "\n", encoding="utf-8")

    if args.print:
        print(markdown)
    else:
        print(output_path)


def parse_run(value: str) -> RunSpec:
    """Parse MOTION_TYPE[:METHOD]=RUN_DIR, e.g. basic=outputs/inference/exp2/basic/<id>."""
    label, separator, run_dir = value.partition("=")
    if not separator or not label or not run_dir:
        raise ValueError(f"--run expects MOTION_TYPE[:METHOD]=RUN_DIR, not {value!r}")
    motion_type, _, method = label.partition(":")
    return RunSpec(motion_type, method or "lora_composition", Path(run_dir))


def summarize_run(spec: RunSpec) -> dict[str, object]:
    run_dir = resolve_repo_path(spec.run_dir)
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory not found: {run_dir}")

    metadata = load_metadata(run_dir / "metadata.jsonl")
    video_stems = {
        Path(str(record.get("video_path") or record.get("output_path"))).stem
        for record in metadata
    }
    viclip = summarize_viclip(run_dir, video_stems)
    action_binding = summarize_action_binding(run_dir, video_stems)

    return {
        "motion_type": spec.motion_type,
        "method": spec.method,
        "run_dir": run_dir,
        "video_count": len(metadata),
        "viclip": viclip,
        "action_binding": action_binding,
    }


def load_metadata(path: Path) -> list[dict[str, object]]:
    if not path.is_file():
        raise FileNotFoundError(f"metadata.jsonl not found: {path}")
    records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def summarize_viclip(run_dir: Path, video_stems: set[str]) -> Summary:
    # The paper configs run the standalone ViCLIP evaluator, which writes one row per video.
    viclip_path = find_one(run_dir / "viclip" / "text_alignment", "*_viclip_text_alignment_score.csv")
    if viclip_path:
        with viclip_path.open(newline="", encoding="utf-8") as file:
            rows = list(csv.DictReader(file))
        return summarize_values([
            float(row["viclip_text_alignment"])
            for row in rows
            if not video_stems or row.get("name") in video_stems
        ])

    scores_path = find_one(run_dir / "v2vbench", "*_v2vbench_scores.csv")
    if not scores_path:
        summary_path = find_one(run_dir / "v2vbench", "*_v2vbench_summary.csv")
        return read_summary_metric(summary_path, "viclip_text_alignment")

    values = []
    with scores_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row.get("metric") != "viclip_text_alignment":
                continue
            video_id = str(row.get("video_id") or "")
            video_stem = video_id.split("_", 1)[1] if "_" in video_id else video_id
            if video_stems and video_stem not in video_stems:
                continue
            values.append(float(row["score"]))
    return summarize_values(values)


def summarize_action_binding(run_dir: Path, video_stems: set[str]) -> Summary:
    score_path = find_one(run_dir / "t2v_compbench" / "action_binding", "*_action_binding_score.csv")
    if not score_path:
        return Summary(count=0, mean=None, std=None)

    # The score CSV names grid images 0001.png, 0002.png, ... in grid order,
    # which is not the generation order. Match rows to videos through the
    # video_mapping.json written with the grids.
    grid_to_video = load_video_mapping(run_dir, score_path)
    values = []
    with score_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if str(row.get("name") or "").startswith("score:"):
                continue  # overall score that T2V-CompBench appends as the last row
            video_stem = grid_to_video.get(str(row.get("name") or ""))
            if video_stem not in video_stems:
                raise ValueError(
                    f"Action-binding row {row.get('name')!r} in {score_path} maps to "
                    f"{video_stem!r}, which is not in metadata.jsonl"
                )
            score = row.get("Score")
            if score not in (None, ""):
                try:
                    values.append(normalize_action_binding_score(float(score)))
                except ValueError:
                    continue
    return summarize_values(values)


def load_video_mapping(run_dir: Path, score_path: Path) -> dict[str, str]:
    model_name = score_path.stem.removesuffix("_action_binding_score")
    matches = sorted(
        path
        for path in (run_dir / "t2v_compbench").glob("**/video_mapping.json")
        if path.parent.name == model_name
    )
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one video_mapping.json for {score_path} in a folder named "
            f"{model_name}, found {len(matches)}"
        )
    with matches[0].open(encoding="utf-8") as file:
        return {item["index"]: item["original_name"] for item in json.load(file)}


def read_summary_metric(path: Path | None, metric: str) -> Summary:
    if not path:
        return Summary(count=0, mean=None, std=None)
    with path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row.get("metric") == metric:
                return Summary(
                    count=int(float(row["count"])),
                    mean=float(row["mean"]),
                    std=float(row["std"]),
                )
    return Summary(count=0, mean=None, std=None)


def summarize_values(values: list[float]) -> Summary:
    if not values:
        return Summary(count=0, mean=None, std=None)
    mean = sum(values) / len(values)
    if len(values) > 1:
        variance = sum((value - mean) ** 2 for value in values) / (len(values) - 1)
    else:
        variance = 0.0
    return Summary(count=len(values), mean=mean, std=math.sqrt(variance))


def normalize_action_binding_score(score: float) -> float:
    normalized = (score - ACTION_BINDING_MIN_SCORE) / (
        ACTION_BINDING_MAX_SCORE - ACTION_BINDING_MIN_SCORE
    )
    return max(0.0, min(1.0, normalized))


def find_one(directory: Path, pattern: str) -> Path | None:
    if not directory.is_dir():
        return None
    matches = sorted(directory.glob(pattern))
    return matches[0] if matches else None


def render_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "# CogVideoX results",
        "",
        "| Motion type | Method | Videos | ViCLIP score | Action binding (0-1) | Run dir |",
        "|---|---|---:|---:|---:|---|",
    ]
    for row in rows:
        viclip = row["viclip"]
        action_binding = row["action_binding"]
        assert isinstance(viclip, Summary)
        assert isinstance(action_binding, Summary)
        lines.append(
            "| {motion_type} | {method} | {video_count} | "
            "{viclip} | {action_binding} | `{run_dir}` |".format(
                motion_type=row["motion_type"],
                method=row["method"],
                video_count=row["video_count"],
                viclip=format_summary(viclip),
                action_binding=format_summary(action_binding),
                run_dir=row["run_dir"],
            )
        )
    return "\n".join(lines)


def format_summary(summary: Summary) -> str:
    if summary.mean is None or summary.std is None:
        return "N/A"
    return f"{summary.mean:.4f} ± {summary.std:.4f} (n={summary.count})"


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Summarize CogVideoX results as Markdown."
    )
    parser.add_argument(
        "--run",
        action="append",
        required=True,
        metavar="MOTION_TYPE[:METHOD]=RUN_DIR",
        help="Generation output folder to summarize, e.g. basic=outputs/inference/exp2/basic/<id> "
        "or basic:baseline=<dir>. Repeat for each run.",
    )
    parser.add_argument(
        "--output",
        default="outputs/analysis/cogvideox_summary.md",
        help="Markdown output path.",
    )
    parser.add_argument(
        "--print",
        action="store_true",
        help="Print the Markdown table instead of only printing the output path.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    main()
