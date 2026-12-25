from __future__ import annotations

import argparse
import configparser
import copy
import csv
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    args = parse_args()
    config_path = resolve_repo_path(args.config)
    raw_config = load_config(config_path)
    config, runtime_config_path = prepare_run_config(
        raw_config,
        config_path,
        run_group=args.run_group,
        run_id=args.run_id,
        checkpoint_folder=args.checkpoint_folder,
    )
    comet_experiment = init_comet_experiment(config, runtime_config_path, disabled=args.disable_comet or args.dry_run)

    if not args.skip_generate:
        run_generation(
            runtime_config_path,
            config,
            dry_run=args.dry_run,
            comet_experiment=comet_experiment,
        )
        if args.dry_run and not args.skip_eval:
            print("dry-run generation does not create metadata; skip eval dry-run or pass --skip-generate.")
            return

    if args.skip_eval:
        return

    records = load_inference_records(config)
    records_path = write_eval_records(config, records, dry_run=args.dry_run)
    prompt_file = write_action_binding_prompt_file(config, records, dry_run=args.dry_run)

    evaluation = config.get("evaluation") or {}
    t2v_config = evaluation.get("t2v_compbench_action_binding") or {}
    if is_enabled(t2v_config) and not args.skip_t2v:
        t2v_video_dir = prepare_t2v_video_dir(config, records, dry_run=args.dry_run)
        run_t2v_action_binding(config, t2v_config, prompt_file, t2v_video_dir, dry_run=args.dry_run)

    viclip_config = evaluation.get("viclip_text_alignment") or {}
    if is_enabled(viclip_config) and not args.skip_viclip:
        run_viclip_text_alignment(viclip_config, records_path, dry_run=args.dry_run)

    v2vbench_config = evaluation.get("v2vbench") or {}
    if is_enabled(v2vbench_config) and not args.skip_v2vbench:
        run_v2vbench_summary(v2vbench_config, records_path, dry_run=args.dry_run)

    if comet_experiment is not None and not args.dry_run:
        log_evaluation_to_comet(comet_experiment, config, records_path)
        comet_experiment.end()


def prepare_run_config(
    config: dict[str, Any],
    config_path: Path,
    *,
    run_group: str | None,
    run_id: str | None,
    checkpoint_folder: str | None = None,
) -> tuple[dict[str, Any], Path]:
    resolved = copy.deepcopy(config)
    if checkpoint_folder is not None:
        resolved["checkpoint_folder"] = checkpoint_folder
    run_config = resolved.setdefault("run", {})
    if not isinstance(run_config, dict):
        raise ValueError("run section must be a mapping")

    timestamp_format = str(run_config.get("timestamp_format") or "%Y%m%d_%H%M%S")
    timestamp = datetime.now().strftime(timestamp_format)
    group = str(run_group or run_config.get("group") or "default")
    name = run_id or run_config.get("name")
    resolved_run_id = str(name or timestamp)

    run_config["group"] = group
    run_config["timestamp"] = timestamp
    run_config["id"] = resolved_run_id

    context = {
        "run_group": safe_path_part(group),
        "run_id": safe_path_part(resolved_run_id),
        "timestamp": safe_path_part(timestamp),
        "checkpoint_step": str((resolved.get("comet") or {}).get("step") or ""),
    }
    # Training output folder; lora_paths can refer to it as {checkpoint_folder}.
    if resolved.get("checkpoint_folder") is not None:
        context["checkpoint_folder"] = str(resolved["checkpoint_folder"]).rstrip("/")

    if resolved.get("output_dir") is None:
        resolved["output_dir"] = "outputs/inference/e6/{run_group}/{run_id}"
    resolved["output_dir"] = render_template(str(resolved["output_dir"]), context)
    context["output_dir"] = resolved["output_dir"]

    resolved = render_templates(resolved, context)
    if "{checkpoint_folder}" in yaml.safe_dump(resolved):
        raise ValueError("Set checkpoint_folder in the config or pass --checkpoint-folder")
    output_dir = resolve_repo_path(resolved["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    runtime_config_path = output_dir / "infer_eval_resolved.yaml"
    runtime_config_path.write_text(yaml.safe_dump(resolved, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return resolved, runtime_config_path


def render_templates(value: Any, context: dict[str, str]) -> Any:
    if isinstance(value, dict):
        return {key: render_templates(item, context) for key, item in value.items()}
    if isinstance(value, list):
        return [render_templates(item, context) for item in value]
    if isinstance(value, str):
        return render_template(value, context)
    return value


def render_template(value: str, context: dict[str, str]) -> str:
    return value.format_map(DefaultFormatMap(context))


class DefaultFormatMap(dict):
    def __missing__(self, key: str) -> str:
        return "{" + key + "}"


def safe_path_part(value: str) -> str:
    normalized = str(value).strip().replace(" ", "_")
    normalized = re.sub(r"[^A-Za-z0-9_.+-]+", "_", normalized)
    return normalized.strip("_") or "run"


def init_comet_experiment(
    config: dict[str, Any],
    config_path: Path,
    *,
    disabled: bool,
):
    comet_config = config.get("comet") or {}
    if disabled or not is_enabled(comet_config):
        return None
    try:
        from comet_ml import ExistingExperiment, Experiment
    except ImportError as exc:
        raise ImportError("comet.enabled=true requires comet_ml. Install comet_ml first.") from exc

    repo_comet_config = read_repo_comet_config()
    experiment_key = comet_config.get("experiment_key") or os.environ.get("COMET_EXPERIMENT_KEY")
    from zsac_common.logging import initialize_experiment

    connection = {"project_name": repo_comet_config.get("project_name"), "workspace": repo_comet_config.get("workspace")}
    if experiment_key:
        connection["previous_experiment"] = str(experiment_key)
        factory = ExistingExperiment
        name_factory = None
    else:
        factory = Experiment
        name_factory = lambda: str(comet_config.get("name") or datetime.now().strftime("infer_eval_%Y-%m-%d_%H:%M:%S"))
    experiment = initialize_experiment(
        factory, connection, name_factory=name_factory,
        tags=[str(tag) for tag in comet_config.get("tags") or []],
        parameters_factory=lambda: flatten_for_comet(config, prefix="infer_eval_config"),
    )
    experiment.log_other("infer_eval_config_path", str(config_path))
    return experiment


def read_repo_comet_config() -> dict[str, str]:
    from zsac_common.logging import read_connection_config

    return read_connection_config(REPO_ROOT / ".comet.config")


def log_evaluation_to_comet(experiment, config: dict[str, Any], records_path: Path) -> None:
    evaluation = config.get("evaluation") or {}
    step = int((config.get("comet") or {}).get("step") or 0)
    experiment.log_metric("inference/video_count", len(load_json_records(records_path)), step=step)

    t2v_config = evaluation.get("t2v_compbench_action_binding") or {}
    if is_enabled(t2v_config):
        from zsac_common.metrics import normalize_action_binding_score

        # Comet gets the paper's 0-1 scale; the score CSV keeps the raw 1-4 values.
        score = normalize_action_binding_score(read_t2v_action_binding_score(
            resolve_repo_path(t2v_config.get("output_path", "outputs/inference/t2v_compbench/action_binding"))
            / f"{t2v_config.get('model_name', 'cogvideox_inference')}_action_binding_score.csv"
        ))
        if score is not None:
            experiment.log_metric("inference/t2v_compbench_action_binding", score, step=step)
            experiment.log_metric("inference/action-bind", score, step=step)
            experiment.log_metric("inference/t2v_compbench_action_binding_status", 1.0, step=step)
        else:
            experiment.log_metric("inference/t2v_compbench_action_binding_status", 0.0, step=step)

    viclip_config = evaluation.get("viclip_text_alignment") or {}
    if is_enabled(viclip_config):
        score = read_metric_column_mean(
            resolve_repo_path(viclip_config.get("output_path", "outputs/inference/viclip/text_alignment"))
            / f"{viclip_config.get('model_name', 'cogvideox_inference')}_viclip_text_alignment_score.csv",
            "viclip_text_alignment",
        )
        if score is not None:
            experiment.log_metric("inference/viclip_text_alignment", score, step=step)
            experiment.log_metric("inference/viclip", score, step=step)
            experiment.log_metric("inference/viclip_text_alignment_status", 1.0, step=step)
        else:
            experiment.log_metric("inference/viclip_text_alignment_status", 0.0, step=step)

    v2vbench_config = evaluation.get("v2vbench") or {}
    if is_enabled(v2vbench_config):
        summary_path = (
            resolve_repo_path(v2vbench_config.get("output_path", "outputs/inference/v2vbench"))
            / f"{v2vbench_config.get('model_name', 'cogvideox_inference')}_v2vbench_summary.csv"
        )
        for row in read_v2vbench_summary(summary_path):
            metric = row["metric"]
            experiment.log_metric(f"inference/v2vbench/{metric}_mean", row["mean"], step=step)
            experiment.log_metric(f"inference/v2vbench/{metric}_std", row["std"], step=step)
            experiment.log_metric(f"inference/v2vbench/{metric}_count", row["count"], step=step)
            experiment.log_metric(f"inference/{metric}", row["mean"], step=step)
        if summary_path.exists():
            experiment.log_asset(str(summary_path))

    experiment.flush()


def read_t2v_action_binding_score(csv_path: Path) -> float | None:
    return read_metric_column_mean(csv_path, "Score")


def read_metric_column_mean(csv_path: Path, column: str) -> float | None:
    if not csv_path.exists():
        return None
    values = []
    with csv_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None or column not in reader.fieldnames:
            return None
        for row in reader:
            value = row.get(column)
            if value in (None, ""):
                continue
            try:
                values.append(float(value))
            except ValueError:
                continue
    return sum(values) / len(values) if values else None


def read_v2vbench_summary(summary_path: Path) -> list[dict[str, float | str]]:
    if not summary_path.exists():
        return []
    rows = []
    with summary_path.open(newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        for row in reader:
            try:
                rows.append(
                    {
                        "metric": str(row["metric"]),
                        "count": float(row["count"]),
                        "mean": float(row["mean"]),
                        "std": float(row["std"]),
                    }
                )
            except (KeyError, TypeError, ValueError):
                continue
    return rows


def load_json_records(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = data.get("records") or data.get("data") or []
    return data if isinstance(data, list) else []


def flatten_for_comet(data: Any, prefix: str = "") -> dict[str, Any]:
    flattened = {}
    if isinstance(data, dict):
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            flattened.update(flatten_for_comet(value, name))
    elif isinstance(data, (list, tuple)):
        for index, value in enumerate(data):
            flattened.update(flatten_for_comet(value, f"{prefix}.{index}"))
    elif isinstance(data, (str, int, float, bool)) or data is None:
        flattened[prefix] = data
    else:
        flattened[prefix] = str(data)
    return flattened


def run_generation(
    config_path: Path,
    config: dict[str, Any],
    *,
    dry_run: bool,
    comet_experiment=None,
) -> None:
    generation_config = config.get("generation") or {}
    script = generation_config.get("script", "inference/cli_t2v_motion_lora.py")
    python = generation_config.get("python")
    command = [
        str(resolve_repo_path(python)) if python else sys.executable,
        str(resolve_repo_path(script)),
        "--manifest",
        str(config_path),
    ]
    env = os.environ.copy()
    if comet_experiment is not None:
        env["COMET_EXPERIMENT_KEY"] = str(comet_experiment.get_key())
    cuda_visible_devices = (config.get("runtime") or {}).get("cuda_visible_devices")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    run_command(command, env=env, dry_run=dry_run)


def load_inference_records(config: dict[str, Any]) -> list[dict[str, Any]]:
    metadata_path = resolve_repo_path(config.get("metadata_path"))
    if not metadata_path.is_file():
        raise FileNotFoundError(f"Inference metadata not found: {metadata_path}")

    records = []
    with metadata_path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            video_path = item.get("video_path") or item.get("output_path")
            if not video_path:
                raise ValueError(f"Inference record is missing output_path/video_path: {item}")
            resolved_video_path = resolve_repo_path(video_path)
            records.append(
                {
                    "name": safe_name(resolved_video_path.stem),
                    "target_action": item.get("target_action") or "",
                    "prompt": item.get("prompt") or item.get("generation_prompt") or "",
                    "video_path": str(resolved_video_path),
                }
            )
    if not records:
        raise ValueError(f"No inference records found: {metadata_path}")
    return records


def write_eval_records(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> Path:
    evaluation = config.get("evaluation") or {}
    records_path = resolve_repo_path(
        evaluation.get("records_path")
        or Path(config.get("output_dir", "outputs/inference")) / "eval_records.json"
    )
    if dry_run:
        print(f"write {records_path} ({len(records)} records)")
        return records_path
    records_path.parent.mkdir(parents=True, exist_ok=True)
    records_path.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    return records_path


def write_action_binding_prompt_file(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> Path:
    evaluation = config.get("evaluation") or {}
    t2v_config = evaluation.get("t2v_compbench_action_binding") or {}
    prompt_file = resolve_repo_path(
        t2v_config.get("read_prompt_file")
        or Path(config.get("output_dir", "outputs/inference")) / "action_binding_test.json"
    )
    metadata = []
    for record in records:
        action_text = normalize_action_text(record.get("target_action") or record["name"])
        metadata.append(
            {
                "name": record["name"],
                "prompt": record["prompt"],
                "phrase_0": ["a person?", f"a person performs {action_text}?"],
            }
        )
    if dry_run:
        print(f"write {prompt_file} ({len(metadata)} prompts)")
        return prompt_file
    prompt_file.parent.mkdir(parents=True, exist_ok=True)
    prompt_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    return prompt_file


def prepare_t2v_video_dir(
    config: dict[str, Any],
    records: list[dict[str, Any]],
    *,
    dry_run: bool,
) -> Path:
    video_dir = resolve_repo_path(config.get("output_dir")) / "t2v_compbench" / "videos"
    if dry_run:
        print(f"prepare {video_dir} ({len(records)} videos)")
        return video_dir
    video_dir.mkdir(parents=True, exist_ok=True)
    for record in records:
        video_path = resolve_repo_path(record["video_path"])
        link_path = video_dir / video_path.name
        if link_path.exists() or link_path.is_symlink():
            link_path.unlink()
        try:
            link_path.symlink_to(video_path)
        except OSError:
            import shutil

            shutil.copy2(video_path, link_path)
    return video_dir


def run_t2v_action_binding(
    config: dict[str, Any],
    t2v_config: dict[str, Any],
    prompt_file: Path,
    video_dir: Path,
    *,
    dry_run: bool,
) -> None:
    command = [
        str(resolve_repo_path(t2v_config.get("t2v_python", ".venv_t2vcompbench/bin/python"))),
        str(REPO_ROOT / "eval" / "t2v_compbench_action_binding.py"),
        "--video-path",
        str(video_dir),
        "--output-path",
        str(resolve_repo_path(t2v_config.get("output_path", "outputs/inference/t2v_compbench/action_binding"))),
        "--read-prompt-file",
        str(prompt_file),
        "--model-name",
        str(t2v_config.get("model_name", "cogvideox_inference")),
        "--model-path",
        str(t2v_config.get("model_path", "liuhaotian/llava-v1.5-13b")),
        "--temperature",
        str(t2v_config.get("temperature", 0.1)),
        "--seed",
        str(t2v_config.get("seed", 0)),
    ]
    if t2v_config.get("output_grid_path") is not None:
        command.extend(["--output-grid-path", str(resolve_repo_path(t2v_config["output_grid_path"]))])
    if t2v_config.get("model_base") is not None:
        command.extend(["--model-base", str(t2v_config["model_base"])])

    env = os.environ.copy()
    if t2v_config.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(t2v_config["cuda_visible_devices"])
    run_command(command, env=env, dry_run=dry_run)


def run_viclip_text_alignment(
    viclip_config: dict[str, Any],
    records_path: Path,
    *,
    dry_run: bool,
) -> None:
    command = [
        str(resolve_repo_path(viclip_config.get("python", ".venv/bin/python"))),
        str(REPO_ROOT / "eval" / "viclip_text_alignment.py"),
        "--records-file",
        str(records_path),
        "--output-path",
        str(resolve_repo_path(viclip_config.get("output_path", "outputs/inference/viclip/text_alignment"))),
        "--model-name",
        str(viclip_config.get("model_name", "cogvideox_inference")),
        "--awesome-v2v-root",
        str(resolve_repo_path(viclip_config.get("awesome_v2v_root", "awesome-diffusion-v2v"))),
        "--stride",
        str(viclip_config.get("stride", 3)),
        "--num-frames",
        str(viclip_config.get("num_frames", 8)),
    ]
    if viclip_config.get("device") is not None:
        command.extend(["--device", str(viclip_config["device"])])

    env = os.environ.copy()
    if viclip_config.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(viclip_config["cuda_visible_devices"])
    run_command(command, env=env, dry_run=dry_run)


def run_v2vbench_summary(
    v2vbench_config: dict[str, Any],
    records_path: Path,
    *,
    dry_run: bool,
) -> None:
    command = [
        str(resolve_repo_path(v2vbench_config.get("python", ".venv/bin/python"))),
        str(REPO_ROOT / "eval" / "v2vbench_summary.py"),
        "--records-file",
        str(records_path),
        "--output-path",
        str(resolve_repo_path(v2vbench_config.get("output_path", "outputs/inference/v2vbench"))),
        "--model-name",
        str(v2vbench_config.get("model_name", "cogvideox_inference")),
        "--awesome-v2v-root",
        str(resolve_repo_path(v2vbench_config.get("awesome_v2v_root", "awesome-diffusion-v2v"))),
    ]
    metrics = v2vbench_config.get("metrics") or []
    if metrics:
        command.append("--metrics")
        command.extend(str(metric) for metric in metrics)

    env = os.environ.copy()
    if v2vbench_config.get("cuda_visible_devices") is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(v2vbench_config["cuda_visible_devices"])
    run_command(command, env=env, dry_run=dry_run)


def run_command(command: list[str], *, env: dict[str, str], dry_run: bool) -> None:
    rendered = " ".join(shlex.quote(part) for part in command)
    if env.get("CUDA_VISIBLE_DEVICES") is not None:
        rendered = f"CUDA_VISIBLE_DEVICES={shlex.quote(env['CUDA_VISIBLE_DEVICES'])} {rendered}"
    if dry_run:
        print(rendered)
        return
    subprocess.run(command, cwd=REPO_ROOT, env=env, check=True)


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError("inference/evaluation config must be a mapping")
    return data


def resolve_repo_path(value: Any) -> Path:
    if value is None:
        raise ValueError("path value must not be null")
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).absolute()


def is_enabled(config: dict[str, Any]) -> bool:
    return bool(config.get("enabled", False))


def safe_name(value: Any) -> str:
    name = str(value).strip().lower().replace("_", " ")
    name = re.sub(r"\s+", "_", name)
    name = re.sub(r"[^a-z0-9_+-]+", "", name)
    return name or "generated"


def normalize_action_text(value: Any) -> str:
    return " ".join(str(value).strip().lower().replace("_", " ").split())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run CogVideoX inference and evaluation from YAML.")
    parser.add_argument("config", type=Path)
    parser.add_argument("--skip-generate", action="store_true")
    parser.add_argument("--skip-eval", action="store_true")
    parser.add_argument("--skip-t2v", action="store_true")
    parser.add_argument("--skip-viclip", action="store_true")
    parser.add_argument("--skip-v2vbench", action="store_true")
    parser.add_argument("--run-group", default=None, help="Override run.group in the config.")
    parser.add_argument("--run-id", default=None, help="Override run.name/run.id in the config.")
    parser.add_argument(
        "--checkpoint-folder",
        default=None,
        help="Training output folder whose motion LoRAs are used (overrides checkpoint_folder).",
    )
    parser.add_argument("--disable-comet", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    main()
