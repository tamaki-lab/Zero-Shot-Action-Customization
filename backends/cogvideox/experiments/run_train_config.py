from __future__ import annotations

import argparse
import copy
import os
from pathlib import Path
import shlex
import subprocess
from typing import Any

import yaml


REPO_ROOT = Path(__file__).resolve().parents[1]
FINETUNE_DIR = REPO_ROOT / "finetune"

SECTION_KEYS = {
    "model": ["model_path", "model_name", "model_type", "training_type"],
    "output": ["output_dir", "report_to", "tracker_name", "use_comet", "comet_tags", "comet_log_checkpoints"],
    "data": ["data_root", "caption_column", "video_column", "train_resolution", "image_column"],
    "training": [
        "seed",
        "train_epochs",
        "train_steps",
        "gradient_accumulation_steps",
        "batch_size",
        "learning_rate",
        "optimizer",
        "beta1",
        "beta2",
        "beta3",
        "epsilon",
        "weight_decay",
        "max_grad_norm",
        "lr_scheduler",
        "lr_warmup_steps",
        "lr_num_cycles",
        "lr_power",
        "mixed_precision",
        "gradient_checkpointing",
        "enable_slicing",
        "enable_tiling",
    ],
    "system": ["num_workers", "pin_memory", "nccl_timeout"],
    "lora": ["rank", "lora_alpha", "target_modules"],
    "motion_lora": [
        "motion_lora_manifest",
        "motion_lora_init",
        "target_verb",
        "target_verbs",
        "motion_lora_scale",
        "motion_lora_weight_name",
        "motion_dataset_mode",
        "motion_separate_optimizers",
        "motion_prompt_template",
        "motion_prompt_template_basic",
        "motion_prompt_template_composite",
        "clip_similarity_temperature",
        "clip_top_k",
        "clip_model_name",
        "clip_text_template",
    ],
    "checkpoint": ["checkpointing_steps", "checkpointing_limit", "resume_from_checkpoint"],
    "validation": [
        "do_validation",
        "validation_seed",
        "validation_steps",
        "validation_prompt_items",
        "validation_dir",
        "validation_prompts",
        "validation_images",
        "validation_videos",
        "gen_fps",
        "t2v_compbench_action_binding_enabled",
        "t2v_compbench_python",
        "t2v_compbench_root",
        "t2v_compbench_read_prompt_file",
        "t2v_compbench_cuda_visible_devices",
        "t2v_compbench_model_name",
        "t2v_compbench_model_path",
        "t2v_compbench_temperature",
        "t2v_compbench_seed",
        "viclip_text_alignment_enabled",
        "viclip_python",
        "viclip_root",
        "viclip_cuda_visible_devices",
        "viclip_model_name",
        "viclip_stride",
        "viclip_num_frames",
    ],
}

PATH_KEYS = {
    "output_dir",
    "data_root",
    "motion_lora_manifest",
    "resume_from_checkpoint",
    "validation_prompt_items",
    "validation_dir",
    "validation_prompts",
    "validation_images",
    "validation_videos",
    "t2v_compbench_python",
    "t2v_compbench_root",
    "t2v_compbench_read_prompt_file",
    "viclip_python",
    "viclip_root",
}

ALIASES = {
    "motion_lora": {"manifest": "motion_lora_manifest", "init": "motion_lora_init"},
}


def load_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        data = yaml.safe_load(file) or {}
    if not isinstance(data, dict):
        raise ValueError("training config must be a mapping")
    return data


def resolve_repo_path(value: Any) -> str:
    path = Path(str(value)).expanduser()
    if path.is_absolute():
        return str(path)
    return str((REPO_ROOT / path).absolute())


def normalize_value(key: str, value: Any) -> list[str]:
    if value is None:
        return []
    if key in PATH_KEYS:
        value = resolve_repo_path(value)
    if isinstance(value, bool):
        value = "true" if value else "false"
    if isinstance(value, (list, tuple)):
        normalized: list[str] = []
        for item in value:
            normalized.extend(normalize_value(key, item))
        return normalized
    return [str(value)]


def section_items(section_name: str, section: dict[str, Any]) -> dict[str, Any]:
    aliases = ALIASES.get(section_name, {})
    resolved: dict[str, Any] = {}
    for key, value in section.items():
        resolved[aliases.get(key, key)] = value
    return resolved


def normalize_config(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    normalized = copy.deepcopy(config)
    train_data = normalized.get("train_data") or {}
    if train_data and not isinstance(train_data, dict):
        raise ValueError("train_data section must be a mapping")

    data = normalized.setdefault("data", {})
    motion_lora = normalized.setdefault("motion_lora", {})
    if not isinstance(data, dict) or not isinstance(motion_lora, dict):
        raise ValueError("data and motion_lora sections must be mappings")

    output = normalized.setdefault("output", {})
    if normalized.get("output_dir") is not None:
        output.setdefault("output_dir", normalized["output_dir"])
    if normalized.get("report_to") is not None:
        output.setdefault("report_to", normalized["report_to"])
    for key in ["tracker_name", "use_comet", "comet_tags", "comet_log_checkpoints"]:
        if normalized.get(key) is not None:
            output.setdefault(key, normalized[key])
    output.setdefault("report_to", "tensorboard")
    if train_data.get("data_root") is not None:
        data.setdefault("data_root", train_data["data_root"])
    if train_data.get("path") is not None:
        data.setdefault("data_root", train_data["path"])
    if {"n_sample_frames", "height", "width"}.issubset(train_data):
        data.setdefault(
            "train_resolution",
            f"{train_data['n_sample_frames']}x{train_data['height']}x{train_data['width']}",
        )
    data.setdefault("caption_column", "prompt.txt")
    data.setdefault("video_column", "videos.txt")
    if train_data.get("target_verb") is not None:
        motion_lora.setdefault("target_verbs", as_list(train_data["target_verb"]))
    if train_data.get("target_verbs") is not None:
        motion_lora.setdefault("target_verbs", as_list(train_data["target_verbs"]))

    validation = normalized.setdefault("validation", {})
    if not isinstance(validation, dict):
        raise ValueError("validation section must be a mapping")
    if validation.get("prompt_items") is not None and validation.get("validation_prompt_items") is None:
        prompt_items_path = generated_validation_prompt_items_path(normalized, config_path)
        prompt_items_path.parent.mkdir(parents=True, exist_ok=True)
        with prompt_items_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(validation["prompt_items"], file, sort_keys=False, allow_unicode=True)
        validation["validation_prompt_items"] = str(prompt_items_path)

    should_generate_manifest = (
        motion_lora.get("manifest") is None
        and (
            motion_lora.get("init") == "scratch"
            or motion_lora.get("motion_lora_init") == "scratch"
            or train_data.get("verb_dictionary") is not None
            or motion_lora.get("verb_dictionary") is not None
            or motion_lora.get("motion_names") is not None
        )
    )
    if should_generate_manifest:
        manifest = build_scratch_manifest(normalized, config_path)
        manifest_path = generated_manifest_path(normalized, config_path)
        manifest_path.parent.mkdir(parents=True, exist_ok=True)
        with manifest_path.open("w", encoding="utf-8") as file:
            yaml.safe_dump(manifest, file, sort_keys=False, allow_unicode=True)
        motion_lora["manifest"] = str(manifest_path)
        motion_lora.setdefault("init", "scratch")

    return normalized


def as_list(value: Any) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def generated_manifest_path(config: dict[str, Any], config_path: Path) -> Path:
    experiment_name = str(config.get("experiment_name") or config_path.stem)
    safe_name = "_".join(experiment_name.strip().replace("/", "_").split())
    return REPO_ROOT / "outputs" / "generated_configs" / f"{safe_name}_motion_lora_manifest.yaml"


def generated_validation_prompt_items_path(config: dict[str, Any], config_path: Path) -> Path:
    experiment_name = str(config.get("experiment_name") or config_path.stem)
    safe_name = "_".join(experiment_name.strip().replace("/", "_").split())
    return REPO_ROOT / "outputs" / "generated_configs" / f"{safe_name}_validation_prompt_items.yaml"


def build_scratch_manifest(config: dict[str, Any], config_path: Path) -> dict[str, Any]:
    train_data = config.get("train_data") or {}
    motion_lora = config.get("motion_lora") or {}
    model = config.get("model") or {}

    verb_dictionary = (
        train_data.get("verb_dictionary")
        or motion_lora.get("verb_dictionary")
        or motion_lora.get("motion_names")
    )
    if not verb_dictionary:
        raise ValueError("scratch motion_lora requires train_data.verb_dictionary or motion_lora.verb_dictionary")

    # An empty list trains the basic actions only (no joint training).
    target_verbs = motion_lora.get("target_verbs")
    if target_verbs is None:
        target_verbs = train_data.get("target_verb")
    if target_verbs is None:
        raise ValueError("scratch motion_lora requires train_data.target_verb or motion_lora.target_verbs")

    manifest = {
        "base_model": model.get("model_path"),
        "weight_name": motion_lora.get("motion_lora_weight_name") or "pytorch_lora_weights.safetensors",
        "verb_dictionary": [str(item) for item in as_list(verb_dictionary)],
        "target_verb": next((str(item) for item in as_list(target_verbs)), None),
        "target_verbs": [str(item) for item in as_list(target_verbs)],
        "clip_similarity_temperature": motion_lora.get("clip_similarity_temperature", 0.03),
        "clip_top_k": motion_lora.get("clip_top_k", 0),
        "clip_model_name": motion_lora.get("clip_model_name") or "openai/clip-vit-base-patch32",
        "clip_text_template": motion_lora.get("clip_text_template") or "human action of {motion}",
        "lora_scale": motion_lora.get("motion_lora_scale", 1.0),
        "motion_lora_init": "scratch",
    }
    return manifest


def build_train_args(config: dict[str, Any]) -> list[str]:
    cli_args: list[str] = []
    for section_name, keys in SECTION_KEYS.items():
        section = config.get(section_name) or {}
        if not isinstance(section, dict):
            raise ValueError(f"{section_name} section must be a mapping")
        items = section_items(section_name, section)
        for key in keys:
            if key not in items or items[key] is None:
                continue
            values = normalize_value(key, items[key])
            if not values:
                continue
            cli_args.append(f"--{key}")
            cli_args.extend(values)
    return cli_args


def build_accelerate_command(config: dict[str, Any]) -> list[str]:
    accelerate = config.get("accelerate") or {}
    if not isinstance(accelerate, dict):
        raise ValueError("accelerate section must be a mapping")

    executable = accelerate.get("executable") or REPO_ROOT / ".venv" / "bin" / "accelerate"
    command = [resolve_repo_path(executable), "launch"]
    config_file = accelerate.get("config_file")
    if config_file:
        command.extend(["--config_file", resolve_repo_path(config_file)])
    for key in ["num_processes", "num_machines", "mixed_precision", "main_process_port"]:
        value = accelerate.get(key)
        if value is not None:
            command.extend([f"--{key}", str(value)])

    command.append("train.py")
    command.extend(build_train_args(config))
    return command


def build_env(config: dict[str, Any]) -> dict[str, str]:
    runtime = config.get("runtime") or {}
    env = os.environ.copy()
    env["TOKENIZERS_PARALLELISM"] = str(runtime.get("tokenizers_parallelism", "false")).lower()
    cuda_visible_devices = runtime.get("cuda_visible_devices")
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = str(cuda_visible_devices)
    return env


def shell_join(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def main() -> int:
    parser = argparse.ArgumentParser(description="Run CogVideoX finetune/train.py from an experiment YAML.")
    parser.add_argument("--config", required=True, help="Path to experiment YAML.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command without running it.")
    args = parser.parse_args()

    config_path = Path(args.config).expanduser()
    if not config_path.is_absolute():
        config_path = REPO_ROOT / config_path
    config = normalize_config(load_config(config_path), config_path)
    command = build_accelerate_command(config)
    env = build_env(config)

    if env.get("CUDA_VISIBLE_DEVICES"):
        print(f"CUDA_VISIBLE_DEVICES={env['CUDA_VISIBLE_DEVICES']}")
    print(f"cd {FINETUNE_DIR}")
    print(shell_join(command))
    if args.dry_run:
        return 0
    subprocess.run(command, cwd=FINETUNE_DIR, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
