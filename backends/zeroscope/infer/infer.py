from train.utils.clip_similarity import ClipSimilarityCalculator
import argparse
import csv
import gc
import os
import platform
import re
import warnings
import sys
from typing import Optional, List, Union
from pathlib import Path
from omegaconf import OmegaConf, ListConfig
import datetime
import torch
import numpy as np
from diffusers import DDIMScheduler, TextToVideoSDPipeline
from einops import rearrange
from torch import Tensor
from torch.nn.functional import interpolate
from tqdm import trange
import random
import traceback

from infer.utils.lora_handler import LoraHandler
from common.action_binding_questions import write_questions
from infer.utils.ddim_utils import ddim_inversion
import json
import decord
import subprocess
from logger import configure_logger
from train.utils.model_utils import (
    load_primary_models,
    freeze_models,
    unet_and_text_g_c,
    handle_memory_attention,
)
from train.utils.validation_utils import export_to_video

# Disable tokenizers parallelism warning
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# Add parent directory to path for imports
parent_dir = os.path.dirname(os.path.dirname(__file__))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

awesome_v2v_path = os.path.join(parent_dir, "awesome-diffusion-v2v")
if awesome_v2v_path not in sys.path:
    sys.path.insert(0, awesome_v2v_path)

# Evaluation metrics used for validation
EVALUATION_METRICS = [
    "aesthetic_score",
    "clip_consistency",
    "dino_consistency",
    "clip_text_alignment",
    "pick_score",
    "viclip_text_alignment",
]


def run_v2v_eval_subprocess(
    edit_video: Path, edit_prompt: str, eval_device: str, metrics: list
):
    """
    Run v2vbench evaluation in a fresh subprocess to fully release GPU memory after each call.
    Returns: dict metric -> scalar score
    """
    payload = {
        "edit_video": str(edit_video),
        "edit_prompt": edit_prompt,
        "metrics": metrics,
        "device": eval_device,
        "awesome_v2v_path": awesome_v2v_path,
    }
    code = r"""
import sys, json, os
from pathlib import Path
import torch

payload = json.load(sys.stdin)
awesome_v2v_path = payload.get("awesome_v2v_path")
if awesome_v2v_path and awesome_v2v_path not in sys.path:
    sys.path.insert(0, awesome_v2v_path)
from v2vbench import EvaluatorWrapper

device_str = payload["device"]
device = torch.device(device_str if device_str.startswith("cuda") and torch.cuda.is_available() else "cpu")
wrapper = EvaluatorWrapper(device=device, metrics=payload["metrics"])
results = wrapper.evaluate(
    edit_video=Path(payload["edit_video"]),
    reference_video=None,
    index_file=None,
    edit_prompt=payload["edit_prompt"],
    output_dir=None,
    save_results=False,
    save_summary=False,
    evaluator_kwargs=None,
)
# Normalize to scalar
for k, v in list(results.items()):
    if isinstance(v, dict) and "score" in v and v["score"]:
        results[k] = v["score"][0]
json.dump(results, sys.stdout)
"""
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            input=json.dumps(payload).encode(),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=True,
        )
        return json.loads(proc.stdout.decode())
    except subprocess.CalledProcessError as e:
        stderr = e.stderr.decode(errors="ignore") if e.stderr else ""
        stdout = e.stdout.decode(errors="ignore") if e.stdout else ""
        raise RuntimeError(
            f"Subprocess evaluation failed (returncode {e.returncode}). "
            f"stderr: {stderr.strip()} stdout: {stdout.strip()}"
        ) from e


def write_inference_metric_csvs(
    output_dir: str, metric_rows: List[dict], metrics: Optional[List[str]] = None
) -> None:
    metrics = metrics or EVALUATION_METRICS
    if not metric_rows:
        return

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    per_video_path = output_path / "inference_metrics.csv"
    summary_path = output_path / "inference_metrics_summary.csv"

    fieldnames = [
        "video_path",
        "prompt",
        "prompt_verb",
        "seed",
        "checkpoint_index",
        *metrics,
    ]
    with per_video_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()
        for row in metric_rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    with summary_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=["metric", "count", "mean", "std"])
        writer.writeheader()
        for metric in metrics:
            values = [float(row[metric]) for row in metric_rows if row.get(metric) not in (None, "")]
            if not values:
                continue
            mean = sum(values) / len(values)
            # Sample standard deviation (ddof=1), as in the reported tables.
            variance = (
                sum((value - mean) ** 2 for value in values) / (len(values) - 1)
                if len(values) > 1
                else 0.0
            )
            writer.writerow(
                {
                    "metric": metric,
                    "count": len(values),
                    "mean": mean,
                    "std": variance ** 0.5,
                }
            )
    print(f"Saved inference metric CSV: {per_video_path}")
    print(f"Saved inference metric summary CSV: {summary_path}")



def run_t2v_compbench_action_binding_subprocess(
    *,
    video_path: Path,
    output_path: Path,
    output_grid_path: Path,
    model_name: str,
    cuda_visible_devices: Optional[str] = None,
    t2v_python: Optional[Path] = None,
    compbench_root: Optional[Path] = None,
    read_prompt_file: Optional[Path] = None,
    model_path: str = "liuhaotian/llava-v1.5-13b",
    temperature: float = 0.1,
    seed: int = 0,
):
    command = [
        sys.executable,
        str(Path(parent_dir) / "eval" / "t2v_compbench_action_binding.py"),
        "--video-path",
        str(video_path),
        "--output-path",
        str(output_path),
        "--output-grid-path",
        str(output_grid_path),
        "--model-name",
        model_name,
        "--model-path",
        model_path,
        "--temperature",
        str(temperature),
        "--seed",
        str(seed),
    ]
    if t2v_python is not None:
        command.extend(["--t2v-python", str(t2v_python)])
    if compbench_root is not None:
        command.extend(["--compbench-root", str(compbench_root)])
    if read_prompt_file is not None:
        command.extend(["--read-prompt-file", str(read_prompt_file)])
    if cuda_visible_devices is not None:
        command.extend(["--cuda-visible-devices", cuda_visible_devices])

    proc = subprocess.run(
        command,
        cwd=parent_dir,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "T2V-CompBench action binding failed "
            f"(returncode {proc.returncode}). "
            f"stderr: {proc.stderr.strip()} stdout: {proc.stdout.strip()}"
        )
    return proc.stdout


def read_t2v_action_binding_score(csv_path: Path) -> Optional[float]:
    if not csv_path.exists():
        print(f"T2V-CompBench score CSV not found: {csv_path}")
        return None

    import csv

    scores = []
    with csv_path.open(newline="") as csvfile:
        reader = csv.DictReader(csvfile)
        if reader.fieldnames is None or "Score" not in reader.fieldnames:
            print(f"T2V-CompBench CSV has no Score column: {csv_path}")
            return None
        for row in reader:
            value = row.get("Score")
            if value in (None, ""):
                continue
            try:
                scores.append(float(value))
            except ValueError:
                print(f"Skipping non-numeric T2V-CompBench Score value: {value}")
    if not scores:
        print(f"T2V-CompBench CSV has no numeric Score values: {csv_path}")
        return None
    return sum(scores) / len(scores)


def t2v_config_value(config: Optional[dict], key: str, default=None):
    if not config:
        return default
    return config.get(key, default)


def run_t2v_action_binding_for_inference(
    *,
    video_paths: List[str],
    video_questions: List[tuple],
    output_dir: str,
    ckpt_idx: int,
    config: Optional[dict],
    comet_experiment=None,
) -> None:
    if not config or not config.get("enabled", False):
        return
    if not video_paths:
        print("T2V-CompBench action binding skipped: no inference videos")
        return

    output_base = Path(output_dir) / "t2v_compbench"
    output_path = Path(t2v_config_value(config, "output_path", output_base / "action_binding" / f"checkpoint_{ckpt_idx}"))
    output_grid_path = Path(t2v_config_value(config, "output_grid_path", output_base / "grid" / f"checkpoint_{ckpt_idx}"))
    video_dir = output_base / "inference_videos" / f"checkpoint_{ckpt_idx}"
    video_dir.mkdir(parents=True, exist_ok=True)

    for raw_video_path in video_paths:
        video_path = Path(raw_video_path)
        link_path = video_dir / video_path.name
        if link_path.exists() or link_path.is_symlink():
            continue
        link_path.symlink_to(video_path.resolve())

    model_name = str(t2v_config_value(config, "model_name", f"zeroscope_inference_checkpoint_{ckpt_idx}"))

    try:
        # Questions come from the generated prompts unless a file is given explicitly.
        read_prompt_file = t2v_config_value(config, "read_prompt_file", None)
        if read_prompt_file is None:
            read_prompt_file = write_questions(
                video_questions,
                output_base / "action_binding_questions" / f"checkpoint_{ckpt_idx}.json",
            )

        print(
            "Running T2V-CompBench action binding for inference "
            f"checkpoint={ckpt_idx} videos={len(video_paths)}"
        )
        run_t2v_compbench_action_binding_subprocess(
            video_path=video_dir,
            output_path=output_path,
            output_grid_path=output_grid_path,
            model_name=model_name,
            cuda_visible_devices=t2v_config_value(config, "cuda_visible_devices", None),
            t2v_python=Path(t2v_config_value(config, "t2v_python", ".venv_t2vcompbench/bin/python")),
            compbench_root=Path(t2v_config_value(config, "compbench_root", "thirdparty/T2V-CompBench")),
            read_prompt_file=Path(read_prompt_file),
            model_path=str(t2v_config_value(config, "model_path", "liuhaotian/llava-v1.5-13b")),
            temperature=float(t2v_config_value(config, "temperature", 0.1)),
            seed=int(t2v_config_value(config, "seed", 0)),
        )
        csv_path = output_path / f"{model_name}_action_binding_score.csv"
        from zsac_common.metrics import normalize_action_binding_score

        # Comet gets the paper's 0-1 scale; the score CSV keeps the raw 1-4 values.
        score = normalize_action_binding_score(read_t2v_action_binding_score(csv_path))
        if comet_experiment is not None:
            if score is None:
                comet_experiment.log_metric("inference/t2v_compbench_action_binding_status", 0.0, step=ckpt_idx)
                comet_experiment.log_metric("inference/action-bind_status", 0.0, step=ckpt_idx)
            else:
                comet_experiment.log_metric("inference/t2v_compbench_action_binding", score, step=ckpt_idx)
                comet_experiment.log_metric("inference/t2v_compbench_action_binding_status", 1.0, step=ckpt_idx)
                comet_experiment.log_metric("inference/action-bind", score, step=ckpt_idx)
                comet_experiment.log_metric("inference/action-bind_status", 1.0, step=ckpt_idx)
            comet_experiment.flush()
        print(f"T2V-CompBench action binding output: {output_path}")
    except Exception as error:
        output_path.mkdir(parents=True, exist_ok=True)
        (output_path / "t2v_compbench_action_binding_error.txt").write_text(str(error), encoding="utf-8")
        if comet_experiment is not None:
            comet_experiment.log_metric("inference/t2v_compbench_action_binding_status", 0.0, step=ckpt_idx)
            comet_experiment.log_metric("inference/action-bind_status", 0.0, step=ckpt_idx)
            comet_experiment.flush()
        print(f"Failed to run T2V-CompBench action binding for inference: {error}")



def initialize_pipeline(
    model: str,
    device: str = "cuda",
    xformers: bool = False,
    sdp: bool = False,
    lora_path: str = "",
    lora_rank: int = 64,
    lora_scale: float = 1.0,
    verb_mapping: dict = None,
    motion: str = None,
    prompt: str = None,
    clip_similarity_temperature: float = 1.0,
    clip_top_k: int = 0,
    apply_spatial_lora: bool = False,
    spatial_lora_path: str = "",
    spatial_lora_scale: float = 1.0,
    # CLIP backend settings (hf or openclip). See train/utils/clip_similarity.py for details
    clip_backend: str = "hf",
    clip_model_name: Optional[str] = None,
    clip_pretrained: Optional[str] = None,
):
    """
    Initialize the inference pipeline with optional Temporal and Spatial LoRAs.

    Args:
        apply_spatial_lora: Whether to apply spatial LoRA
        spatial_lora_path: Path to spatial LoRA directory (e.g., .../checkpoint-{idx}/spatial/lora)
        spatial_lora_scale: Scale for spatial LoRA (weights are determined by CLIP similarity)
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        scheduler, tokenizer, text_encoder, vae, unet = load_primary_models(model)

    # Freeze any necessary models
    freeze_models([vae, text_encoder, unet])

    # Enable xformers if available
    handle_memory_attention(xformers, sdp, unet)

    # For logging: keep the similarity/weighting values used for temporal LoRA
    lora_similarity_weights = None

    # Handle multiple LoRAs for motion dataset
    if not lora_path:
        print("Running baseline inference without LoRA adapters.")
    elif verb_mapping and verb_mapping.get("dataset_type") == "motion":
        # Prepare mapping and weights
        temporal_lora_mapping = verb_mapping.get("temporal_lora_mapping", {})
        verb_dictionary = verb_mapping.get("verb_dictionary", [])

        # Decide weights
        if motion and motion in temporal_lora_mapping:
            similarity_weights = {motion: 1.0}
        elif prompt is not None:
            print(f"Computing CLIP similarity weights for: {prompt}")
            # Initialize the CLIP similarity calculator (backend can be specified from the config)
            clip_calculator = ClipSimilarityCalculator(
                device=device,
                backend=clip_backend,
                model_name=clip_model_name,
                pretrained=clip_pretrained,
            )
            similarity_weights = clip_calculator.calculate_similarities(
                target_verb=prompt,
                verb_dictionary=verb_dictionary,
                temperature=clip_similarity_temperature,
            )
            if clip_top_k and clip_top_k > 0:
                similarity_weights = dict(
                    sorted(
                        similarity_weights.items(), key=lambda x: x[1], reverse=True
                    )[:clip_top_k]
                )
            print("CLIP Similarity Weights (applied):")
            for verb, weight in sorted(
                similarity_weights.items(), key=lambda x: x[1], reverse=True
            ):
                print(f"  {verb:20s}: {lora_scale * weight:.4f}")
        else:
            raise ValueError(
                f"Either motion or prompt must be specified for motion dataset. Available motions: {list(temporal_lora_mapping.keys())}"
            )

        # Extract checkpoint index from lora_path to find verb-specific files
        # lora_path format: .../checkpoint-{idx}/temporal/lora
        import re

        checkpoint_match = re.search(r"checkpoint-(\d+)", lora_path)
        if not checkpoint_match:
            raise ValueError(
                f"Could not extract checkpoint index from lora_path: {lora_path}"
            )
        checkpoint_idx = checkpoint_match.group(1)

        # Inject only LoRAs that have non-zero weights
        lora_managers_temporal = []
        applied_weights = {}
        for verb, weight in sorted(
            similarity_weights.items(), key=lambda x: x[1], reverse=True
        ):
            if weight <= 0:
                continue
            if verb not in verb_dictionary:
                print(f"[WARN] Verb '{verb}' not in verb_dictionary; skipping.")
                continue

            applied_scale = lora_scale * weight
            applied_weights[verb] = applied_scale

            # Sanitize verb name for file path
            verb_safe = str(verb).replace(" ", "_").replace("/", "_")
            # Build path: .../checkpoint-{idx}/temporal/lora/{idx}_{verb}.pt
            # NOTE: keep the trailing "lora" directory so we actually point at the saved files
            verb_lora_file = os.path.join(lora_path, f"{checkpoint_idx}_{verb_safe}.pt")

            if not os.path.exists(verb_lora_file):
                print(f"[WARN] LoRA file not found for verb '{verb}': {verb_lora_file}")
                continue

            print(
                f"Loading temporal LoRA for verb '{verb}' from {verb_lora_file} (scale={applied_scale:.4f})"
            )

            lora_manager_temporal = LoraHandler(
                version="cloneofsimo",
                use_unet_lora=True,
                use_text_lora=False,
                save_for_webui=False,
                only_for_webui=False,
                unet_replace_modules=["TransformerTemporalModel"],
                text_encoder_replace_modules=None,
                lora_bias=None,
            )

            # Create temporary directory with the verb's LoRA file
            import tempfile
            import shutil

            tmp_dir = tempfile.mkdtemp(prefix=f"lora_{verb_safe}_")
            try:
                tmp_lora_file = os.path.join(tmp_dir, "unet.pt")
                shutil.copy(verb_lora_file, tmp_lora_file)

                _, _ = lora_manager_temporal.add_lora_to_model(
                    True,
                    unet,
                    lora_manager_temporal.unet_replace_modules,
                    0,
                    tmp_dir,
                    r=lora_rank,
                    scale=applied_scale,
                )
                lora_managers_temporal.append(lora_manager_temporal)
            finally:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        if not lora_managers_temporal:
            raise ValueError(
                "No temporal LoRA loaded. Please check verb_mapping and checkpoint files."
            )

        # Store actually applied scales (includes lora_scale multiplier) for logging
        lora_similarity_weights = applied_weights
    else:
        # For regular dataset, single temporal LoRA
        lora_manager_temporal = LoraHandler(
            version="cloneofsimo",
            use_unet_lora=True,
            use_text_lora=False,
            save_for_webui=False,
            only_for_webui=False,
            unet_replace_modules=["TransformerTemporalModel"],
            text_encoder_replace_modules=None,
            lora_bias=None,
        )

        _, _ = lora_manager_temporal.add_lora_to_model(
            True,
            unet,
            lora_manager_temporal.unet_replace_modules,
            0,
            lora_path,
            r=lora_rank,
            scale=lora_scale,
        )

    # Load Spatial LoRA with weighted application (similar to Temporal LoRA)
    if apply_spatial_lora and spatial_lora_path:
        print(f"\n{'='*20} Spatial LoRA Loading {'='*20}")

        # Extract checkpoint index from spatial_lora_path
        checkpoint_match = re.search(r"checkpoint-(\d+)", spatial_lora_path)
        if not checkpoint_match:
            print(f"[WARN] Could not extract checkpoint index from spatial_lora_path: {spatial_lora_path}")
        else:
            checkpoint_idx = checkpoint_match.group(1)
            spatial_lora_type = verb_mapping.get("spatial_lora_type", "per_motion_class") if verb_mapping else "per_motion_class"

            import glob
            import tempfile
            import shutil

            lora_managers_spatial = []
            spatial_applied_weights = {}

            if verb_mapping and verb_mapping.get("dataset_type") == "motion":
                # Motion dataset: apply spatial LoRAs with same weights as temporal LoRAs
                if spatial_lora_type == "per_motion_class":
                    # Per-class mode: use same similarity_weights as temporal LoRA
                    print(f"Spatial LoRA mode: per_motion_class (using CLIP similarity weights)")

                    # similarity_weights was computed above for temporal LoRA
                    if lora_similarity_weights:
                        for verb, applied_scale_temporal in lora_similarity_weights.items():
                            # Calculate spatial scale based on temporal weight ratio
                            weight_ratio = applied_scale_temporal / lora_scale if lora_scale != 0 else applied_scale_temporal
                            applied_scale = spatial_lora_scale * weight_ratio

                            verb_safe = str(verb).replace(" ", "_").replace("/", "_")
                            spatial_lora_file = os.path.join(spatial_lora_path, f"{checkpoint_idx}_{verb_safe}.pt")

                            if not os.path.exists(spatial_lora_file):
                                print(f"  [WARN] Spatial LoRA file not found for '{verb}': {spatial_lora_file}")
                                continue

                            print(f"  Loading spatial LoRA for '{verb}' (scale={applied_scale:.4f})")

                            lora_manager_spatial = LoraHandler(
                                version="cloneofsimo",
                                use_unet_lora=True,
                                use_text_lora=False,
                                save_for_webui=False,
                                only_for_webui=False,
                                unet_replace_modules=["Transformer2DModel"],
                                text_encoder_replace_modules=None,
                                lora_bias=None,
                            )

                            tmp_dir = tempfile.mkdtemp(prefix=f"spatial_lora_{verb_safe}_")
                            try:
                                tmp_lora_file = os.path.join(tmp_dir, "unet.pt")
                                shutil.copy(spatial_lora_file, tmp_lora_file)

                                _, _ = lora_manager_spatial.add_lora_to_model(
                                    True,
                                    unet,
                                    lora_manager_spatial.unet_replace_modules,
                                    0,
                                    tmp_dir,
                                    r=lora_rank,
                                    scale=applied_scale,
                                )
                                lora_managers_spatial.append(lora_manager_spatial)
                                spatial_applied_weights[verb] = applied_scale
                            finally:
                                shutil.rmtree(tmp_dir, ignore_errors=True)
                    else:
                        print("  [WARN] No similarity weights available for spatial LoRA")

                else:
                    # Per-video mode: load all spatial LoRAs for the matching classes
                    print(f"Spatial LoRA mode: per_video (loading all LoRAs for matching classes)")

                    # Get list of all spatial LoRA files
                    pt_files = glob.glob(os.path.join(spatial_lora_path, f"{checkpoint_idx}_*.pt"))

                    # Filter by classes that have non-zero temporal weights
                    if lora_similarity_weights:
                        loaded_files = set()
                        for verb in lora_similarity_weights.keys():
                            verb_safe = str(verb).replace(" ", "_").replace("/", "_")
                            # Find all files matching this verb (could be Video_0, Video_1, etc.)
                            matching_files = [f for f in pt_files if verb_safe in os.path.basename(f)]

                            if not matching_files:
                                # Try to find Video_X files if per-video naming
                                # Only load each file once across all verbs to avoid duplicate loading
                                matching_files = [f for f in pt_files if "Video_" in os.path.basename(f) and f not in loaded_files]

                            for spatial_lora_file in matching_files:
                                if spatial_lora_file in loaded_files:
                                    continue
                                loaded_files.add(spatial_lora_file)
                                file_basename = os.path.basename(spatial_lora_file)
                                print(f"  Loading spatial LoRA: {file_basename} (scale={spatial_lora_scale:.4f})")

                                lora_manager_spatial = LoraHandler(
                                    version="cloneofsimo",
                                    use_unet_lora=True,
                                    use_text_lora=False,
                                    save_for_webui=False,
                                    only_for_webui=False,
                                    unet_replace_modules=["Transformer2DModel"],
                                    text_encoder_replace_modules=None,
                                    lora_bias=None,
                                )

                                tmp_dir = tempfile.mkdtemp(prefix="spatial_lora_")
                                try:
                                    tmp_lora_file = os.path.join(tmp_dir, "unet.pt")
                                    shutil.copy(spatial_lora_file, tmp_lora_file)

                                    _, _ = lora_manager_spatial.add_lora_to_model(
                                        True,
                                        unet,
                                        lora_manager_spatial.unet_replace_modules,
                                        0,
                                        tmp_dir,
                                        r=lora_rank,
                                        scale=spatial_lora_scale,
                                    )
                                    lora_managers_spatial.append(lora_manager_spatial)
                                    spatial_applied_weights[file_basename] = spatial_lora_scale
                                finally:
                                    shutil.rmtree(tmp_dir, ignore_errors=True)
                    else:
                        print("  [WARN] No similarity weights available for spatial LoRA")

            else:
                # Non-motion dataset: load single spatial LoRA (original behavior)
                pt_files = glob.glob(os.path.join(spatial_lora_path, "*.pt"))
                if pt_files:
                    spatial_lora_file = pt_files[0]
                    print(f"  Loading single spatial LoRA: {os.path.basename(spatial_lora_file)} (scale={spatial_lora_scale:.4f})")

                    lora_manager_spatial = LoraHandler(
                        version="cloneofsimo",
                        use_unet_lora=True,
                        use_text_lora=False,
                        save_for_webui=False,
                        only_for_webui=False,
                        unet_replace_modules=["Transformer2DModel"],
                        text_encoder_replace_modules=None,
                        lora_bias=None,
                    )

                    tmp_dir = tempfile.mkdtemp(prefix="spatial_lora_")
                    try:
                        tmp_lora_file = os.path.join(tmp_dir, "unet.pt")
                        shutil.copy(spatial_lora_file, tmp_lora_file)

                        _, _ = lora_manager_spatial.add_lora_to_model(
                            True,
                            unet,
                            lora_manager_spatial.unet_replace_modules,
                            0,
                            tmp_dir,
                            r=lora_rank,
                            scale=spatial_lora_scale,
                        )
                        lora_managers_spatial.append(lora_manager_spatial)
                        spatial_applied_weights[os.path.basename(spatial_lora_file)] = spatial_lora_scale
                    finally:
                        shutil.rmtree(tmp_dir, ignore_errors=True)
                else:
                    print(f"  [WARN] No spatial LoRA files found in {spatial_lora_path}")

            if lora_managers_spatial:
                print(f"Spatial LoRAs loaded successfully (total: {len(lora_managers_spatial)})")
            else:
                print("[WARN] No spatial LoRAs were loaded")

        print(f"{'='*62}\n")

    unet.eval()
    text_encoder.eval()
    unet_and_text_g_c(unet, text_encoder, False, False)

    pipe = TextToVideoSDPipeline.from_pretrained(
        pretrained_model_name_or_path=model,
        scheduler=scheduler,
        tokenizer=tokenizer,
        text_encoder=text_encoder.to(device=device, dtype=torch.half),
        vae=vae.to(device=device, dtype=torch.half),
        unet=unet.to(device=device, dtype=torch.half),
    )
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)

    return pipe, lora_similarity_weights



def inverse_video(pipe, latents, num_steps):
    ddim_inv_scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    ddim_inv_scheduler.set_timesteps(num_steps)

    ddim_inv_latent = ddim_inversion(
        pipe,
        ddim_inv_scheduler,
        video_latent=latents.to(pipe.device),
        num_inv_steps=num_steps,
        prompt="",
    )[-1]
    return ddim_inv_latent


def prepare_input_latents(
    pipe: TextToVideoSDPipeline,
    batch_size: int,
    num_frames: int,
    height: int,
    width: int,
    latents_path: str,
    noise_prior: float,
):
    # initialize with random gaussian noise
    scale = pipe.vae_scale_factor
    shape = (
        batch_size,
        pipe.unet.config.in_channels,
        num_frames,
        height // scale,
        width // scale,
    )
    if noise_prior > 0.0:
        cached_latents = torch.load(latents_path)
        if "inversion_noise" not in cached_latents:
            latents = inverse_video(
                pipe, cached_latents["latents"].unsqueeze(0), 50
            ).squeeze(0)
        else:
            latents = torch.load(latents_path)["inversion_noise"].unsqueeze(0)
        if latents.shape[0] != batch_size:
            latents = latents.repeat(batch_size, 1, 1, 1, 1)
        if latents.shape != shape:
            latents = interpolate(
                rearrange(latents, "b c f h w -> (b f) c h w", b=batch_size),
                (height // scale, width // scale),
                mode="bilinear",
            )
            latents = rearrange(latents, "(b f) c h w -> b c f h w", b=batch_size)
        noise = torch.randn_like(latents, dtype=torch.half)
        latents = (noise_prior) ** 0.5 * latents + (1 - noise_prior) ** 0.5 * noise
    else:
        latents = torch.randn(shape, dtype=torch.half)

    return latents


def encode(pipe: TextToVideoSDPipeline, pixels: Tensor, batch_size: int = 8):
    nf = pixels.shape[2]
    pixels = rearrange(pixels, "b c f h w -> (b f) c h w")

    latents = []
    for idx in trange(
        0,
        pixels.shape[0],
        batch_size,
        desc="Encoding to latents...",
        unit_scale=batch_size,
        unit="frame",
    ):
        pixels_batch = pixels[idx : idx + batch_size].to(pipe.device, dtype=torch.half)
        latents_batch = pipe.vae.encode(pixels_batch).latent_dist.sample()
        latents_batch = latents_batch.mul(pipe.vae.config.scaling_factor).cpu()
        latents.append(latents_batch)
    latents = torch.cat(latents)

    latents = rearrange(latents, "(b f) c h w -> b c f h w", f=nf)

    return latents


def get_config_value(item, *names, default=None):
    for name in names:
        if isinstance(item, dict) and name in item:
            return item[name]
        if hasattr(item, name):
            return getattr(item, name)
        if hasattr(item, "get"):
            try:
                value = item.get(name)
            except Exception:
                value = None
            if value is not None:
                return value
    return default


def load_verb_mapping(checkpoint_folder, checkpoint_index):
    """Read verb_mapping.json from the run folder or its checkpoint folder.

    Training writes it to both, so a copied checkpoint folder alone is enough.
    Returns None for a single-LoRA run, which has no mapping.
    """
    for mapping_path in (
        os.path.join(checkpoint_folder, "verb_mapping.json"),
        os.path.join(checkpoint_folder, f"checkpoint-{checkpoint_index}", "verb_mapping.json"),
    ):
        if os.path.exists(mapping_path):
            with open(mapping_path, "r") as f:
                verb_mapping = json.load(f)
            print(f"Loaded verb mapping from {mapping_path}")
            return verb_mapping
    return None


def check_single_temporal_lora(lora_path, checkpoint_folder, checkpoint_index):
    """Fail if single-LoRA inference would find no LoRA file.

    The single-LoRA loader only finds a "*unet*.pt" file. Without one it would
    inject untrained LoRAs and silently generate base-model videos, e.g. for a
    per-action checkpoint whose verb_mapping.json is missing.
    """
    if os.path.isdir(lora_path) and not any(
        "unet" in name and name.endswith((".pt", ".safetensors"))
        for name in os.listdir(lora_path)
    ):
        raise FileNotFoundError(
            f"No temporal LoRA file for single-LoRA inference in {lora_path}. "
            "For a per-action checkpoint, verb_mapping.json must be in "
            f"{checkpoint_folder} or its checkpoint-{checkpoint_index} folder."
        )


def normalize_prompt_items(prompt_items):
    entries = []
    for item in prompt_items or []:
        generation_prompt = get_config_value(item, "generation_prompt", "prompt")
        target_action = get_config_value(
            item, "target_action", "action", "prompt_verb"
        )
        motion = get_config_value(item, "motion")

        if not generation_prompt:
            if not target_action:
                raise ValueError(
                    f"prompt_items entry needs generation_prompt or target_action: {item}"
                )
            generation_prompt = f"A man is doing {target_action} in the stadium."

        if "???" in str(generation_prompt) and target_action:
            generation_prompt = str(generation_prompt).replace(
                "???", f"doing {target_action}"
            )

        entries.append(
            {
                "generation_prompt": str(generation_prompt),
                "target_action": target_action,
                "motion": motion,
            }
        )
    return entries


@torch.inference_mode()
def inference(
    model: str,
    prompt: Optional[Union[str, List[str]]] = None,
    prompt_verb: Optional[Union[str, List[str]]] = None,
    prompt_items: Optional[List[dict]] = None,
    negative_prompt: Optional[str] = None,
    batch_size: int = 1,
    width: int = 256,
    height: int = 256,
    num_frames: int = 24,
    num_steps: int = 50,
    guidance_scale: float = 15,
    device: str = "cuda",
    xformers: bool = False,
    sdp: bool = False,
    lora_path: str = "",
    lora_rank: int = 64,
    lora_scale: float = 1.0,
    seed: Optional[int] = None,
    latents_path: str = "",
    noise_prior: float = 0.0,
    repeat_num: int = 1,
    ckpt_idx: int = 0,
    train_name: str = "",
    verb_mapping: dict = None,
    motion: str = None,
    motions: Optional[List[str]] = None,
    out_name: str = "",
    fps: int = 8,
    clip_similarity_temperature: float = 1.0,
    disable_comet: bool = False,
    disable_validation: bool = False,
    validation_device: str = "cuda",
    evaluation_metrics: Optional[List[str]] = None,
    clip_top_k: int = 0,
    apply_spatial_lora: bool = False,
    spatial_lora_path: str = "",
    spatial_lora_scale: float = 1.0,
    seeds: Optional[List[int]] = None,
    # CLIP backend settings (hf or openclip). See train/utils/clip_similarity.py for details
    clip_backend: str = "hf",
    clip_model_name: Optional[str] = None,
    clip_pretrained: Optional[str] = None,
    t2v_compbench_action_binding: Optional[dict] = None,
):
    # prompt_items = [{target_action, generation_prompt}, ...] can replace prompt and prompt_verb.
    normalized_items = normalize_prompt_items(prompt_items) if prompt_items else []
    if normalized_items:
        prompts = [item["generation_prompt"] for item in normalized_items]
        prompt_verbs = [item.get("target_action") for item in normalized_items]
        item_motions = [item.get("motion") for item in normalized_items]
    else:
        prompts: List[str] = prompt if isinstance(prompt, list) else [prompt]
        prompt_verbs: List[Optional[str]]
        if isinstance(prompt_verb, list):
            prompt_verbs = prompt_verb
        else:
            prompt_verbs = [prompt_verb] * len(prompts)
        item_motions = [None] * len(prompts)

    if len(prompt_verbs) != len(prompts):
        raise ValueError("The numbers of prompt and prompt_verb do not match.")

    # Mutual exclusivity check between motion and motions
    if motion and motions:
        raise ValueError("motion and motions cannot be specified at the same time. Specify only one of them.")

    # Make a list of motions and associate them. A motion in prompt_items is treated as an individual specification.
    motion_list: List[Optional[str]]
    if motions:
        if isinstance(motions, list):
            motion_list = motions
        else:
            motion_list = [motions] * len(prompts)
        if len(motion_list) != len(prompts):
            raise ValueError("The numbers of prompt and motions do not match.")
    elif motion:
        # For a single motion, use the same one for all prompts
        motion_list = [motion] * len(prompts)
    elif any(item_motions):
        motion_list = item_motions
    else:
        # If neither motion nor motions is specified, use CLIP similarity
        motion_list = [None] * len(prompts)

    comet_experiment = None
    if not disable_comet:
        logged_params = {
            "model": model,
            "prompt": prompts,
            "prompt_verb": prompt_verbs,
            "prompt_items": normalized_items,
            "negative_prompt": negative_prompt,
            "width": width,
            "height": height,
            "num_frames": num_frames,
            "num_steps": num_steps,
            "guidance_scale": guidance_scale,
            "device": device,
            "xformers": xformers,
            "sdp": sdp,
            "lora_path": lora_path,
            "lora_rank": lora_rank,
            "lora_scale": lora_scale,
            "seed": seed,
            "latents_path": latents_path,
            "noise_prior": noise_prior,
            "repeat_num": repeat_num,
            "ckpt_idx": ckpt_idx,
            "train_name": train_name,
            "motion": motion,
            "clip_similarity_temperature": clip_similarity_temperature,
            "clip_top_k": clip_top_k,
            # CLIP backend settings (hf or openclip)
            "clip_backend": clip_backend,
            "clip_model_name": clip_model_name,
            "clip_pretrained": clip_pretrained,
            "validation_device": validation_device,
        }
        comet_experiment = configure_logger(
            logged_params=logged_params,
            model_name="infer",
            disable_logging=disable_comet,
        )

    # Setup evaluator options for validation (run in subprocess per video)
    # V2VBench metrics to compute for each video; None runs all of them.
    evaluation_metrics = list(evaluation_metrics or EVALUATION_METRICS)
    all_metrics_scores = {metric: [] for metric in evaluation_metrics}
    metric_rows: List[dict] = []
    generated_video_paths: List[str] = []
    # (file name prefix, prompt) of each video, for the action-binding questions
    generated_video_questions: List[tuple] = []
    if not disable_validation:
        # Allow GPU validation if requested and available
        if validation_device.startswith("cuda") and not torch.cuda.is_available():
            print(
                "validation_device is set to 'cuda' but CUDA is not available. Falling back to CPU."
            )
        print(
            f"Validation metrics will run per-video in subprocess (device={validation_device})"
        )

    # Validate seed / repeat configuration
    if seeds and repeat_num != 1:
        raise ValueError(
            "Do not use both repeat_num and seeds. If seeds is provided, set repeat_num=1."
        )
    if seeds and seed is not None:
        raise ValueError("Do not use both seed and seeds list. Specify only one.")

    comet_step_idx = 0  # Manage the Comet step as a running count

    with torch.autocast(device, dtype=torch.half):
        for prompt_text, prompt_verb_item, motion_item in zip(
            prompts, prompt_verbs, motion_list
        ):
            # Only the verb can be specified for CLIP similarity (if unspecified, use the whole prompt)
            similarity_prompt = prompt_verb_item if prompt_verb_item else prompt_text

            # Compute the LoRA weights for each prompt
            # If motion_item is specified, skip the CLIP similarity computation
            pipe, lora_similarity_weights = initialize_pipeline(
                model,
                device,
                xformers,
                sdp,
                lora_path,
                lora_rank,
                lora_scale,
                verb_mapping,
                motion_item,  # Motion for each prompt
                prompt=similarity_prompt if not motion_item else None,  # Do not pass prompt when motion is specified
                clip_similarity_temperature=clip_similarity_temperature,
                clip_top_k=clip_top_k,
                apply_spatial_lora=apply_spatial_lora,
                spatial_lora_path=spatial_lora_path,
                spatial_lora_scale=spatial_lora_scale,
                # CLIP backend settings (hf or openclip)
                clip_backend=clip_backend,
                clip_model_name=clip_model_name,
                clip_pretrained=clip_pretrained,
            )


            # Decide seeds (apply all seeds to each prompt)
            seed_list = (
                seeds if seeds else ([None] * repeat_num if repeat_num else [None])
            )

            for seed_item in seed_list:
                comet_step_idx += 1

                if seed_item is None:
                    random_seed = random.randint(100, 10000000)
                else:
                    random_seed = seed_item
                torch.manual_seed(random_seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(random_seed)
                np.random.seed(random_seed)
                random.seed(random_seed)

                init_latents = prepare_input_latents(
                    pipe=pipe,
                    batch_size=batch_size,
                    num_frames=num_frames,
                    height=height,
                    width=width,
                    latents_path=latents_path,
                    noise_prior=noise_prior,
                )

                prompt_for_pipe = (
                    [prompt_text] * batch_size if batch_size > 1 else prompt_text
                )
                negative_prompt_for_pipe = (
                    [negative_prompt] * batch_size
                    if batch_size > 1 and negative_prompt is not None
                    else negative_prompt
                )

                with torch.no_grad():
                    video_frames = pipe(
                        prompt=prompt_for_pipe,
                        negative_prompt=negative_prompt_for_pipe,
                        width=width,
                        height=height,
                        num_frames=num_frames,
                        num_inference_steps=num_steps,
                        guidance_scale=guidance_scale,
                        latents=init_latents,
                        # seed=seed,
                    ).frames

                # Keep filenames short. Long natural-language prompts can exceed
                # filesystem filename limits; the full prompt is stored in the manifest.
                slug_source = prompt_verb_item or prompt_text
                prompt_slug = re.sub(r'[<>:"/\\|?*\x00-\x1F]', "_", str(slug_source))
                prompt_slug = re.sub(r"\s+", "_", prompt_slug).replace(",", "").replace(".", "")
                prompt_slug = prompt_slug[:80].strip("_") or "prompt"
                out_prefix = os.path.join(out_name, prompt_slug)

                # save to mp4
                export_to_video(
                    video_frames,
                    out_path := f"{out_prefix}_{random_seed}_{ckpt_idx}.mp4",
                    fps,
                )
                print(f"save to {out_path}")
                generated_video_paths.append(out_path)
                generated_video_questions.append((prompt_slug, prompt_text))

                inference_manifest_path = os.path.join(out_name, "inference_manifest.jsonl")
                try:
                    with open(inference_manifest_path, "a", encoding="utf-8") as manifest_file:
                        json.dump(
                            {
                                "video_path": out_path,
                                "prompt": prompt_text,
                                "prompt_verb": prompt_verb_item,
                                "seed": random_seed,
                                "checkpoint_index": ckpt_idx,
                                "lora_similarity_weights": lora_similarity_weights or {},
                            },
                            manifest_file,
                            ensure_ascii=False,
                        )
                        manifest_file.write("\n")
                except Exception as e:
                    print(f"Failed to write inference manifest: {e}")

                # Log generated video to Comet with prompt and weighting metadata
                if comet_experiment is not None:
                    try:
                        sorted_scales = dict(
                            sorted(
                                (lora_similarity_weights or {}).items(),
                                key=lambda kv: kv[1],
                                reverse=True,
                            )
                        )
                        comet_experiment.log_video(
                            out_path,
                            name=os.path.basename(out_path),
                            step=comet_step_idx,
                            metadata={
                                "prompt": prompt_text,
                                "prompt_verb": prompt_verb_item,
                                "scales_applied": sorted_scales,
                            },
                        )
                        comet_experiment.flush()
                    except Exception as e:
                        print(f"Failed to log video to Comet: {e}")
                        traceback.print_exc()

                if not disable_validation:
                    try:
                        results = run_v2v_eval_subprocess(
                            edit_video=Path(out_path),
                            edit_prompt=prompt_text,
                            eval_device=validation_device,
                            metrics=evaluation_metrics,
                        )

                        metric_scores = {}
                        for metric in evaluation_metrics:
                            if metric in results:
                                score = results[metric]
                                metric_scores[metric] = score
                                all_metrics_scores[metric].append(score)

                        print(f"\nEvaluation Metrics for: {out_path}")
                        for metric, score in metric_scores.items():
                            print(f"{metric}: {score:.4f}")

                        metric_rows.append(
                            {
                                "video_path": out_path,
                                "prompt": prompt_text,
                                "prompt_verb": prompt_verb_item,
                                "seed": random_seed,
                                "checkpoint_index": ckpt_idx,
                                **metric_scores,
                            }
                        )

                        if comet_experiment is not None:
                            comet_experiment.log_metrics(
                                metric_scores, step=comet_step_idx
                            )
                            comet_experiment.flush()
                    except Exception as e:
                        print(
                            f"Failed to calculate evaluation metrics for {out_path}: {e}"
                        )
                        traceback.print_exc()
                    finally:
                        if "results" in locals():
                            del results
                        if torch.cuda.is_available():
                            torch.cuda.empty_cache()
                # # save to gif
                # file_name = f"{out_name}_{random_seed}.gif"
                # imageio.mimsave(file_name, video_frames, 'GIF', duration=1000 * 1 / args.fps, loop=0)

            # Release the generation pipeline before running external evaluation.
            # T2V-CompBench loads a large LLaVA model in a subprocess, so keeping the
            # diffusion pipeline resident can easily cause GPU memory pressure.
            try:
                pipe.to("cpu")
            except Exception as e:
                print(f"Failed to move inference pipeline to CPU before cleanup: {e}")
            del pipe
            if "video_frames" in locals():
                del video_frames
            if "init_latents" in locals():
                del init_latents
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
            gc.collect()

    if not disable_validation:
        avg_metrics = {}
        evaluated_count = 0
        for metric, values in all_metrics_scores.items():
            if values:
                evaluated_count = max(evaluated_count, len(values))
                avg_metrics[metric] = sum(values) / len(values)

        if avg_metrics:
            print("\nAverage Evaluation Metrics")
            print(f"Number of videos: {evaluated_count}")
            for metric, avg_score in avg_metrics.items():
                print(f"Average {metric}: {avg_score:.4f}")

            if comet_experiment is not None:
                for metric, avg_score in avg_metrics.items():
                    comet_experiment.log_metric(
                        f"validation/avg_{metric}", avg_score, step=ckpt_idx
                    )

        write_inference_metric_csvs(out_name, metric_rows, evaluation_metrics)

    run_t2v_action_binding_for_inference(
        video_paths=generated_video_paths,
        video_questions=generated_video_questions,
        output_dir=out_name,
        ckpt_idx=ckpt_idx,
        config=t2v_compbench_action_binding,
        comet_experiment=comet_experiment,
    )

    if comet_experiment is not None:
        comet_experiment.end()


# REVIEW: Make this a main function
if __name__ == "__main__":
    decord.bridge.set_bridge("torch")

    # fmt: off
    # REVIEW: Receive arguments with arg_parse (YAML as the base, allow overriding only the bare minimum)
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        required=True,
        help="Path to YAML config file (primary source of settings).",
    )
    parser.add_argument(
        "--disable_comet",
        "--dc",
        action="store_true",
        help="Disable Comet logging during inference/validation.",
    )
    parser.add_argument(
        "--disable_validation",
        "--dv",
        action="store_true",
        help="Skip validation metrics calculation (awesome-diffusion-v2v).",
    )
    parser.add_argument(
        "--validation_device",
        type=str,
        default=None,
        help="Optional override for config.validation_device.",
    )
    parser.add_argument(
        "--checkpoint_folder",
        type=str,
        default=None,
        help="Training output folder whose LoRAs are used (overrides the config).",
    )
    cmd_args = parser.parse_args()
    # fmt: on

    # Load config from YAML (config is primary)
    config = OmegaConf.load(cmd_args.config)

    # Use YAML as the base and allow only minimal CLI overrides
    if cmd_args.disable_comet:
        config.disable_comet = True
    if cmd_args.disable_validation:
        config.disable_validation = True
    if cmd_args.validation_device is not None:
        config.validation_device = cmd_args.validation_device
    if cmd_args.checkpoint_folder is not None:
        config.checkpoint_folder = cmd_args.checkpoint_folder

    # Convert OmegaConf -> Python objects (turn ListConfig etc. into plain types)
    # A value written as ??? in the config must be given, e.g. --checkpoint_folder.
    config_dict = OmegaConf.to_container(config, resolve=True, throw_on_missing=True)

    args = argparse.Namespace(
        model=config_dict.get("model"),
        prompt=config_dict.get("prompt"),
        prompt_verb=config_dict.get("prompt_verb"),
        prompt_items=config_dict.get("prompt_items"),
        negative_prompt=config_dict.get("negative_prompt"),
        output_dir=config_dict.get("output_dir", "./outputs/inference"),
        batch_size=config_dict.get("batch_size", 1),
        width=config_dict.get("width", 384),
        height=config_dict.get("height", 384),
        num_frames=config_dict.get("num_frames", 16),
        num_steps=config_dict.get("num_steps", 30),
        guidance_scale=config_dict.get("guidance_scale", 12),
        fps=config_dict.get("fps", 8),
        device=config_dict.get("device", "cuda"),
        xformers=config_dict.get("xformers", False),
        sdp=config_dict.get("sdp", False),
        checkpoint_folder=config_dict.get("checkpoint_folder"),
        lora_rank=config_dict.get("lora_rank", 32),
        lora_scale=config_dict.get("lora_scale", 1.0),
        seed=config_dict.get("seed"),
        noise_prior=config_dict.get("noise_prior", 0.2),
        checkpoint_index=config_dict.get("checkpoint_index"),
        repeat_num=config_dict.get("repeat_num", 1),
        motion=config_dict.get("motion"),
        motions=config_dict.get("motions"),
        clip_similarity_temperature=config_dict.get("clip_similarity_temperature", 1.0),
        clip_top_k=config_dict.get("clip_top_k", 0),
        # CLIP backend settings (hf or openclip). See train/utils/clip_similarity.py for details
        clip_backend=config_dict.get("clip_backend", "hf"),
        clip_model_name=config_dict.get("clip_model_name"),
        clip_pretrained=config_dict.get("clip_pretrained"),
        seeds=config_dict.get("seeds"),
        disable_comet=config_dict.get("disable_comet", False),
        disable_validation=config_dict.get("disable_validation", False),
        validation_device=config_dict.get("validation_device", "cuda"),
        evaluation_metrics=config_dict.get("evaluation_metrics"),
        apply_spatial_lora=config_dict.get("apply_spatial_lora", False),
        spatial_lora_scale=config_dict.get("spatial_lora_scale", 1.0),
        t2v_compbench_action_binding=config_dict.get("t2v_compbench_action_binding"),
    )


    # Validate required arguments
    if args.model is None:
        parser.error("--model is required (either via config or command line)")
    if args.prompt is None and args.prompt_items is None:
        parser.error("--prompt or prompt_items is required via config")
    no_lora_baseline = args.checkpoint_folder in (None, "", "none", "None", "null", "Null")
    if args.checkpoint_index is None:
        args.checkpoint_index = 0

    # =========================================
    # ====== validate and prepare inputs ======
    # =========================================
    if no_lora_baseline:
        train_suffix = "zeroscope_base"
    else:
        # Extract train folder name and create output directory structure
        checkpoint_folder_name = os.path.basename(args.checkpoint_folder)
        if checkpoint_folder_name.startswith("train_"):
            train_suffix = checkpoint_folder_name[6:]  # Remove 'train_' prefix
        else:
            train_suffix = checkpoint_folder_name

    # Create output directory: output_dir/train_suffix_index/
    specific_output_dir = os.path.join(
        args.output_dir, f"{train_suffix}_{args.checkpoint_index}"
    )
    # Add inference timestamp subdirectory to avoid overwrite
    infer_ts = datetime.datetime.now().strftime("%Y-%m-%dT%H-%M-%S")
    specific_output_dir = os.path.join(specific_output_dir, f"infer_{infer_ts}")
    os.makedirs(specific_output_dir, exist_ok=True)

    out_name = specific_output_dir

    # =========================================
    # ============= sample videos =============
    # =========================================

    verb_mapping = None
    if not no_lora_baseline:
        verb_mapping = load_verb_mapping(args.checkpoint_folder, args.checkpoint_index)

    # Determine LoRA path and validate motion argument
    if no_lora_baseline:
        if args.motion or args.motions:
            raise ValueError("motion/motions cannot be used for no-LoRA baseline inference.")
        lora_path = ""
        print("Running ZeroScope baseline without LoRA checkpoint.")
    elif verb_mapping and verb_mapping.get("dataset_type") == "motion":
        # For motion dataset:
        # - If --motion is specified, use only that motion's LoRA
        # - If --motion is not specified, use CLIP similarity to weight all LoRAs based on prompt
        if args.motion and args.motion not in verb_mapping.get(
            "temporal_lora_mapping", {}
        ):
            raise ValueError(
                f"Motion '{args.motion}' not found. Available motions: "
                + str(list(verb_mapping.get("temporal_lora_mapping", {}).keys()))
            )

        # Use standard temporal path (will be modified in initialize_pipeline)
        lora_path = (
            f"{args.checkpoint_folder}/checkpoint-{args.checkpoint_index}/temporal/lora"
        )

        if args.motion:
            print(f"Using single motion LoRA: {args.motion}")
        else:
            print("Using CLIP similarity weighting for all LoRAs based on prompt")
    else:
        # For regular dataset, motion argument should not be specified
        if args.motion:
            raise ValueError(
                "Motion argument specified but this is not a motion dataset. Remove --motion argument."
            )

        # For regular dataset, use standard temporal LoRA
        lora_path = (
            f"{args.checkpoint_folder}/checkpoint-{args.checkpoint_index}/temporal/lora"
        )
        check_single_temporal_lora(lora_path, args.checkpoint_folder, args.checkpoint_index)

    # Determine spatial LoRA path if apply_spatial_lora is enabled
    spatial_lora_path = ""
    if args.apply_spatial_lora and not no_lora_baseline:
        spatial_lora_path = (
            f"{args.checkpoint_folder}/checkpoint-{args.checkpoint_index}/spatial/lora"
        )
        if not os.path.exists(spatial_lora_path):
            print(f"[WARN] Spatial LoRA path not found: {spatial_lora_path}")
            spatial_lora_path = ""

    latents_folder = "" if no_lora_baseline else f"{args.checkpoint_folder}/cached_latents"
    if lora_path:
        assert os.path.exists(lora_path)
    train_name = "zeroscope_base" if no_lora_baseline else args.checkpoint_folder.split("/")[-1]


    seeds_list = None
    if args.seeds:
        try:
            raw_seeds = args.seeds

            # Accept OmegaConf ListConfig, plain lists/tuples, or JSON strings
            if isinstance(raw_seeds, ListConfig):
                raw_seeds = list(raw_seeds)

            if isinstance(raw_seeds, (list, tuple)):
                seeds_list = [int(s) for s in raw_seeds]
            elif isinstance(raw_seeds, str):
                seeds_list = json.loads(raw_seeds)
                if not isinstance(seeds_list, list):
                    raise ValueError
                seeds_list = [int(s) for s in seeds_list]
            else:
                raise TypeError(f"Unsupported seeds type: {type(raw_seeds)}")
        except Exception as e:
            raise ValueError(
                f"Invalid --seeds format (expected list of ints or JSON list), got: {args.seeds}"
            ) from e

    # Choose cached latents deterministically if seed(s) provided (only needed when noise_prior > 0)
    latents_path = None
    if args.noise_prior and args.noise_prior > 0:
        latents_files = sorted(os.listdir(latents_folder)) if os.path.exists(latents_folder) else []
        if not latents_files:
            print(f"[WARN] No cached latents found in {latents_folder}, noise_prior will be ignored")
        else:
            def _pick_latents_path(seed_value: Optional[int]):
                if seed_value is None:
                    return os.path.join(latents_folder, random.choice(latents_files))
                rng = random.Random(int(seed_value))
                idx = rng.randrange(len(latents_files))
                return os.path.join(latents_folder, latents_files[idx])

            base_seed_for_latents = (
                seeds_list[0] if seeds_list else args.seed if args.seed is not None else None
            )
            latents_path = _pick_latents_path(base_seed_for_latents)

    inference(
        model=args.model,
        prompt=args.prompt,
        prompt_verb=args.prompt_verb,
        prompt_items=args.prompt_items,
        negative_prompt=args.negative_prompt,
        batch_size=args.batch_size,
        width=args.width,
        height=args.height,
        num_frames=args.num_frames,
        num_steps=args.num_steps,
        guidance_scale=args.guidance_scale,
        device=args.device,
        xformers=args.xformers,
        sdp=args.sdp,
        lora_path=lora_path,
        lora_rank=args.lora_rank,
        lora_scale=args.lora_scale,
        seed=args.seed,
        latents_path=latents_path,
        noise_prior=args.noise_prior,
        repeat_num=args.repeat_num,
        ckpt_idx=args.checkpoint_index,
        train_name=train_name,
        verb_mapping=verb_mapping,
        motion=args.motion,
        motions=args.motions,
        out_name=out_name,
        fps=args.fps,
        clip_similarity_temperature=args.clip_similarity_temperature,
        disable_comet=args.disable_comet,
        disable_validation=args.disable_validation,
        validation_device=args.validation_device,
        evaluation_metrics=args.evaluation_metrics,
        clip_top_k=args.clip_top_k,
        apply_spatial_lora=args.apply_spatial_lora,
        spatial_lora_path=spatial_lora_path,
        spatial_lora_scale=args.spatial_lora_scale,
        seeds=seeds_list,
        # CLIP backend settings (hf or openclip)
        clip_backend=args.clip_backend,
        clip_model_name=args.clip_model_name,
        clip_pretrained=args.clip_pretrained,
        t2v_compbench_action_binding=args.t2v_compbench_action_binding,
    )
