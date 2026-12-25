# Standard library imports
import csv
import gc
import json
import os
import subprocess
import sys
from pathlib import Path

# Third-party library imports
import torch
from accelerate.logging import get_logger
from diffusers import DDIMScheduler, TextToVideoSDPipeline

# First-party imports
from train.utils.lora import extract_lora_child_module
from train.utils.model_utils import unet_and_text_g_c
from train.utils.validation_utils import export_to_video
from train.utils.clip_similarity import ClipSimilarityCalculator
from common.action_binding_questions import write_questions

logger = get_logger(__name__, log_level="INFO")

# Add parent directory to path for imports
parent_dir = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

# Import awesome-diffusion-v2v evaluator path
awesome_v2v_path = os.path.join(parent_dir, "awesome-diffusion-v2v")
if awesome_v2v_path not in sys.path:
    sys.path.insert(0, awesome_v2v_path)


def run_v2v_eval_subprocess(
    edit_video: Path, edit_prompt: str, metrics: list, eval_device: str = "cuda"
):
    """
    Run the v2vbench evaluation in a subprocess and fully release GPU memory on exit.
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
import sys, json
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
# Convert to scalar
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


def run_t2v_compbench_action_binding_subprocess(
    *,
    video_path: Path,
    output_path: Path,
    output_grid_path: Path,
    model_name: str,
    cuda_visible_devices: str | None = None,
    t2v_python: Path | None = None,
    compbench_root: Path | None = None,
    read_prompt_file: Path | None = None,
    model_path: str = "liuhaotian/llava-v1.5-13b",
    temperature: float = 0.1,
    seed: int = 0,
):
    """Run T2V-CompBench action binding without importing its dependencies here."""
    repo_root = Path(parent_dir)
    command = [
        sys.executable,
        str(repo_root / "eval" / "t2v_compbench_action_binding.py"),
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
        cwd=repo_root,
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


class ValidationRunner:
    """Handles validation sampling and similarity weight computation"""

    def __init__(
        self,
        accelerator,
        unet,
        text_encoder,
        vae,
        noise_scheduler,
        pretrained_model_path: str,
        output_dir: str,
        validation_data,
        train_data,
        is_motion_dataset: bool,
        verb_dictionary,
        target_verb,
        similarity_weights,
        spatial_lora_per_motion_class: bool,
        clip_similarity_temperature: float,
        clip_top_k: int,
        gradient_checkpointing: bool,
        text_encoder_gradient_checkpointing: bool,
        checkpointing_steps: int,
        comet_logger,
        evaluation_metrics: list,
        # CLIP backend settings (hf or openclip). See train/utils/clip_similarity.py for details
        clip_backend: str = "hf",
        clip_model_name: str = None,
        clip_pretrained: str = None,
    ):
        self.accelerator = accelerator
        self.unet = unet
        self.text_encoder = text_encoder
        self.vae = vae
        self.noise_scheduler = noise_scheduler
        self.pretrained_model_path = pretrained_model_path
        self.output_dir = output_dir
        self.validation_data = validation_data
        self.train_data = train_data
        self.is_motion_dataset = is_motion_dataset
        self.verb_dictionary = verb_dictionary
        self.target_verb = target_verb
        self.similarity_weights = similarity_weights
        self.spatial_lora_per_motion_class = spatial_lora_per_motion_class
        self.clip_similarity_temperature = clip_similarity_temperature
        self.clip_top_k = clip_top_k
        self.gradient_checkpointing = gradient_checkpointing
        self.text_encoder_gradient_checkpointing = text_encoder_gradient_checkpointing
        self.checkpointing_steps = checkpointing_steps
        self.comet_logger = comet_logger
        self.evaluation_metrics = evaluation_metrics
        # CLIP backend settings (hf or openclip)
        self.clip_backend = clip_backend
        self.clip_model_name = clip_model_name
        self.clip_pretrained = clip_pretrained
        self._clip_calculator = None

    def _match_target_verb_from_prompt(self, prompt):
        if not self.target_verb:
            return None

        normalized_prompt = str(prompt).casefold().replace("_", " ")
        target_verbs = list(self.target_verb) if hasattr(self.target_verb, "__iter__") else []
        for target in sorted(target_verbs, key=lambda value: len(str(value)), reverse=True):
            normalized_target = str(target).casefold().replace("_", " ")
            if normalized_target and normalized_target in normalized_prompt:
                return target

        return None

    def precompute_similarity_weights(self):
        """
        Precompute the similarity target_verb -> verb_dictionary
        Returns:
            dict: {target_verb: {verb: weight, ...}, ...}
        """
        # Convert ListConfig to regular Python list if needed
        verb_dictionary = (
            list(self.verb_dictionary)
            if hasattr(self.verb_dictionary, "__iter__")
            else self.verb_dictionary
        )
        target_verb = (
            list(self.target_verb)
            if hasattr(self.target_verb, "__iter__")
            else self.target_verb
        )

        # If target_verb is empty, return empty dict
        if not target_verb:
            logger.info(
                "No target_verbs provided, skipping similarity weight computation"
            )
            return {}

        logger.info("Precomputing similarity weights for target_verbs...")
        logger.info(
            f"Using CLIP similarity temperature: {self.clip_similarity_temperature}"
        )

        # Initialize the CLIP similarity calculator (backend can be specified from the config)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        clip_calculator = ClipSimilarityCalculator(
            device=device,
            backend=self.clip_backend,
            model_name=self.clip_model_name,
            pretrained=self.clip_pretrained,
        )

        # Compute the similarity for each target_verb
        similarity_weights = {}
        for target in target_verb:
            # The action name as text, as at generation time: high_jump -> high jump.
            weights = clip_calculator.calculate_similarities(
                " ".join(target.replace("_", " ").split()),
                [" ".join(verb.replace("_", " ").split()) for verb in verb_dictionary],
                temperature=self.clip_similarity_temperature,
            )
            # Apply top-k filtering if configured
            if self.clip_top_k and self.clip_top_k > 0:
                weights = dict(
                    sorted(weights.items(), key=lambda x: x[1], reverse=True)[
                        : self.clip_top_k
                    ]
                )
            similarity_weights[target] = weights
            # Sort weights by value in descending order
            sorted_weights = sorted(weights.items(), key=lambda x: x[1], reverse=True)
            weights_str = ", ".join(
                [f"{verb}: {weight:.4f}" for verb, weight in sorted_weights]
            )
            logger.info(
                f"Computed similarity weights for '{target}' (sorted): {weights_str}"
            )

        # Save the similarity mapping as JSON
        similarity_mapping_path = os.path.join(
            self.output_dir, "similarity_weights.json"
        )
        # Convert weights to JSON-serializable format
        json_weights = {
            k: {vk: float(vv) for vk, vv in v.items()}
            for k, v in similarity_weights.items()
        }
        with open(similarity_mapping_path, "w") as f:
            json.dump(json_weights, f, indent=2)

        logger.info(f"Saved similarity weights to {similarity_mapping_path}")

        # Log similarity weights to Comet as a table
        self.comet_logger.log_similarity_weights(
            similarity_weights, verb_dictionary, target_verb
        )

        return similarity_weights

    def calculate_clip_similarity_weights(self, prompt_text):
        """
        Calculate CLIP similarity weights between prompt and verb_dictionary

        Args:
            prompt_text: The prompt text to compare with verb_dictionary

        Returns:
            dict: {verb: weight, ...} or None if calculation fails
        """
        try:
            # Convert to list if needed
            verb_dictionary = (
                list(self.verb_dictionary)
                if hasattr(self.verb_dictionary, "__iter__")
                else self.verb_dictionary
            )

            # Initialize CLIP calculator if not already done
            if self._clip_calculator is None:
                device = "cuda" if torch.cuda.is_available() else "cpu"
                self._clip_calculator = ClipSimilarityCalculator(
                    device=device,
                    backend=self.clip_backend,
                    model_name=self.clip_model_name,
                    pretrained=self.clip_pretrained,
                )

            # Calculate similarities
            weights = self._clip_calculator.calculate_similarities(
                prompt_text,
                verb_dictionary,
                temperature=self.clip_similarity_temperature,
            )

            # Apply top-k filtering if configured
            if self.clip_top_k and self.clip_top_k > 0:
                weights = dict(
                    sorted(weights.items(), key=lambda x: x[1], reverse=True)[
                        : self.clip_top_k
                    ]
                )

            return weights

        except Exception as e:
            logger.warning(
                f"Failed to calculate CLIP similarity for prompt '{prompt_text}': {e}"
            )
            return None

    def _get_config_value(self, item, *names, default=None):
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

    def _t2v_config_value(self, config, name, default=None):
        if config is None:
            return default
        if isinstance(config, bool):
            return default
        return self._get_config_value(config, name, default=default)

    def _is_t2v_action_binding_enabled(self) -> bool:
        config = getattr(self.validation_data, "t2v_compbench_action_binding", None)
        if isinstance(config, bool):
            return config
        return bool(self._t2v_config_value(config, "enabled", default=False))

    def _prepare_t2v_validation_video_dir(self, global_step, video_paths):
        video_dir = (
            Path(self.output_dir)
            / "t2v_compbench"
            / "validation_videos"
            / f"step_{global_step}"
        )
        video_dir.mkdir(parents=True, exist_ok=True)
        for video_path in video_paths:
            link_path = video_dir / video_path.name
            if link_path.exists() or link_path.is_symlink():
                continue
            link_path.symlink_to(video_path.resolve())
        return video_dir

    def _read_t2v_action_binding_score(self, csv_path):
        if not csv_path.exists():
            logger.warning(f"T2V-CompBench score CSV not found: {csv_path}")
            return None

        scores = []
        with csv_path.open(newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            if reader.fieldnames is None or "Score" not in reader.fieldnames:
                logger.warning(f"T2V-CompBench CSV has no Score column: {csv_path}")
                return None
            for row in reader:
                value = row.get("Score")
                if value in (None, ""):
                    continue
                try:
                    scores.append(float(value))
                except ValueError:
                    logger.warning(
                        f"Skipping non-numeric T2V-CompBench Score value: {value}"
                    )

        if not scores:
            logger.warning(f"T2V-CompBench CSV has no numeric Score values: {csv_path}")
            return None
        return sum(scores) / len(scores)

    def _read_t2v_action_binding_scores_by_category(
        self, csv_path, video_mapping_path, video_categories
    ):
        if not csv_path.exists() or not video_mapping_path.exists():
            return {}

        with video_mapping_path.open() as mapping_file:
            video_mapping = json.load(mapping_file)
        grid_to_video = {
            item.get("index"): item.get("original_name") for item in video_mapping
        }

        category_scores = {}
        with csv_path.open(newline="") as csvfile:
            reader = csv.DictReader(csvfile)
            if reader.fieldnames is None or "name" not in reader.fieldnames:
                return {}
            if "Score" not in reader.fieldnames:
                return {}

            for row in reader:
                video_stem = grid_to_video.get(row.get("name"))
                category = video_categories.get(video_stem)
                value = row.get("Score")
                if category is None or value in (None, ""):
                    continue
                try:
                    score = float(value)
                except ValueError:
                    continue
                category_scores.setdefault(category, []).append(score)

        return {
            category: sum(scores) / len(scores)
            for category, scores in category_scores.items()
            if scores
        }

    def _log_t2v_action_binding_to_comet(
        self, global_step, csv_path, video_mapping_path=None, video_categories=None
    ):
        from zsac_common.metrics import normalize_action_binding_score

        # Comet gets the paper's 0-1 scale; the score CSV keeps the raw 1-4 values.
        score = normalize_action_binding_score(self._read_t2v_action_binding_score(csv_path))
        if score is None:
            self.comet_logger.log_metrics(
                {
                    "validation/t2v_compbench_action_binding_status": 0.0,
                    "validation/action-bind_status": 0.0,
                },
                global_step,
            )
            self._flush_comet()
            return False

        metrics = {
            "validation/t2v_compbench_action_binding": score,
            "validation/t2v_compbench_action_binding_status": 1.0,
            "validation/action-bind": score,
            "validation/action-bind_status": 1.0,
        }
        if video_mapping_path is not None and video_categories:
            category_scores = self._read_t2v_action_binding_scores_by_category(
                csv_path, video_mapping_path, video_categories
            )
            for category, category_score in category_scores.items():
                category_score = normalize_action_binding_score(category_score)
                metrics[f"validation/{category}/t2v_compbench_action_binding"] = (
                    category_score
                )
                metrics[f"validation/{category}/action-bind"] = category_score
                metrics[
                    f"validation/{category}/t2v_compbench_action_binding_status"
                ] = 1.0
                metrics[f"validation/{category}/action-bind_status"] = 1.0

        self.comet_logger.log_metrics(
            metrics,
            global_step,
        )
        self._flush_comet()
        logger.info(
            "Logged T2V-CompBench action binding score to Comet: "
            f"{score:.4f}"
        )
        return True

    def _log_t2v_action_binding_failure_to_comet(self, global_step, output_path, error):
        output_path.mkdir(parents=True, exist_ok=True)
        error_path = output_path / "t2v_compbench_action_binding_error.txt"
        error_path.write_text(str(error), encoding="utf-8")
        self.comet_logger.log_metrics(
            {
                "validation/t2v_compbench_action_binding_status": 0.0,
                "validation/action-bind_status": 0.0,
            },
            global_step,
        )
        self._flush_comet()

    def _flush_comet(self):
        if self.comet_logger.disabled:
            return
        try:
            self.comet_logger.experiment.flush()
        except Exception as e:
            logger.warning(f"Failed to flush Comet experiment: {e}")

    def _run_t2v_action_binding_for_validation(
        self, global_step, video_paths, video_categories=None, video_questions=None
    ):
        if not self._is_t2v_action_binding_enabled():
            return
        if not video_paths:
            logger.warning("T2V-CompBench action binding skipped: no validation videos")
            return

        config = getattr(self.validation_data, "t2v_compbench_action_binding", None)
        video_dir = self._prepare_t2v_validation_video_dir(global_step, video_paths)
        output_base = Path(self.output_dir) / "t2v_compbench"
        output_path = Path(
            self._t2v_config_value(
                config,
                "output_path",
                default=output_base / "action_binding" / f"step_{global_step}",
            )
        )
        output_grid_path = Path(
            self._t2v_config_value(
                config,
                "output_grid_path",
                default=output_base / "grid" / f"step_{global_step}",
            )
        )
        model_name = str(
            self._t2v_config_value(
                config,
                "model_name",
                default=f"zeroscope_validation_step_{global_step}",
            )
        )
        cuda_visible_devices = self._t2v_config_value(
            config, "cuda_visible_devices", default=None
        )
        t2v_python = self._t2v_config_value(config, "t2v_python", default=None)
        compbench_root = self._t2v_config_value(config, "compbench_root", default=None)
        read_prompt_file = self._t2v_config_value(
            config, "read_prompt_file", default=None
        )
        model_path = str(
            self._t2v_config_value(
                config, "model_path", default="liuhaotian/llava-v1.5-13b"
            )
        )
        temperature = float(self._t2v_config_value(config, "temperature", default=0.1))
        seed = int(self._t2v_config_value(config, "seed", default=0))

        try:
            # Questions come from the validation prompts unless a file is given.
            if read_prompt_file is None:
                read_prompt_file = write_questions(
                    video_questions or [],
                    output_base / "action_binding_questions" / f"step_{global_step}.json",
                )

            logger.info(
                "Running T2V-CompBench action binding for validation "
                f"step={global_step} videos={len(video_paths)}"
            )
            run_t2v_compbench_action_binding_subprocess(
                video_path=video_dir,
                output_path=output_path,
                output_grid_path=output_grid_path,
                model_name=model_name,
                cuda_visible_devices=str(cuda_visible_devices)
                if cuda_visible_devices is not None
                else None,
                t2v_python=Path(t2v_python) if t2v_python else None,
                compbench_root=Path(compbench_root) if compbench_root else None,
                read_prompt_file=Path(read_prompt_file) if read_prompt_file else None,
                model_path=model_path,
                temperature=temperature,
                seed=seed,
            )
            score_csv_path = output_path / f"{model_name}_action_binding_score.csv"
            video_mapping_path = output_grid_path / model_name / "video_mapping.json"
            self._log_t2v_action_binding_to_comet(
                global_step,
                score_csv_path,
                video_mapping_path=video_mapping_path,
                video_categories=video_categories or {},
            )
            logger.info(
                "T2V-CompBench action binding finished. "
                f"CSV output directory: {output_path}"
            )
        except Exception as e:
            self._log_t2v_action_binding_failure_to_comet(global_step, output_path, e)
            logger.warning(f"Failed to run T2V-CompBench action binding: {e}")
            import traceback

            logger.warning(traceback.format_exc())

    def _make_validation_verb_info(self, generation_prompt, target_action=None):
        verb_dictionary = list(self.verb_dictionary) if self.verb_dictionary else []
        target_verbs = list(self.target_verb) if self.target_verb else []

        if target_action in verb_dictionary:
            return {
                "verb": target_action,
                "verb_type": "verb_dictionary",
                "verb_index": verb_dictionary.index(target_action),
                "expanded_prompt": generation_prompt,
                "target_action": target_action,
            }

        if target_action in target_verbs:
            matched_target = target_action
        else:
            matched_target = self._match_target_verb_from_prompt(generation_prompt)

        if matched_target is not None:
            return {
                "verb": matched_target,
                "verb_type": "target_verb",
                "verb_index": None,
                "expanded_prompt": generation_prompt,
                "target_action": target_action or matched_target,
            }

        return {
            "verb": target_action or generation_prompt,
            "verb_type": "other",
            "verb_index": None,
            "expanded_prompt": generation_prompt,
            "target_action": target_action,
        }

    def _expand_validation_prompt_entries(self, prompt_entries):
        expanded_data_list = []
        for entry in prompt_entries:
            if isinstance(entry, str):
                prompt = entry
                if "???" in prompt:
                    for verb_idx, verb in enumerate(self.verb_dictionary):
                        expanded_prompt = prompt.replace("???", f"{verb}")
                        verb_info = {
                            "verb": verb,
                            "verb_type": "verb_dictionary",
                            "verb_index": verb_idx,
                            "expanded_prompt": expanded_prompt,
                            "target_action": verb,
                        }
                        expanded_data_list.append((expanded_prompt, verb_info))
                    if self.target_verb:
                        for target in self.target_verb:
                            expanded_prompt = prompt.replace("???", f"doing {target}")
                            verb_info = self._make_validation_verb_info(
                                expanded_prompt, target_action=target
                            )
                            expanded_data_list.append((expanded_prompt, verb_info))
                else:
                    verb_info = self._make_validation_verb_info(prompt)
                    expanded_data_list.append((prompt, verb_info))
                continue

            generation_prompt = self._get_config_value(
                entry, "generation_prompt", "prompt"
            )
            target_action = self._get_config_value(
                entry, "target_action", "action", "prompt_verb", "motion"
            )

            if not generation_prompt:
                if not target_action:
                    logger.warning(
                        "Skipping validation prompt item without generation_prompt or target_action: %s",
                        entry,
                    )
                    continue
                generation_prompt = f"A man is doing {target_action} in the stadium."

            generation_prompt = str(generation_prompt)
            if "???" in generation_prompt and target_action:
                generation_prompt = generation_prompt.replace(
                    "???", f"doing {target_action}"
                )

            verb_info = self._make_validation_verb_info(
                generation_prompt,
                target_action=target_action,
            )
            expanded_data_list.append((generation_prompt, verb_info))

        return expanded_data_list

    def _get_validation_category(self, verb_info):
        """Map validation verb metadata to a stable metric category."""
        verb_type = (verb_info or {}).get("verb_type")
        if verb_type == "verb_dictionary":
            return "basic_motion"
        if verb_type == "target_verb":
            return "composite_motion"
        return "zero_shot_motion"

    def set_lora_scales_for_validation(self, spatial_loras, temporal_loras, verb_info):
        """
        Set LoRA scales for validation based on prompt expansion and verb information

        Args:
            spatial_loras: List of spatial LoRA modules
            temporal_loras: List of temporal LoRA modules
            verb_info: Dictionary containing verb information with keys:
                - 'verb': str - The verb or prompt text
                - 'verb_type': str - One of 'verb_dictionary', 'target_verb', or 'other'
                - 'verb_index': int or None - Index in verb_dictionary (None for target_verb/other)
                - 'expanded_prompt': str - The fully expanded prompt text
        """
        weights_info = {}
        # Reset all LoRAs
        for lora_i in spatial_loras:
            lora_i.scale = 0.0
        for lora_i in temporal_loras:
            lora_i.scale = 0.0

        # Set temporal LoRAs based on verb type (for motion dataset)
        if self.is_motion_dataset and verb_info["verb_type"] == "verb_dictionary":
            # verb_dictionary - use only the specific verb's temporal LoRA (scale=1.0)
            verb_index = verb_info["verb_index"]
            verb_name = verb_info["verb"]
            temporal_lora_num = len(self.verb_dictionary)
            for lora_idx in range(0, len(temporal_loras), temporal_lora_num):
                if lora_idx + verb_index < len(temporal_loras):
                    temporal_loras[lora_idx + verb_index].scale = 1.0
            weights_info = {verb_name: 1.0}
            logger.info(
                f"Validation: Using temporal LoRA for verb_dictionary '{verb_name}' (index {verb_index}, scale=1.0)"
            )

        elif self.is_motion_dataset and (
            verb_info["verb_type"] == "target_verb" or verb_info["verb_type"] == "other"
        ):
            # target_verb uses the precomputed training weights;
            # other prompts use the CLIP similarity of the prompt text.
            prompt_text = verb_info["expanded_prompt"]
            target_name = verb_info["verb"]
            if (
                verb_info["verb_type"] == "target_verb"
                and self.similarity_weights is not None
                and target_name in self.similarity_weights
            ):
                weights = self.similarity_weights[target_name]
                logger.info(
                    f"Validation: Using precomputed target_verb weights for '{target_name}'"
                )
            else:
                weights = self.calculate_clip_similarity_weights(prompt_text)

            if weights:
                weights_info = weights
                temporal_lora_num = len(self.verb_dictionary)
                total_weight = 0.0
                for verb_idx, verb in enumerate(self.verb_dictionary):
                    if verb in weights:
                        weight = weights[verb]
                        total_weight += weight
                        for lora_idx in range(
                            0, len(temporal_loras), temporal_lora_num
                        ):
                            if lora_idx + verb_idx < len(temporal_loras):
                                temporal_loras[lora_idx + verb_idx].scale = weight

                # Log the weights for debugging
                weight_summary = ", ".join(
                    [
                        f"{verb}: {weights.get(verb, 0.0):.3f}"
                        for verb in self.verb_dictionary
                        if verb in weights
                    ]
                )
                logger.info(
                    f"Validation: Using CLIP similarity-weighted temporal LoRAs for {verb_info['verb_type']} '{verb_info['verb']}' "
                    f"(prompt: '{prompt_text}', weights: {weight_summary}, total: {total_weight:.3f})"
                )
            else:
                logger.warning(
                    f"Validation: Failed to calculate CLIP similarity for target_verb '{verb_info['verb']}', "
                    "using equal weights for all temporal LoRAs"
                )
                temporal_scale = (
                    1.0 / len(self.verb_dictionary)
                    if len(self.verb_dictionary) > 0
                    else 1.0
                )
                for lora_i in temporal_loras:
                    lora_i.scale = temporal_scale
                weights_info = (
                    {verb: temporal_scale for verb in self.verb_dictionary}
                    if len(self.verb_dictionary) > 0
                    else {}
                )

        elif self.is_motion_dataset:
            # Fallback: use all temporal LoRAs combined with equal weights
            temporal_scale = (
                1.0 / len(self.verb_dictionary)
                if len(self.verb_dictionary) > 0
                else 1.0
            )
            for lora_i in temporal_loras:
                lora_i.scale = temporal_scale
            weights_info = (
                {verb: temporal_scale for verb in self.verb_dictionary}
                if len(self.verb_dictionary) > 0
                else {}
            )
            logger.info(
                f"Validation: Fallback - using all temporal LoRAs with equal weights (scale={temporal_scale:.3f})"
            )

        # Set spatial LoRAs to match inference behavior
        if self.spatial_lora_per_motion_class and self.is_motion_dataset:
            # per_motion_class: mirror temporal LoRA selection
            # all_classes = verb_dictionary + target_verb (same order as lora_training.py)
            all_classes = list(self.verb_dictionary) if self.verb_dictionary else []
            if self.target_verb:
                all_classes.extend(self.target_verb)
            spatial_lora_num = len(all_classes) if all_classes else 1

            if verb_info["verb_type"] == "verb_dictionary":
                # Activate only the matching class's spatial LoRA
                verb_index = verb_info["verb_index"]
                for lora_idx in range(0, len(spatial_loras), spatial_lora_num):
                    if lora_idx + verb_index < len(spatial_loras):
                        spatial_loras[lora_idx + verb_index].scale = self.validation_data.spatial_scale
            elif weights_info:
                # target_verb/other: weight verb_dictionary's spatial LoRAs by CLIP similarity
                for verb_idx, verb in enumerate(self.verb_dictionary):
                    if verb in weights_info:
                        weight = weights_info[verb]
                        for lora_idx in range(0, len(spatial_loras), spatial_lora_num):
                            if lora_idx + verb_idx < len(spatial_loras):
                                spatial_loras[lora_idx + verb_idx].scale = self.validation_data.spatial_scale * weight
            else:
                # fallback: equal weights over verb_dictionary spatial LoRAs
                if len(self.verb_dictionary) > 0:
                    equal_scale = self.validation_data.spatial_scale / len(self.verb_dictionary)
                    for verb_idx in range(len(self.verb_dictionary)):
                        for lora_idx in range(0, len(spatial_loras), spatial_lora_num):
                            if lora_idx + verb_idx < len(spatial_loras):
                                spatial_loras[lora_idx + verb_idx].scale = equal_scale
        else:
            # per_video or single spatial LoRA: all at spatial_scale
            for lora_i in spatial_loras:
                lora_i.scale = self.validation_data.spatial_scale

        return weights_info

    def run_validation(self, global_step, batch, text_prompt):
        """Run validation sampling"""
        if self.accelerator.is_main_process:
            # Set validation seed if specified
            if (
                hasattr(self.validation_data, "seed")
                and self.validation_data.seed is not None
            ):
                torch.manual_seed(self.validation_data.seed)
                logger.info(f"Using validation seed: {self.validation_data.seed}")

            with self.accelerator.autocast():
                self.unet.eval()
                self.text_encoder.eval()
                unet_and_text_g_c(self.unet, self.text_encoder, False, False)

                # Setup noise
                if self.validation_data.noise_prior > 0:
                    preset_noise = (self.validation_data.noise_prior) ** 0.5 * batch[
                        "inversion_noise"
                    ] + (
                        1 - self.validation_data.noise_prior
                    ) ** 0.5 * torch.randn_like(batch["inversion_noise"])
                else:
                    preset_noise = None

                # Create pipeline
                pipeline: TextToVideoSDPipeline = TextToVideoSDPipeline.from_pretrained(
                    self.pretrained_model_path,
                    text_encoder=self.text_encoder,
                    vae=self.vae,
                    unet=self.unet,
                )

                # Setup scheduler
                diffusion_scheduler = DDIMScheduler.from_config(
                    pipeline.scheduler.config
                )
                pipeline.scheduler = diffusion_scheduler

                # Generate samples
                configured_prompts = getattr(self.validation_data, "prompt", [])
                prompt_list = (
                    text_prompt
                    if len(configured_prompts) <= 0
                    else configured_prompts
                )

                # Extract LoRA modules once
                spatial_loras = extract_lora_child_module(
                    self.unet, target_replace_module=["Transformer2DModel"]
                )
                temporal_loras = (
                    extract_lora_child_module(
                        self.unet, target_replace_module=["TransformerTemporalModel"]
                    )
                    if self.is_motion_dataset
                    else []
                )

                prompt_items = getattr(self.validation_data, "prompt_items", None)
                if prompt_items:
                    prompt_entries = prompt_items
                else:
                    prompt_entries = prompt_list
                if isinstance(prompt_entries, str):
                    prompt_entries = [prompt_entries]

                # For motion dataset, expand prompts with ??? patterns and create verb_info.
                # Dict prompt_items may provide target_action and generation_prompt.
                if self.is_motion_dataset:
                    expanded_data_list = self._expand_validation_prompt_entries(
                        prompt_entries
                    )
                    logger.info(
                        f"Expanded prompts to {len(expanded_data_list)} variations for motion dataset"
                    )
                else:
                    # For regular dataset, just use prompt strings as-is.
                    expanded_data_list = []
                    for entry in prompt_entries:
                        if isinstance(entry, str):
                            expanded_data_list.append((entry, None))
                        else:
                            prompt = self._get_config_value(
                                entry, "generation_prompt", "prompt"
                            )
                            if prompt:
                                expanded_data_list.append((str(prompt), None))

                generated_validation_videos = []
                generated_validation_video_categories = {}
                # (video file stem, prompt) of each video, for the action-binding questions
                generated_validation_questions = []

                # Store metrics for calculating average (dictionaries for each metric)
                all_metrics_scores = {metric: [] for metric in self.evaluation_metrics}
                category_metrics_scores = {
                    category: {metric: [] for metric in self.evaluation_metrics}
                    for category in (
                        "basic_motion",
                        "composite_motion",
                        "zero_shot_motion",
                    )
                }
                eval_device = "cuda" if torch.cuda.is_available() else "cpu"
                logger.info(
                    f"Validation metrics will run per-video in subprocess (device={eval_device})"
                )

                for video_idx, (prompt, verb_info) in enumerate(expanded_data_list):
                    validation_category = self._get_validation_category(verb_info)
                    # Setup LoRA scales for this prompt
                    if self.is_motion_dataset:
                        # Use verb_info that was created during expansion
                        weights_info = self.set_lora_scales_for_validation(
                            spatial_loras, temporal_loras, verb_info
                        )
                    else:
                        # For regular dataset, use normal scaling
                        for lora_i in spatial_loras:
                            lora_i.scale = self.validation_data.spatial_scale
                        # No temporal LoRA for non-motion datasets
                        for lora_i in temporal_loras:
                            lora_i.scale = 1.0
                        weights_info = {}
                    save_filename = f"{global_step}_{prompt.replace('.', '').replace(' ', '_')[:100]}"
                    out_file = f"{self.output_dir}/samples/{save_filename}.mp4"

                    with torch.no_grad():
                        video_frames = pipeline(
                            prompt,
                            width=self.validation_data.width,
                            height=self.validation_data.height,
                            num_frames=self.validation_data.num_frames,
                            num_inference_steps=self.validation_data.num_inference_steps,
                            guidance_scale=self.validation_data.guidance_scale,
                            latents=preset_noise,
                        ).frames
                    export_to_video(
                        video_frames, out_file, self.train_data.get("fps", 8)
                    )
                    generated_validation_videos.append(Path(out_file))
                    generated_validation_questions.append((Path(out_file).stem, prompt))
                    generated_validation_video_categories[Path(out_file).stem] = (
                        validation_category
                    )
                    logger.info(f"Saved a new sample to {out_file}")

                    # Log video to Comet using the exported video file
                    self.comet_logger.log_video(
                        out_file,
                        save_filename,
                        global_step,
                        metadata={
                            "prompt": prompt,
                            "validation_category": validation_category,
                            "weights": dict(
                                sorted(
                                    (weights_info or {}).items(),
                                    key=lambda kv: kv[1],
                                    reverse=True,
                                )
                            ),
                        },
                    )

                    # Calculate evaluation metrics using awesome-diffusion-v2v (subprocess per video)
                    try:
                        results = run_v2v_eval_subprocess(
                            edit_video=Path(out_file),
                            edit_prompt=prompt,
                            metrics=self.evaluation_metrics,
                            eval_device=eval_device,
                        )

                        # Extract scores for each metric
                        metric_scores = {}
                        for metric in self.evaluation_metrics:
                            if metric in results:
                                # Results now stores scalar scores per metric
                                score = results[metric]
                                metric_scores[metric] = score
                                all_metrics_scores[metric].append(score)
                                category_metrics_scores[validation_category][
                                    metric
                                ].append(score)

                        # Print evaluation metrics
                        print(f"\nEvaluation Metrics for: {save_filename}")
                        print(f"Video Index: {video_idx}")
                        print(f"Validation Category: {validation_category}")
                        print(f"Prompt: {prompt}")
                        for metric, score in metric_scores.items():
                            print(f"{metric}: {score:.4f}")

                        # Log metrics to Comet with index to avoid overwriting
                        checkpoint_epoch = max(
                            0, (global_step // self.checkpointing_steps) - 1
                        )
                        unique_step = (
                            checkpoint_epoch * len(expanded_data_list) + video_idx
                        )
                        # Create metrics dict with validation prefix
                        comet_metrics = {
                            f"validation/{metric}": score
                            for metric, score in metric_scores.items()
                        }
                        comet_metrics.update(
                            {
                                f"validation/{validation_category}/{metric}": score
                                for metric, score in metric_scores.items()
                            }
                        )
                        self.comet_logger.log_metrics(comet_metrics, unique_step)

                    except Exception as e:
                        logger.warning(
                            f"Failed to calculate evaluation metrics for {out_file}: {e}"
                        )
                        import traceback

                        logger.warning(traceback.format_exc())

                # Calculate and log average metrics for this checkpoint
                avg_metrics = {}
                for metric in self.evaluation_metrics:
                    if all_metrics_scores[metric]:
                        avg_metrics[metric] = sum(all_metrics_scores[metric]) / len(
                            all_metrics_scores[metric]
                        )

                if avg_metrics:
                    # Print average metrics
                    print(f"\nAverage Evaluation Metrics (Checkpoint {global_step})")
                    print(
                        f"Number of videos: {len(all_metrics_scores[self.evaluation_metrics[0]])}"
                    )
                    for metric, avg_score in avg_metrics.items():
                        print(f"Average {metric}: {avg_score:.4f}")

                    # Log average metrics to Comet
                    comet_avg_metrics = {
                        f"validation/avg_{metric}": avg_score
                        for metric, avg_score in avg_metrics.items()
                    }
                    self.comet_logger.log_metrics(comet_avg_metrics, global_step)

                category_avg_metrics = {}
                for category, scores_by_metric in category_metrics_scores.items():
                    category_count = 0
                    for metric, scores in scores_by_metric.items():
                        if scores:
                            category_count = max(category_count, len(scores))
                            category_avg_metrics[
                                f"validation/{category}/avg_{metric}"
                            ] = sum(scores) / len(scores)
                    if category_count:
                        category_avg_metrics[
                            f"validation/{category}/num_videos"
                        ] = category_count

                if category_avg_metrics:
                    print(
                        f"\nCategory Average Evaluation Metrics (Checkpoint {global_step})"
                    )
                    for key, avg_score in category_avg_metrics.items():
                        if key.endswith("/num_videos"):
                            print(f"{key}: {int(avg_score)}")
                        else:
                            print(f"{key}: {avg_score:.4f}")
                    self.comet_logger.log_metrics(category_avg_metrics, global_step)

                # Clean up pipeline and GPU memory
                del pipeline
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                    torch.cuda.synchronize()
                # Force garbage collection
                gc.collect()

                self._run_t2v_action_binding_for_validation(
                    global_step,
                    generated_validation_videos,
                    generated_validation_video_categories,
                    generated_validation_questions,
                )

        # Restore gradient checkpointing
        unet_and_text_g_c(
            self.unet,
            self.text_encoder,
            self.gradient_checkpointing,
            self.text_encoder_gradient_checkpointing,
        )
