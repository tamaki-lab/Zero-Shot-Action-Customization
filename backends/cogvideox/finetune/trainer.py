import configparser
import csv
import hashlib
import json
import logging
import math
import os
import subprocess
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Dict, List, Tuple

import diffusers
import torch
import transformers

try:
    import wandb
except ImportError:
    wandb = None
from accelerate.accelerator import Accelerator, DistributedType
from accelerate.logging import get_logger
from accelerate.utils import (
    DistributedDataParallelKwargs,
    InitProcessGroupKwargs,
    ProjectConfiguration,
    gather_object,
    set_seed,
)
from diffusers.optimization import get_scheduler
from diffusers.pipelines import DiffusionPipeline
from diffusers.utils.export_utils import export_to_video
from peft import LoraConfig, get_peft_model_state_dict, set_peft_model_state_dict
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from finetune.constants import LOG_LEVEL, LOG_NAME
from finetune.datasets import I2VDatasetWithResize, MotionT2VDatasetWithResize, T2VDatasetWithResize
from finetune.datasets.utils import (
    load_images,
    load_prompts,
    load_videos,
    preprocess_image_with_resize,
    preprocess_video_with_resize,
)
from finetune.schemas import Args, Components, State
from finetune.utils import (
    cast_training_params,
    free_memory,
    get_intermediate_ckpt_path,
    get_latest_ckpt_path_to_resume_from,
    get_memory_statistics,
    get_optimizer,
    string_to_filename,
    unload_model,
    unwrap_model,
)
from inference.motion_lora_utils import (
    DEFAULT_CLIP_MODEL_NAME,
    DEFAULT_CLIP_TEXT_TEMPLATE,
    build_adapter_names,
    calculate_explicit_motion_lora_weights,
    calculate_motion_lora_weights,
    calculate_motion_lora_weights_for_prompts,
    load_motion_lora_manifest,
    resolve_manifest_motion_entries,
    resolve_manifest_motion_names,
    weights_in_motion_order,
)


logger = get_logger(LOG_NAME, LOG_LEVEL)

_DTYPE_MAP = {
    "fp32": torch.float32,
    "fp16": torch.float16,  # FP16 is Only Support for CogVideoX-2B
    "bf16": torch.bfloat16,
}

REPO_ROOT = Path(__file__).resolve().parents[1]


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
    command = [
        sys.executable,
        str(REPO_ROOT / "eval" / "t2v_compbench_action_binding.py"),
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
        cwd=REPO_ROOT,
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


def run_viclip_text_alignment_subprocess(
    *,
    records_file: Path,
    output_path: Path,
    model_name: str,
    cuda_visible_devices: str | None = None,
    viclip_python: Path | None = None,
    viclip_root: Path | None = None,
    stride: int = 3,
    num_frames: int = 8,
):
    command = [
        str(viclip_python or sys.executable),
        str(REPO_ROOT / "eval" / "viclip_text_alignment.py"),
        "--records-file",
        str(records_file),
        "--output-path",
        str(output_path),
        "--model-name",
        model_name,
        "--awesome-v2v-root",
        str(viclip_root or REPO_ROOT / "awesome-diffusion-v2v"),
        "--stride",
        str(stride),
        "--num-frames",
        str(num_frames),
    ]
    env = os.environ.copy()
    if cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = cuda_visible_devices

    proc = subprocess.run(
        command,
        cwd=REPO_ROOT,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
        text=True,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            "ViCLIP text alignment failed "
            f"(returncode {proc.returncode}). "
            f"stderr: {proc.stderr.strip()} stdout: {proc.stdout.strip()}"
        )
    return proc.stdout


class Trainer:
    # If set, should be a list of components to unload (refer to `Components``)
    UNLOAD_LIST: List[str] = None

    def __init__(self, args: Args) -> None:
        self.args = args
        self.state = State(
            weight_dtype=self.__get_training_dtype(),
            train_frames=self.args.train_resolution[0],
            train_height=self.args.train_resolution[1],
            train_width=self.args.train_resolution[2],
        )

        self.components: Components = self.load_components()
        self.accelerator: Accelerator = None
        self.dataset: Dataset = None
        self.data_loader: DataLoader = None

        self.optimizer = None
        self.lr_scheduler = None
        self.motion_optimizers = []
        self.motion_lr_schedulers = []
        self.optimizer_by_motion = {}
        self.lr_scheduler_by_motion = {}
        self.parameters_by_motion = {}
        self.loss_sums_by_motion_type = {}
        self.loss_counts_by_motion_type = {}
        self.train_loss_sum_since_validation = 0.0
        self.train_loss_count_since_validation = 0
        self.comet_experiment = None

        self._init_distributed()
        self._init_logging()
        self._init_directories()

        self.state.using_deepspeed = self.accelerator.state.deepspeed_plugin is not None

    def _init_distributed(self):
        logging_dir = Path(self.args.output_dir, "logs")
        project_config = ProjectConfiguration(
            project_dir=self.args.output_dir, logging_dir=logging_dir
        )
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
        init_process_group_kwargs = InitProcessGroupKwargs(
            backend="nccl", timeout=timedelta(seconds=self.args.nccl_timeout)
        )
        mixed_precision = "no" if torch.backends.mps.is_available() else self.args.mixed_precision
        report_to = None if self.args.report_to.lower() == "none" else self.args.report_to

        accelerator = Accelerator(
            project_config=project_config,
            gradient_accumulation_steps=self.args.gradient_accumulation_steps,
            mixed_precision=mixed_precision,
            log_with=report_to,
            kwargs_handlers=[ddp_kwargs, init_process_group_kwargs],
        )

        # Disable AMP for MPS.
        if torch.backends.mps.is_available():
            accelerator.native_amp = False

        self.accelerator = accelerator

        if self.args.seed is not None:
            set_seed(self.args.seed)

    def _init_logging(self) -> None:
        logging.basicConfig(
            format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S",
            level=LOG_LEVEL,
        )
        if self.accelerator.is_local_main_process:
            transformers.utils.logging.set_verbosity_warning()
            diffusers.utils.logging.set_verbosity_info()
        else:
            transformers.utils.logging.set_verbosity_error()
            diffusers.utils.logging.set_verbosity_error()

        logger.info("Initialized Trainer")
        logger.info(f"Accelerator state: \n{self.accelerator.state}", main_process_only=False)
        self.__init_comet_logger()

    def __init_comet_logger(self) -> None:
        # Log CogVideoX training loss / lr / checkpoint information to Comet.
        # Put the API key and workspace in ./.comet.config or ~/.comet.config, not in the code.
        if not self.args.use_comet or not self.accelerator.is_main_process:
            return
        try:
            from comet_ml import Experiment
        except ImportError as exc:
            raise ImportError("use_comet=true requires comet_ml. Install comet_ml first.") from exc

        comet_config = self.__read_repo_comet_config()
        from zsac_common.logging import initialize_experiment

        experiment = initialize_experiment(
            Experiment,
            {"project_name": comet_config.get("project_name"), "workspace": comet_config.get("workspace")},
            name_factory=lambda: datetime.now().strftime("%Y-%m-%d_%H:%M:%S:%f"),
            tags=[self.args.model_name, *self.args.comet_tags],
            parameters_factory=lambda: self.__flatten_for_comet(self.args.model_dump()),
        )
        self.comet_experiment = experiment

    def __read_repo_comet_config(self) -> Dict[str, str]:
        from zsac_common.logging import read_connection_config

        return read_connection_config(REPO_ROOT / ".comet.config")

    def __flatten_for_comet(self, data: Dict[str, Any], prefix: str = "") -> Dict[str, Any]:
        flattened = {}
        for key, value in data.items():
            name = f"{prefix}.{key}" if prefix else str(key)
            if isinstance(value, dict):
                flattened.update(self.__flatten_for_comet(value, name))
            elif isinstance(value, (str, int, float, bool)) or value is None:
                flattened[name] = value
            else:
                flattened[name] = str(value)
        return flattened

    def __log_comet_metrics(self, logs: Dict[str, Any], step: int) -> None:
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return
        metrics = {}
        for key, value in logs.items():
            if torch.is_tensor(value):
                value = value.detach().float().item()
            if isinstance(value, (int, float)):
                metrics[key] = value
        if metrics:
            self.comet_experiment.log_metrics(metrics, step=step)


    def _init_directories(self) -> None:
        if self.accelerator.is_main_process:
            self.args.output_dir = Path(self.args.output_dir)
            self.args.output_dir.mkdir(parents=True, exist_ok=True)

    def check_setting(self) -> None:
        # Check for unload_list
        if self.UNLOAD_LIST is None:
            logger.warning(
                "\033[91mNo unload_list specified for this Trainer. All components will be loaded to GPU during training.\033[0m"
            )
        else:
            for name in self.UNLOAD_LIST:
                if name not in self.components.model_fields:
                    raise ValueError(f"Invalid component name in unload_list: {name}")

        if self.args.motion_dataset_mode:
            if self.args.model_type != "t2v":
                raise ValueError("motion_dataset_mode is only supported for t2v training.")
            if self.args.motion_lora_manifest is None:
                raise ValueError("motion_dataset_mode requires motion_lora_manifest.")
            if self.args.batch_size != 1:
                # Use the LoRA weights of only one kind within one batch.
                # Mixing multiple samples is prohibited because a different weight cannot be used per selected_verb.
                raise ValueError("motion_dataset_mode requires batch_size=1.")
        if self.args.motion_separate_optimizers:
            if not self.args.motion_dataset_mode:
                raise ValueError("motion_separate_optimizers requires motion_dataset_mode=true.")
            if self.args.gradient_accumulation_steps != 1:
                # Map one optimizer step to one batch.
                # Prohibited because mixing multiple motions via gradient accumulation makes the choice of the optimizer to step ambiguous.
                raise ValueError("motion_separate_optimizers requires gradient_accumulation_steps=1.")
            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                # DeepSpeed advances up to engine.step inside accelerator.backward,
                # so the Python side cannot choose a per-motion optimizer.step.
                raise ValueError("motion_separate_optimizers is not supported with DeepSpeed.")

    def prepare_models(self) -> None:
        logger.info("Initializing models")

        if self.components.vae is not None:
            if self.args.enable_slicing:
                self.components.vae.enable_slicing()
            if self.args.enable_tiling:
                self.components.vae.enable_tiling()

        self.state.transformer_config = self.components.transformer.config

    def prepare_dataset(self) -> None:
        logger.info("Initializing dataset and dataloader")

        if self.args.model_type == "i2v":
            self.dataset = I2VDatasetWithResize(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        elif self.args.model_type == "t2v":
            dataset_cls = (
                MotionT2VDatasetWithResize
                if self.args.motion_dataset_mode
                else T2VDatasetWithResize
            )
            self.dataset = dataset_cls(
                **(self.args.model_dump()),
                device=self.accelerator.device,
                max_num_frames=self.state.train_frames,
                height=self.state.train_height,
                width=self.state.train_width,
                trainer=self,
            )
        else:
            raise ValueError(f"Invalid model type: {self.args.model_type}")

        # Prepare VAE and text encoder for encoding
        self.components.vae.requires_grad_(False)
        self.components.text_encoder.requires_grad_(False)
        self.components.vae = self.components.vae.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )
        self.components.text_encoder = self.components.text_encoder.to(
            self.accelerator.device, dtype=self.state.weight_dtype
        )

        # Precompute latent for video and prompt embedding
        logger.info("Precomputing latent for video and prompt embedding ...")
        tmp_data_loader = torch.utils.data.DataLoader(
            self.dataset,
            collate_fn=self.collate_fn,
            batch_size=1,
            num_workers=0,
            pin_memory=self.args.pin_memory,
        )
        tmp_data_loader = self.accelerator.prepare_data_loader(tmp_data_loader)
        for _ in tmp_data_loader:
            ...
        self.accelerator.wait_for_everyone()
        logger.info("Precomputing latent for video and prompt embedding ... Done")

        unload_model(self.components.vae)
        unload_model(self.components.text_encoder)
        free_memory()

        self.data_loader = torch.utils.data.DataLoader(
            self.dataset,
            collate_fn=self.collate_fn,
            batch_size=self.args.batch_size,
            num_workers=self.args.num_workers,
            pin_memory=self.args.pin_memory,
            shuffle=True,
        )

    def prepare_trainable_parameters(self):
        logger.info("Initializing trainable parameters")

        # For mixed precision training we cast all non-trainable weights to half-precision
        # as these weights are only used for inference, keeping weights in full precision is not required.
        weight_dtype = self.state.weight_dtype

        if torch.backends.mps.is_available() and weight_dtype == torch.bfloat16:
            # due to pytorch#99272, MPS does not yet support bfloat16.
            raise ValueError(
                "Mixed precision training with bfloat16 is not supported on MPS. Please use fp16 (recommended) or fp32 instead."
            )

        # For LoRA, we freeze all the parameters
        # For SFT, we train all the parameters in transformer model
        for attr_name, component in vars(self.components).items():
            if hasattr(component, "requires_grad_"):
                if self.args.training_type == "sft" and attr_name == "transformer":
                    component.requires_grad_(True)
                else:
                    component.requires_grad_(False)

        if self.args.training_type == "lora":
            if self.args.motion_lora_manifest is not None:
                self.__prepare_motion_loras()
            else:
                transformer_lora_config = LoraConfig(
                    r=self.args.rank,
                    lora_alpha=self.args.lora_alpha,
                    init_lora_weights=True,
                    target_modules=self.args.target_modules,
                )
                self.components.transformer.add_adapter(transformer_lora_config)
                self.__prepare_saving_loading_hooks(transformer_lora_config)

        # Load components needed for training to GPU (except transformer), and cast them to the specified data type
        ignore_list = ["transformer"] + self.UNLOAD_LIST
        self.__move_components_to_device(dtype=weight_dtype, ignore_list=ignore_list)

        if self.args.gradient_checkpointing:
            self.components.transformer.enable_gradient_checkpointing()

    def prepare_optimizer(self) -> None:
        logger.info("Initializing optimizer and lr scheduler")

        # Make sure the trainable params are in float32
        cast_training_params([self.components.transformer], dtype=torch.float32)

        if self.__uses_motion_optimizers():
            self.__prepare_motion_optimizers()
            return

        # For LoRA, we only want to train the LoRA weights
        # For SFT, we want to train all the parameters
        trainable_parameters = list(
            filter(lambda p: p.requires_grad, self.components.transformer.parameters())
        )
        transformer_parameters_with_lr = {
            "params": trainable_parameters,
            "lr": self.args.learning_rate,
        }
        params_to_optimize = [transformer_parameters_with_lr]
        self.state.num_trainable_parameters = sum(p.numel() for p in trainable_parameters)

        use_deepspeed_opt = (
            self.accelerator.state.deepspeed_plugin is not None
            and "optimizer" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        optimizer = get_optimizer(
            params_to_optimize=params_to_optimize,
            optimizer_name=self.args.optimizer,
            learning_rate=self.args.learning_rate,
            beta1=self.args.beta1,
            beta2=self.args.beta2,
            beta3=self.args.beta3,
            epsilon=self.args.epsilon,
            weight_decay=self.args.weight_decay,
            use_deepspeed=use_deepspeed_opt,
        )

        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.args.train_steps is None:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True

        use_deepspeed_lr_scheduler = (
            self.accelerator.state.deepspeed_plugin is not None
            and "scheduler" in self.accelerator.state.deepspeed_plugin.deepspeed_config
        )
        total_training_steps = self.args.train_steps * self.accelerator.num_processes
        num_warmup_steps = self.args.lr_warmup_steps * self.accelerator.num_processes

        if use_deepspeed_lr_scheduler:
            from accelerate.utils import DummyScheduler

            lr_scheduler = DummyScheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                total_num_steps=total_training_steps,
                num_warmup_steps=num_warmup_steps,
            )
        else:
            lr_scheduler = get_scheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_training_steps,
                num_cycles=self.args.lr_num_cycles,
                power=self.args.lr_power,
            )

        self.optimizer = optimizer
        self.lr_scheduler = lr_scheduler

    def __prepare_motion_optimizers(self) -> None:
        if not hasattr(self, "adapter_names"):
            raise ValueError("motion_separate_optimizers requires prepared motion LoRA adapters.")

        self.parameters_by_motion = {}
        unique_parameters = {}
        for motion_name, adapter_name in zip(self.motion_names, self.adapter_names):
            parameters = self.__lora_parameters_for_adapter(adapter_name)
            if not parameters:
                raise ValueError(f"No trainable LoRA parameters found for adapter: {adapter_name}")
            self.parameters_by_motion[motion_name] = parameters
            for parameter in parameters:
                unique_parameters[id(parameter)] = parameter

        self.state.num_trainable_parameters = sum(
            parameter.numel() for parameter in unique_parameters.values()
        )

        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.args.train_steps is None:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
            self.state.overwrote_max_train_steps = True

        total_training_steps = self.args.train_steps * self.accelerator.num_processes
        num_warmup_steps = self.args.lr_warmup_steps * self.accelerator.num_processes

        self.motion_optimizers = []
        self.motion_lr_schedulers = []
        for motion_name in self.motion_names:
            params_to_optimize = [
                {
                    "params": self.parameters_by_motion[motion_name],
                    "lr": self.args.learning_rate,
                }
            ]
            optimizer = get_optimizer(
                params_to_optimize=params_to_optimize,
                optimizer_name=self.args.optimizer,
                learning_rate=self.args.learning_rate,
                beta1=self.args.beta1,
                beta2=self.args.beta2,
                beta3=self.args.beta3,
                epsilon=self.args.epsilon,
                weight_decay=self.args.weight_decay,
                use_deepspeed=False,
            )
            lr_scheduler = get_scheduler(
                name=self.args.lr_scheduler,
                optimizer=optimizer,
                num_warmup_steps=num_warmup_steps,
                num_training_steps=total_training_steps,
                num_cycles=self.args.lr_num_cycles,
                power=self.args.lr_power,
            )
            self.motion_optimizers.append(optimizer)
            self.motion_lr_schedulers.append(lr_scheduler)

        self.optimizer_by_motion = dict(
            zip(self.motion_names, self.motion_optimizers)
        )
        self.lr_scheduler_by_motion = dict(
            zip(self.motion_names, self.motion_lr_schedulers)
        )
        self.optimizer = self.motion_optimizers[0]
        self.lr_scheduler = self.motion_lr_schedulers[0]

        logger.info(
            "Separate motion optimizers: "
            + json.dumps(self.motion_names, ensure_ascii=False)
        )

    def prepare_for_training(self) -> None:
        if self.__uses_motion_optimizers():
            prepared = self.accelerator.prepare(
                self.components.transformer,
                self.data_loader,
                *self.motion_optimizers,
                *self.motion_lr_schedulers,
            )
            self.components.transformer = prepared[0]
            self.data_loader = prepared[1]
            optimizer_count = len(self.motion_optimizers)
            scheduler_count = len(self.motion_lr_schedulers)
            self.motion_optimizers = list(prepared[2 : 2 + optimizer_count])
            self.motion_lr_schedulers = list(
                prepared[2 + optimizer_count : 2 + optimizer_count + scheduler_count]
            )
            self.optimizer_by_motion = dict(
                zip(self.motion_names, self.motion_optimizers)
            )
            self.lr_scheduler_by_motion = dict(
                zip(self.motion_names, self.motion_lr_schedulers)
            )
            self.optimizer = self.motion_optimizers[0]
            self.lr_scheduler = self.motion_lr_schedulers[0]
        else:
            self.components.transformer, self.optimizer, self.data_loader, self.lr_scheduler = (
                self.accelerator.prepare(
                    self.components.transformer,
                    self.optimizer,
                    self.data_loader,
                    self.lr_scheduler,
                )
            )

        # We need to recalculate our total training steps as the size of the training dataloader may have changed.
        num_update_steps_per_epoch = math.ceil(
            len(self.data_loader) / self.args.gradient_accumulation_steps
        )
        if self.state.overwrote_max_train_steps:
            self.args.train_steps = self.args.train_epochs * num_update_steps_per_epoch
        # Afterwards we recalculate our number of training epochs
        self.args.train_epochs = math.ceil(self.args.train_steps / num_update_steps_per_epoch)
        self.state.num_update_steps_per_epoch = num_update_steps_per_epoch

    def prepare_for_validation(self):
        if self.args.validation_prompt_items is not None:
            validation_items = self.__load_validation_prompt_items(self.args.validation_prompt_items)
            validation_prompts = [item["generation_prompt"] for item in validation_items]
            validation_target_actions = [item.get("target_action") for item in validation_items]
        else:
            validation_prompts = load_prompts(self.args.validation_dir / self.args.validation_prompts)
            validation_target_actions = [None] * len(validation_prompts)

        if self.args.validation_images is not None:
            validation_images = load_images(self.args.validation_dir / self.args.validation_images)
        else:
            validation_images = [None] * len(validation_prompts)

        if self.args.validation_videos is not None:
            validation_videos = load_videos(self.args.validation_dir / self.args.validation_videos)
        else:
            validation_videos = [None] * len(validation_prompts)

        self.state.validation_prompts = validation_prompts
        self.state.validation_images = validation_images
        self.state.validation_videos = validation_videos
        self.state.validation_target_actions = validation_target_actions

    def __load_validation_prompt_items(self, path: Path) -> List[Dict[str, Any]]:
        path = Path(path)
        with path.open("r", encoding="utf-8") as file:
            if path.suffix.lower() == ".json":
                data = json.load(file)
            else:
                try:
                    import yaml
                except ImportError as exc:
                    raise ImportError("YAML validation_prompt_items requires PyYAML.") from exc
                data = yaml.safe_load(file)

        if isinstance(data, dict):
            data = data.get("prompt_items", data.get("items"))
        if not isinstance(data, list):
            raise ValueError("validation_prompt_items must contain a list or a mapping with prompt_items.")
        return [self.__normalize_validation_prompt_item(item) for item in data]

    def __normalize_validation_prompt_item(self, item: Any) -> Dict[str, Any]:
        if not isinstance(item, dict):
            raise ValueError("Each validation prompt item must be a mapping.")

        target_action = str(
            item.get("target_action") or item.get("action") or item.get("prompt_verb") or ""
        ).strip()
        generation_prompt = str(
            item.get("generation_prompt") or item.get("prompt") or target_action
        ).strip()
        if not generation_prompt:
            raise ValueError(f"validation prompt item needs generation_prompt or target_action: {item}")
        return {
            "target_action": target_action or generation_prompt,
            "generation_prompt": generation_prompt,
        }

    def prepare_trackers(self) -> None:
        logger.info("Initializing trackers")

        tracker_name = self.args.tracker_name or "finetrainers-experiment"
        self.accelerator.init_trackers(tracker_name, config=self.args.model_dump())

    def train(self) -> None:
        logger.info("Starting training")

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before training start: {json.dumps(memory_statistics, indent=4)}")

        self.state.total_batch_size_count = (
            self.args.batch_size
            * self.accelerator.num_processes
            * self.args.gradient_accumulation_steps
        )
        info = {
            "trainable parameters": self.state.num_trainable_parameters,
            "total samples": len(self.dataset),
            "train epochs": self.args.train_epochs,
            "train steps": self.args.train_steps,
            "batches per device": self.args.batch_size,
            "total batches observed per epoch": len(self.data_loader),
            "train batch size total count": self.state.total_batch_size_count,
            "gradient accumulation steps": self.args.gradient_accumulation_steps,
        }
        logger.info(f"Training configuration: {json.dumps(info, indent=4)}")

        global_step = 0
        first_epoch = 0
        initial_global_step = 0

        # Potentially load in the weights and states from a previous save
        (
            resume_from_checkpoint_path,
            initial_global_step,
            global_step,
            first_epoch,
        ) = get_latest_ckpt_path_to_resume_from(
            resume_from_checkpoint=self.args.resume_from_checkpoint,
            num_update_steps_per_epoch=self.state.num_update_steps_per_epoch,
        )
        if resume_from_checkpoint_path is not None:
            self.accelerator.load_state(resume_from_checkpoint_path)

        progress_bar = tqdm(
            range(0, self.args.train_steps),
            initial=initial_global_step,
            desc="Training steps",
            disable=not self.accelerator.is_local_main_process,
        )

        accelerator = self.accelerator
        generator = torch.Generator(device=accelerator.device)
        if self.args.seed is not None:
            generator = generator.manual_seed(self.args.seed)
        self.state.generator = generator

        free_memory()
        for epoch in range(first_epoch, self.args.train_epochs):
            logger.debug(f"Starting epoch ({epoch + 1}/{self.args.train_epochs})")

            self.components.transformer.train()
            models_to_accumulate = [self.components.transformer]

            for step, batch in enumerate(self.data_loader):
                logger.debug(f"Starting step {step + 1}")
                logs = {}

                with accelerator.accumulate(models_to_accumulate):
                    # These weighting schemes use a uniform timestep sampling and instead post-weight the loss
                    loss = self.compute_loss(batch)
                    accelerator.backward(loss)
                    step_motion_names = (
                        self.__active_motion_names_for_step()
                        if self.__uses_motion_optimizers()
                        else []
                    )

                    if accelerator.sync_gradients:
                        if accelerator.distributed_type == DistributedType.DEEPSPEED:
                            grad_norm = self.components.transformer.get_global_grad_norm()
                            # In some cases the grad norm may not return a float
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()
                        elif self.__uses_motion_optimizers():
                            grad_norm = accelerator.clip_grad_norm_(
                                self.__parameters_for_motions(
                                    step_motion_names
                                ),
                                self.args.max_grad_norm,
                            )
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()
                        else:
                            grad_norm = accelerator.clip_grad_norm_(
                                self.components.transformer.parameters(), self.args.max_grad_norm
                            )
                            if torch.is_tensor(grad_norm):
                                grad_norm = grad_norm.item()

                        logs["grad_norm"] = grad_norm

                    if self.__uses_motion_optimizers():
                        self.__step_motion_optimizers(step_motion_names)
                    else:
                        self.optimizer.step()
                        self.lr_scheduler.step()
                        self.optimizer.zero_grad()

                # Checks if the accelerator has performed an optimization step behind the scenes
                if accelerator.sync_gradients:
                    progress_bar.update(1)
                    global_step += 1
                    self.__maybe_save_checkpoint(global_step)

                logs["loss"] = loss.detach().item()
                logs.update(self.__collect_train_loss_logs(batch, logs["loss"]))
                logs["epoch"] = epoch + 1
                logs["lr"] = (
                    self.__last_lr(step_motion_names)
                    if self.__uses_motion_optimizers()
                    else self.lr_scheduler.get_last_lr()[0]
                )
                progress_bar.set_postfix(logs)

                # Maybe run validation
                should_run_validation = (
                    self.args.do_validation and global_step % self.args.validation_steps == 0
                )
                if should_run_validation:
                    self.__log_train_loss_summary(global_step)
                    del loss
                    free_memory()
                    self.validate(global_step)
                elif (
                    not self.args.do_validation
                    and accelerator.sync_gradients
                    and global_step % self.args.checkpointing_steps == 0
                ):
                    self.__log_train_loss_summary(global_step)

                accelerator.log(logs, step=global_step)
                self.__log_comet_metrics(logs, step=global_step)

                if global_step >= self.args.train_steps:
                    break

            memory_statistics = get_memory_statistics()
            logger.info(
                f"Memory after epoch {epoch + 1}: {json.dumps(memory_statistics, indent=4)}"
            )

        accelerator.wait_for_everyone()
        self.__maybe_save_checkpoint(global_step, must_save=True)
        if not self.args.do_validation:
            self.__log_train_loss_summary(global_step)
        if self.args.do_validation:
            free_memory()
            self.validate(global_step)

        del self.components
        free_memory()
        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after training end: {json.dumps(memory_statistics, indent=4)}")

        if self.comet_experiment is not None and self.accelerator.is_main_process:
            self.comet_experiment.end()
        accelerator.end_training()

    def __collect_train_loss_logs(self, batch: Dict[str, Any], loss_value: float) -> Dict[str, float]:
        logs: Dict[str, float] = {
            "train/train_loss": float(loss_value),
            "train/temporal_loss": float(loss_value),
        }
        if not self.args.motion_dataset_mode:
            self.train_loss_sum_since_validation += float(loss_value)
            self.train_loss_count_since_validation += 1
            return logs

        try:
            is_target_verb = bool(
                self.__single_batch_value(batch.get("is_target_verb"), "is_target_verb")
            )
        except ValueError as error:
            logger.warning(f"Skipping motion type loss log because batch metadata is invalid: {error}")
            return logs

        local_record = {
            "motion_type": "composite" if is_target_verb else "basic",
            "loss": float(loss_value),
        }
        records = gather_object([local_record])
        if records and isinstance(records[0], list):
            records = [record for group in records for record in group]

        loss_sums: Dict[str, float] = {}
        loss_counts: Dict[str, int] = {}
        for record in records:
            motion_type = str(record["motion_type"])
            loss = float(record["loss"])
            loss_sums[motion_type] = loss_sums.get(motion_type, 0.0) + loss
            loss_counts[motion_type] = loss_counts.get(motion_type, 0) + 1

        self.train_loss_sum_since_validation += sum(loss_sums.values())
        self.train_loss_count_since_validation += sum(loss_counts.values())

        for motion_type, loss_sum in loss_sums.items():
            count = loss_counts[motion_type]
            avg_loss = loss_sum / count
            logs[f"train/{motion_type}_loss"] = avg_loss
            logs[f"train/{motion_type}_samples"] = float(count)
            self.loss_sums_by_motion_type[motion_type] = (
                self.loss_sums_by_motion_type.get(motion_type, 0.0) + loss_sum
            )
            self.loss_counts_by_motion_type[motion_type] = (
                self.loss_counts_by_motion_type.get(motion_type, 0) + count
            )
        return logs

    def __train_loss_summary_logs(self) -> Dict[str, float]:
        logs: Dict[str, float] = {}
        if self.train_loss_count_since_validation > 0:
            avg_loss = self.train_loss_sum_since_validation / self.train_loss_count_since_validation
            logs["train/avg_train_loss"] = avg_loss
            logs["train/avg_temporal_loss"] = avg_loss

        for motion_type, loss_sum in self.loss_sums_by_motion_type.items():
            count = self.loss_counts_by_motion_type.get(motion_type, 0)
            if count <= 0:
                continue
            logs[f"train/avg_{motion_type}_loss"] = loss_sum / count
            logs[f"train/{motion_type}_samples_since_validation"] = float(count)
        return logs

    def __log_train_loss_summary(self, step: int) -> None:
        train_summary_logs = self.__train_loss_summary_logs()
        if not train_summary_logs:
            return
        self.accelerator.log(train_summary_logs, step=step)
        self.__log_comet_metrics(train_summary_logs, step=step)
        self.__reset_train_loss_summary()

    def __reset_train_loss_summary(self) -> None:
        self.loss_sums_by_motion_type = {}
        self.loss_counts_by_motion_type = {}
        self.train_loss_sum_since_validation = 0.0
        self.train_loss_count_since_validation = 0

    def __validation_motion_type_logs(self) -> Dict[str, float]:
        if not self.args.motion_dataset_mode:
            return {}

        logs = {
            "validation/basic_samples": 0.0,
            "validation/composite_samples": 0.0,
            "validation/zeroshot_samples": 0.0,
        }
        basic_actions = {
            self.__normalize_motion_type_name(action)
            for action in getattr(self, "motion_names", [])
        }
        composite_actions = {
            self.__normalize_motion_type_name(action)
            for action in getattr(self, "target_verbs", [])
        }

        for raw_action in self.state.validation_target_actions:
            action = self.__normalize_motion_type_name(raw_action)
            if action in basic_actions:
                logs["validation/basic_samples"] += 1.0
            elif action in composite_actions:
                logs["validation/composite_samples"] += 1.0
            else:
                logs["validation/zeroshot_samples"] += 1.0
        return logs

    @staticmethod
    def __normalize_motion_type_name(value: Any) -> str:
        return " ".join(str(value).strip().lower().replace("_", " ").split())

    def __prepare_t2v_validation_video_dir(self, step: int, video_paths: List[str]) -> Path:
        video_dir = self.args.output_dir / "t2v_compbench" / "validation_videos" / f"step_{step}"
        video_dir.mkdir(parents=True, exist_ok=True)
        for raw_video_path in video_paths:
            video_path = Path(raw_video_path)
            link_path = video_dir / video_path.name
            if link_path.exists() or link_path.is_symlink():
                continue
            link_path.symlink_to(video_path.resolve())
        return video_dir

    def __write_t2v_action_binding_prompt_file(
        self, step: int, video_records: List[Dict[str, Any]]
    ) -> Path | None:
        if not video_records:
            return None

        metadata = []
        for record in video_records:
            prompt = str(record.get("prompt") or "").strip()
            action_text = self.__validation_action_text(record)
            if not prompt or not action_text:
                continue
            metadata.append(
                {
                    "name": self.__validation_action_name(record),
                    "prompt": prompt,
                    "phrase_0": ["a person?", f"a person performs {action_text}?"],
                }
            )

        if not metadata:
            return None

        prompt_dir = self.args.output_dir / "t2v_compbench" / "action_binding_prompts"
        prompt_dir.mkdir(parents=True, exist_ok=True)
        prompt_file = prompt_dir / f"step_{step}.json"
        prompt_file.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
        return prompt_file

    def __write_viclip_records_file(
        self, step: int, video_records: List[Dict[str, Any]]
    ) -> Path | None:
        records = []
        for record in video_records:
            prompt = str(record.get("prompt") or "").strip()
            video_path = str(record.get("video_path") or "").strip()
            if not prompt or not video_path:
                continue
            records.append(
                {
                    "name": self.__validation_action_name(record),
                    "target_action": record.get("target_action") or "",
                    "prompt": prompt,
                    "video_path": video_path,
                }
            )

        if not records:
            return None

        records_dir = self.args.output_dir / "viclip" / "records"
        records_dir.mkdir(parents=True, exist_ok=True)
        records_file = records_dir / f"step_{step}.json"
        records_file.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
        return records_file

    @staticmethod
    def __validation_action_name(record: Dict[str, Any]) -> str:
        name = str(
            record.get("action_binding_name")
            or record.get("target_action")
            or record.get("log_prompt")
            or record.get("prompt")
            or "validation"
        )
        return string_to_filename(name)[:25]

    @staticmethod
    def __validation_action_text(record: Dict[str, Any]) -> str:
        action = str(record.get("target_action") or record.get("log_prompt") or "").strip()
        if not action:
            action = str(record.get("prompt") or "").strip()
        return " ".join(action.replace("_", " ").replace("-", " ").split())

    def __read_t2v_action_binding_score(self, csv_path: Path) -> float | None:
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
                    logger.warning(f"Skipping non-numeric T2V-CompBench Score value: {value}")

        if not scores:
            logger.warning(f"T2V-CompBench CSV has no numeric Score values: {csv_path}")
            return None
        return sum(scores) / len(scores)

    def __log_t2v_metric_to_comet(self, step: int, output_path: Path, model_name: str) -> bool:
        csv_path = output_path / f"{model_name}_action_binding_score.csv"
        from zsac_common.metrics import normalize_action_binding_score

        # Comet gets the paper's 0-1 scale; the score CSV keeps the raw 1-4 values.
        score = normalize_action_binding_score(self.__read_t2v_action_binding_score(csv_path))
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return score is not None
        if score is None:
            self.comet_experiment.log_metric(
                "validation/t2v_compbench_action_binding_status", 0.0, step=step
            )
            self.comet_experiment.log_metric("validation/action-bind_status", 0.0, step=step)
            self.comet_experiment.flush()
            return False

        self.comet_experiment.log_metric(
            "validation/t2v_compbench_action_binding", score, step=step
        )
        self.comet_experiment.log_metric(
            "validation/t2v_compbench_action_binding_status", 1.0, step=step
        )
        self.comet_experiment.log_metric("validation/action-bind", score, step=step)
        self.comet_experiment.log_metric("validation/action-bind_status", 1.0, step=step)
        self.comet_experiment.flush()
        logger.info(f"Logged T2V-CompBench action binding score to Comet: {score:.4f}")
        return True

    def __log_t2v_failure_to_comet(self, step: int, output_path: Path, error: Exception) -> None:
        output_path.mkdir(parents=True, exist_ok=True)
        error_path = output_path / "t2v_compbench_action_binding_error.txt"
        error_path.write_text(str(error), encoding="utf-8")
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return
        self.comet_experiment.log_metric(
            "validation/t2v_compbench_action_binding_status", 0.0, step=step
        )
        self.comet_experiment.log_metric("validation/action-bind_status", 0.0, step=step)
        self.comet_experiment.flush()

    def __read_viclip_text_alignment_score(self, csv_path: Path) -> float | None:
        if not csv_path.exists():
            logger.warning(f"ViCLIP score CSV not found: {csv_path}")
            return None

        scores = []
        with csv_path.open(newline="", encoding="utf-8") as csvfile:
            reader = csv.DictReader(csvfile)
            if reader.fieldnames is None or "viclip_text_alignment" not in reader.fieldnames:
                logger.warning(f"ViCLIP CSV has no viclip_text_alignment column: {csv_path}")
                return None
            for row in reader:
                value = row.get("viclip_text_alignment")
                if value in (None, ""):
                    continue
                try:
                    scores.append(float(value))
                except ValueError:
                    logger.warning(f"Skipping non-numeric ViCLIP score value: {value}")

        if not scores:
            logger.warning(f"ViCLIP CSV has no numeric scores: {csv_path}")
            return None
        return sum(scores) / len(scores)

    def __log_viclip_metric_to_comet(self, step: int, output_path: Path, model_name: str) -> bool:
        csv_path = output_path / f"{model_name}_viclip_text_alignment_score.csv"
        score = self.__read_viclip_text_alignment_score(csv_path)
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return score is not None
        if score is None:
            self.comet_experiment.log_metric("validation/viclip_text_alignment_status", 0.0, step=step)
            self.comet_experiment.log_metric("validation/viclip_status", 0.0, step=step)
            self.comet_experiment.flush()
            return False

        self.comet_experiment.log_metric("validation/viclip_text_alignment", score, step=step)
        self.comet_experiment.log_metric("validation/viclip_text_alignment_status", 1.0, step=step)
        self.comet_experiment.log_metric("validation/viclip", score, step=step)
        self.comet_experiment.log_metric("validation/viclip_status", 1.0, step=step)
        self.comet_experiment.flush()
        logger.info(f"Logged ViCLIP text alignment score to Comet: {score:.4f}")
        return True

    def __log_viclip_failure_to_comet(self, step: int, output_path: Path, error: Exception) -> None:
        output_path.mkdir(parents=True, exist_ok=True)
        error_path = output_path / "viclip_text_alignment_error.txt"
        error_path.write_text(str(error), encoding="utf-8")
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return
        self.comet_experiment.log_metric("validation/viclip_text_alignment_status", 0.0, step=step)
        self.comet_experiment.log_metric("validation/viclip_status", 0.0, step=step)
        self.comet_experiment.flush()

    def __log_validation_videos_to_comet(self, step: int, video_paths: List[str]) -> None:
        if self.comet_experiment is None or not self.accelerator.is_main_process:
            return

        for index, raw_video_path in enumerate(video_paths):
            video_path = Path(raw_video_path)
            if not video_path.exists():
                logger.warning(f"Skipping missing validation video for Comet: {video_path}")
                continue
            try:
                self.comet_experiment.log_video(
                    str(video_path),
                    name=f"validation/{video_path.stem}",
                    step=step,
                    metadata={
                        "validation_step": step,
                        "index": index,
                        "path": str(video_path),
                    },
                )
            except Exception as error:
                logger.warning(f"Failed to log validation video to Comet: {video_path}: {error}")
        self.comet_experiment.flush()

    def __run_t2v_action_binding_for_validation(
        self, step: int, video_paths: List[str], video_records: List[Dict[str, Any]]
    ) -> None:
        if not self.args.t2v_compbench_action_binding_enabled:
            return
        if not self.accelerator.is_main_process:
            return
        if not video_paths:
            logger.warning("T2V-CompBench action binding skipped: no validation videos")
            return

        video_dir = self.__prepare_t2v_validation_video_dir(step, video_paths)
        output_base = self.args.output_dir / "t2v_compbench"
        output_path = output_base / "action_binding" / f"step_{step}"
        output_grid_path = output_base / "grid" / f"step_{step}"
        model_name = self.args.t2v_compbench_model_name
        prompt_file = self.__write_t2v_action_binding_prompt_file(step, video_records)
        if prompt_file is None:
            prompt_file = self.args.t2v_compbench_read_prompt_file

        try:
            logger.info(
                "Running T2V-CompBench action binding for validation "
                f"step={step} videos={len(video_paths)} prompt_file={prompt_file}"
            )
            run_t2v_compbench_action_binding_subprocess(
                video_path=video_dir,
                output_path=output_path,
                output_grid_path=output_grid_path,
                model_name=model_name,
                cuda_visible_devices=self.args.t2v_compbench_cuda_visible_devices,
                t2v_python=self.args.t2v_compbench_python,
                compbench_root=self.args.t2v_compbench_root,
                read_prompt_file=prompt_file,
                model_path=self.args.t2v_compbench_model_path,
                temperature=self.args.t2v_compbench_temperature,
                seed=self.args.t2v_compbench_seed,
            )
            self.__log_t2v_metric_to_comet(step, output_path, model_name)
            logger.info(
                "T2V-CompBench action binding finished. "
                f"CSV output directory: {output_path}"
            )
        except Exception as error:
            self.__log_t2v_failure_to_comet(step, output_path, error)
            logger.warning(f"Failed to run T2V-CompBench action binding: {error}")

    def __run_viclip_text_alignment_for_validation(
        self, step: int, video_records: List[Dict[str, Any]]
    ) -> None:
        if not self.args.viclip_text_alignment_enabled:
            return
        if not self.accelerator.is_main_process:
            return
        if not video_records:
            logger.warning("ViCLIP text alignment skipped: no validation video records")
            return

        output_path = self.args.output_dir / "viclip" / "text_alignment" / f"step_{step}"
        model_name = self.args.viclip_model_name

        try:
            records_file = self.__write_viclip_records_file(step, video_records)
            if records_file is None:
                logger.warning("ViCLIP text alignment skipped: no usable validation records")
                return
            logger.info(
                "Running ViCLIP text alignment for validation "
                f"step={step} videos={len(video_records)} records_file={records_file}"
            )
            run_viclip_text_alignment_subprocess(
                records_file=records_file,
                output_path=output_path,
                model_name=model_name,
                cuda_visible_devices=self.args.viclip_cuda_visible_devices,
                viclip_python=self.args.viclip_python,
                viclip_root=self.args.viclip_root,
                stride=self.args.viclip_stride,
                num_frames=self.args.viclip_num_frames,
            )
            self.__log_viclip_metric_to_comet(step, output_path, model_name)
            logger.info(f"ViCLIP text alignment finished. CSV output directory: {output_path}")
        except Exception as error:
            self.__log_viclip_failure_to_comet(step, output_path, error)
            logger.warning(f"Failed to run ViCLIP text alignment: {error}")

    def validate(self, step: int) -> None:
        logger.info("Starting validation")

        accelerator = self.accelerator
        validation_seed = self.args.validation_seed
        if validation_seed is not None:
            self.state.generator = torch.Generator(device=accelerator.device).manual_seed(
                validation_seed
            )

        num_validation_samples = len(self.state.validation_prompts)

        if num_validation_samples == 0:
            logger.warning("No validation samples found. Skipping validation.")
            return

        self.components.transformer.eval()
        torch.set_grad_enabled(False)

        validation_type_logs = self.__validation_motion_type_logs()
        if validation_type_logs:
            accelerator.log(validation_type_logs, step=step)
            self.__log_comet_metrics(validation_type_logs, step=step)

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory before validation start: {json.dumps(memory_statistics, indent=4)}")

        #####  Initialize pipeline  #####
        pipe = self.initialize_pipeline()

        if self.state.using_deepspeed:
            # Can't using model_cpu_offload in deepspeed,
            # so we need to move all components in pipe to device
            # pipe.to(self.accelerator.device, dtype=self.state.weight_dtype)
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=["transformer"]
            )
        else:
            # if not using deepspeed, use model_cpu_offload to further reduce memory usage
            # Or use pipe.enable_sequential_cpu_offload() to further reduce memory usage
            pipe.enable_model_cpu_offload(device=self.accelerator.device)

            # Convert all model weights to training dtype
            # Note, this will change LoRA weights in self.components.transformer to training dtype, rather than keep them in fp32
            pipe = pipe.to(dtype=self.state.weight_dtype)

        #################################

        all_processes_artifacts = []
        validation_video_paths = []
        validation_video_records = []
        has_wandb_tracker = wandb is not None and any(
            tracker.name == "wandb" for tracker in accelerator.trackers
        )
        for i in range(num_validation_samples):
            if self.state.using_deepspeed and self.accelerator.deepspeed_plugin.zero_stage != 3:
                # Skip current validation on all processes but one
                if i % accelerator.num_processes != accelerator.process_index:
                    continue

            prompt = self.state.validation_prompts[i]
            image = self.state.validation_images[i]
            video = self.state.validation_videos[i]
            target_action = (
                self.state.validation_target_actions[i]
                if i < len(self.state.validation_target_actions)
                else None
            )
            log_prompt = target_action or prompt
            self.__apply_validation_motion_lora_weights(
                prompt=prompt,
                target_action=target_action,
            )

            if image is not None:
                image = preprocess_image_with_resize(
                    image, self.state.train_height, self.state.train_width
                )
                # Convert image tensor (C, H, W) to PIL images
                image = image.to(torch.uint8)
                image = image.permute(1, 2, 0).cpu().numpy()
                image = Image.fromarray(image)

            if video is not None:
                video = preprocess_video_with_resize(
                    video, self.state.train_frames, self.state.train_height, self.state.train_width
                )
                # Convert video tensor (F, C, H, W) to list of PIL images
                video = video.round().clamp(0, 255).to(torch.uint8)
                video = [Image.fromarray(frame.permute(1, 2, 0).cpu().numpy()) for frame in video]

            logger.debug(
                f"Validating sample {i + 1}/{num_validation_samples} on process {accelerator.process_index}. Prompt: {prompt}. Target: {log_prompt}",
                main_process_only=False,
            )
            validation_artifacts = self.validation_step(
                {"prompt": prompt, "image": image, "video": video}, pipe
            )

            if (
                self.state.using_deepspeed
                and self.accelerator.deepspeed_plugin.zero_stage == 3
                and not accelerator.is_main_process
            ):
                continue

            prompt_filename = string_to_filename(log_prompt)[:25]
            # Calculate hash of reversed prompt as a unique identifier
            reversed_prompt = f"{log_prompt}|{prompt}"[::-1]
            hash_suffix = hashlib.md5(reversed_prompt.encode()).hexdigest()[:5]

            artifacts = {
                "image": {"type": "image", "value": image},
                "video": {"type": "video", "value": video},
            }
            for i, (artifact_type, artifact_value) in enumerate(validation_artifacts):
                artifacts.update(
                    {f"artifact_{i}": {"type": artifact_type, "value": artifact_value}}
                )
            logger.debug(
                f"Validation artifacts on process {accelerator.process_index}: {list(artifacts.keys())}",
                main_process_only=False,
            )

            for key, value in list(artifacts.items()):
                artifact_type = value["type"]
                artifact_value = value["value"]
                if artifact_type not in ["image", "video"] or artifact_value is None:
                    continue

                extension = "png" if artifact_type == "image" else "mp4"
                filename = f"validation-{step}-{accelerator.process_index}-{prompt_filename}-{hash_suffix}.{extension}"
                validation_path = self.args.output_dir / "validation_res"
                validation_path.mkdir(parents=True, exist_ok=True)
                filename = str(validation_path / filename)

                if artifact_type == "image":
                    logger.debug(f"Saving image to {filename}")
                    artifact_value.save(filename)
                    if has_wandb_tracker:
                        all_processes_artifacts.append(wandb.Image(filename))
                elif artifact_type == "video":
                    logger.debug(f"Saving video to {filename}")
                    export_to_video(artifact_value, filename, fps=self.args.gen_fps)
                    validation_video_paths.append(filename)
                    validation_video_records.append(
                        {
                            "video_path": filename,
                            "prompt": prompt,
                            "target_action": target_action or "",
                            "log_prompt": log_prompt,
                            "action_binding_name": prompt_filename,
                        }
                    )
                    if accelerator.is_main_process:
                        self.__log_validation_videos_to_comet(step, [filename])
                    if has_wandb_tracker:
                        all_processes_artifacts.append(wandb.Video(filename, caption=log_prompt))

        all_artifacts = gather_object(all_processes_artifacts)
        gathered_validation_video_paths = gather_object(validation_video_paths)
        all_validation_video_paths = []
        for gathered_path in gathered_validation_video_paths:
            if isinstance(gathered_path, list):
                all_validation_video_paths.extend(gathered_path)
            elif gathered_path is not None:
                all_validation_video_paths.append(gathered_path)

        gathered_validation_video_records = gather_object(validation_video_records)
        all_validation_video_records = []
        for gathered_record in gathered_validation_video_records:
            if isinstance(gathered_record, list):
                all_validation_video_records.extend(gathered_record)
            elif gathered_record is not None:
                all_validation_video_records.append(gathered_record)

        if accelerator.is_main_process:
            tracker_key = "validation"
            if has_wandb_tracker:
                for tracker in accelerator.trackers:
                    if tracker.name != "wandb":
                        continue
                    image_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Image)
                    ]
                    video_artifacts = [
                        artifact for artifact in all_artifacts if isinstance(artifact, wandb.Video)
                    ]
                    tracker.log(
                        {
                            tracker_key: {"images": image_artifacts, "videos": video_artifacts},
                        },
                        step=step,
                    )
            locally_logged_paths = set(validation_video_paths)
            pending_video_paths = [
                path for path in all_validation_video_paths if path not in locally_logged_paths
            ]
            self.__log_validation_videos_to_comet(step, pending_video_paths)

        ##########  Clean up  ##########
        if self.state.using_deepspeed:
            del pipe
            # Unload models except those needed for training
            self.__move_components_to_cpu(unload_list=self.UNLOAD_LIST)
        else:
            pipe.remove_all_hooks()
            del pipe
            # Load models except those not needed for training
            self.__move_components_to_device(
                dtype=self.state.weight_dtype, ignore_list=self.UNLOAD_LIST
            )
            self.components.transformer.to(self.accelerator.device, dtype=self.state.weight_dtype)

            # Change trainable weights back to fp32 to keep with dtype after prepare the model
            cast_training_params([self.components.transformer], dtype=torch.float32)

        free_memory()
        accelerator.wait_for_everyone()
        ################################

        self.__run_t2v_action_binding_for_validation(
            step, all_validation_video_paths, all_validation_video_records
        )
        self.__run_viclip_text_alignment_for_validation(step, all_validation_video_records)
        accelerator.wait_for_everyone()

        memory_statistics = get_memory_statistics()
        logger.info(f"Memory after validation end: {json.dumps(memory_statistics, indent=4)}")
        torch.cuda.reset_peak_memory_stats(accelerator.device)

        torch.set_grad_enabled(True)
        self.components.transformer.train()

    def fit(self):
        self.check_setting()
        self.prepare_models()
        self.prepare_dataset()
        self.prepare_trainable_parameters()
        self.prepare_optimizer()
        self.prepare_for_training()
        if self.args.do_validation:
            self.prepare_for_validation()
        self.prepare_trackers()
        self.train()

    def collate_fn(self, examples: List[Dict[str, Any]]):
        raise NotImplementedError

    def load_components(self) -> Components:
        raise NotImplementedError

    def initialize_pipeline(self) -> DiffusionPipeline:
        raise NotImplementedError

    def encode_video(self, video: torch.Tensor) -> torch.Tensor:
        # shape of input video: [B, C, F, H, W], where B = 1
        # shape of output video: [B, C', F', H', W'], where B = 1
        raise NotImplementedError

    def encode_text(self, text: str) -> torch.Tensor:
        # shape of output text: [batch size, sequence length, embedding dimension]
        raise NotImplementedError

    def compute_loss(self, batch) -> torch.Tensor:
        raise NotImplementedError

    def validation_step(self) -> List[Tuple[str, Image.Image | List[Image.Image]]]:
        raise NotImplementedError

    def __get_training_dtype(self) -> torch.dtype:
        if self.args.mixed_precision == "no":
            return _DTYPE_MAP["fp32"]
        elif self.args.mixed_precision == "fp16":
            return _DTYPE_MAP["fp16"]
        elif self.args.mixed_precision == "bf16":
            return _DTYPE_MAP["bf16"]
        else:
            raise ValueError(f"Invalid mixed precision: {self.args.mixed_precision}")

    def __move_components_to_device(self, dtype, ignore_list: List[str] = []):
        ignore_list = set(ignore_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name not in ignore_list:
                    setattr(
                        self.components, name, component.to(self.accelerator.device, dtype=dtype)
                    )

    def __move_components_to_cpu(self, unload_list: List[str] = []):
        unload_list = set(unload_list)
        components = self.components.model_dump()
        for name, component in components.items():
            if not isinstance(component, type) and hasattr(component, "to"):
                if name in unload_list:
                    setattr(self.components, name, component.to("cpu"))

    def __prepare_motion_loras(self) -> None:
        # Load the base-motion LoRAs as multiple adapters,
        # and fix the CLIP similarity weights for target_verb(s) as adapter scales.
        manifest = load_motion_lora_manifest(self.args.motion_lora_manifest)
        if self.args.motion_lora_init == "scratch":
            motion_names = resolve_manifest_motion_names(manifest)
            motion_lora_paths = []
        else:
            motion_names, motion_lora_paths = resolve_manifest_motion_entries(manifest)
        target_verbs = self.__resolve_target_verbs(manifest)
        if not self.args.motion_dataset_mode and len(target_verbs) != 1:
            raise ValueError("Target-only training requires exactly one target verb.")
        target_verb = target_verbs[0] if target_verbs else None

        weight_name = (
            self.args.motion_lora_weight_name
            or manifest.get("weight_name")
            or "pytorch_lora_weights.safetensors"
        )
        clip_temperature = float(
            self.args.clip_similarity_temperature
            if self.args.clip_similarity_temperature is not None
            else manifest.get("clip_similarity_temperature", 0.03)
        )
        clip_top_k = int(
            self.args.clip_top_k
            if self.args.clip_top_k is not None
            else manifest.get("clip_top_k", 0)
        )
        clip_model_name = (
            self.args.clip_model_name
            or manifest.get("clip_model_name")
            or DEFAULT_CLIP_MODEL_NAME
        )
        clip_text_template = (
            self.args.clip_text_template
            or manifest.get("clip_text_template")
            or DEFAULT_CLIP_TEXT_TEMPLATE
        )
        motion_lora_scale = float(
            self.args.motion_lora_scale
            if self.args.motion_lora_scale is not None
            else manifest.get("lora_scale", 1.0)
        )

        # Since multiple composed motions are used in the same run, cache the composition ratios of all targets before training starts.
        if target_verbs:
            target_motion_weights = calculate_motion_lora_weights_for_prompts(
                prompt_verbs=target_verbs,
                motion_names=motion_names,
                temperature=clip_temperature,
                device=self.accelerator.device,
                clip_model_name=clip_model_name,
                text_template=clip_text_template,
                clip_top_k=clip_top_k,
            )
            motion_weights = target_motion_weights[target_verb]
        else:
            # Without joint training every batch selects the LoRA of its own action.
            target_motion_weights = {}
            motion_weights = calculate_explicit_motion_lora_weights(
                motion=motion_names[0], motion_names=motion_names
            )
        adapter_names = build_adapter_names(len(motion_names))
        adapter_weights = weights_in_motion_order(
            motion_names, motion_weights, motion_lora_scale
        )
        trainable_adapter_names = [
            adapter_name
            for adapter_name, adapter_weight in zip(adapter_names, adapter_weights)
            if adapter_weight != 0.0
        ]
        if self.args.motion_dataset_mode:
            # Since all adapters are updated one-hot in turn on base-motion batches,
            # keep adapters whose target_verb weight is 0 as trainable too.
            trainable_adapter_names = adapter_names
        if not trainable_adapter_names:
            raise ValueError("Motion LoRA requires at least one non-zero adapter weight.")

        # CLIP is used only for weight computation, so free memory before loading the CogVideoX model onto the GPU.
        free_memory()

        if self.args.motion_lora_init == "scratch":
            for motion_name, adapter_name in zip(motion_names, adapter_names):
                logger.info(
                    f"Creating fresh motion LoRA adapter for '{motion_name}' as {adapter_name}"
                )
                transformer_lora_config = LoraConfig(
                    r=self.args.rank,
                    lora_alpha=self.args.lora_alpha,
                    init_lora_weights=True,
                    target_modules=self.args.target_modules,
                )
                self.components.transformer.add_adapter(
                    transformer_lora_config, adapter_name=adapter_name
                )
        else:
            for motion_name, lora_path, adapter_name in zip(
                motion_names, motion_lora_paths, adapter_names
            ):
                logger.info(
                    f"Loading motion LoRA '{motion_name}' from {lora_path} as {adapter_name}"
                )
                self.components.transformer.load_lora_adapter(
                    lora_path,
                    prefix="transformer",
                    weight_name=weight_name,
                    adapter_name=adapter_name,
                )

        self.components.transformer.set_adapters(adapter_names, adapter_weights)
        self.__set_lora_trainable(self.components.transformer, trainable_adapter_names)

        self.motion_names = motion_names
        self.adapter_names = adapter_names
        self.trainable_adapter_names = trainable_adapter_names
        self.adapter_weights = adapter_weights
        self.target_motion_weights = target_motion_weights
        self.target_verb = target_verb
        self.target_verbs = target_verbs
        self.motion_lora_weight_name = weight_name
        self.clip_similarity_temperature = clip_temperature
        self.clip_top_k = clip_top_k
        self.clip_model_name = clip_model_name
        self.clip_text_template = clip_text_template
        self.motion_lora_scale = motion_lora_scale

        logger.info(
            "Motion LoRA weights: "
            + json.dumps(dict(zip(motion_names, adapter_weights)), indent=4)
        )
        if len(target_verbs) > 1:
            logger.info(
                "Target verbs: " + json.dumps(target_verbs, ensure_ascii=False)
            )
        self.__prepare_motion_saving_loading_hooks()

    def apply_motion_lora_weights_for_batch(self, batch: Dict[str, Any]) -> None:
        if not self.args.motion_dataset_mode:
            return
        if not hasattr(self, "adapter_names"):
            raise ValueError("motion_dataset_mode requires prepared motion LoRA adapters.")

        selected_verb = str(self.__single_batch_value(batch.get("selected_verb"), "selected_verb"))
        is_target_verb = bool(
            self.__single_batch_value(batch.get("is_target_verb"), "is_target_verb")
        )

        if is_target_verb:
            motion_weights = self.target_motion_weights.get(selected_verb)
            if motion_weights is None:
                motion_weights = calculate_motion_lora_weights(
                    prompt_verb=selected_verb,
                    motion_names=self.motion_names,
                    temperature=self.clip_similarity_temperature,
                    device=self.accelerator.device,
                    clip_model_name=self.clip_model_name,
                    text_template=self.clip_text_template,
                    clip_top_k=self.clip_top_k,
                )
                self.target_motion_weights[selected_verb] = motion_weights
        else:
            motion_weights = calculate_explicit_motion_lora_weights(
                motion=selected_verb,
                motion_names=self.motion_names,
            )

        adapter_weights = weights_in_motion_order(
            self.motion_names,
            motion_weights,
            self.motion_lora_scale,
        )
        # With separated optimizers, pass the base motion actually updated in this batch to the later step handling.
        self.current_active_motion_names = [
            motion
            for motion in self.motion_names
            if abs(float(motion_weights.get(motion, 0.0))) > 0.0
        ]
        # Switch the adapter scale right before forward, per batch type.
        transformer = unwrap_model(self.accelerator, self.components.transformer)
        adapter_names, adapter_weights = self.__nonzero_adapters(
            self.adapter_names, adapter_weights
        )
        transformer.set_adapters(adapter_names, adapter_weights)

    def __nonzero_adapters(self, adapter_names, adapter_weights):
        # Adapters with weight 0 add nothing to the output, but peft still
        # computes every active adapter. With one optimizer per action (only
        # the actions used in this batch step), leaving them inactive gives the
        # same update and skips their computation. A single optimizer would
        # still update them from momentum, and DDP expects every trainable
        # parameter to get a gradient, so those cases keep all adapters.
        if (
            not getattr(self.args, "motion_separate_optimizers", False)
            or self.accelerator.num_processes > 1
        ):
            return adapter_names, adapter_weights
        kept = [
            (name, weight)
            for name, weight in zip(adapter_names, adapter_weights)
            if float(weight) != 0.0
        ]
        if not kept:
            return adapter_names, adapter_weights
        return [name for name, _ in kept], [weight for _, weight in kept]

    @staticmethod
    def __single_batch_value(value: Any, name: str) -> Any:
        if value is None:
            raise ValueError(f"motion_dataset_mode batch is missing {name}.")
        if isinstance(value, (list, tuple)):
            if len(value) != 1:
                raise ValueError(f"motion_dataset_mode requires batch_size=1 for {name}.")
            return value[0]
        if torch.is_tensor(value):
            if value.numel() != 1:
                raise ValueError(f"motion_dataset_mode requires scalar tensor for {name}.")
            return value.item()
        return value

    def __uses_motion_optimizers(self) -> bool:
        return bool(self.args.motion_dataset_mode and self.args.motion_separate_optimizers)

    def __lora_parameters_for_adapter(self, adapter_name: str) -> List[torch.nn.Parameter]:
        adapter_token = f".{adapter_name}."
        return [
            parameter
            for name, parameter in self.components.transformer.named_parameters()
            if parameter.requires_grad and "lora_" in name and adapter_token in name
        ]

    def __active_motion_names_for_step(self) -> List[str]:
        local_active = list(getattr(self, "current_active_motion_names", []))
        if not local_active:
            raise ValueError("Could not determine active motion optimizers for this batch.")

        gathered_active = gather_object(local_active)
        seen = set()
        active_motion_names: List[str] = []
        for motion_name in gathered_active:
            if motion_name not in self.optimizer_by_motion:
                continue
            if motion_name in seen:
                continue
            seen.add(motion_name)
            active_motion_names.append(motion_name)

        if not active_motion_names:
            raise ValueError("Active motion optimizer list is empty after distributed gather.")
        return active_motion_names

    def __parameters_for_motions(
        self, motion_names: List[str]
    ) -> List[torch.nn.Parameter]:
        parameters: List[torch.nn.Parameter] = []
        for motion_name in motion_names:
            parameters.extend(self.parameters_by_motion[motion_name])
        return parameters

    def __step_motion_optimizers(self, motion_names: List[str]) -> None:
        # So that weights do not diverge even if each rank processes a different motion batch,
        # step only the optimizers corresponding to the union of the active motions of all ranks.
        for motion_name in motion_names:
            self.optimizer_by_motion[motion_name].step()
            self.lr_scheduler_by_motion[motion_name].step()
        for optimizer in self.motion_optimizers:
            optimizer.zero_grad()

    def __last_lr(self, motion_names: List[str]) -> float:
        if not motion_names:
            return self.lr_scheduler.get_last_lr()[0]
        return self.lr_scheduler_by_motion[motion_names[0]].get_last_lr()[0]

    def __apply_validation_motion_lora_weights(
        self,
        *,
        prompt: str,
        target_action: str | None,
    ) -> None:
        if not self.args.motion_dataset_mode or not hasattr(self, "adapter_names"):
            return

        motion_weights = calculate_motion_lora_weights(
            prompt_verb=target_action or prompt,
            motion_names=self.motion_names,
            temperature=self.clip_similarity_temperature,
            device=self.accelerator.device,
            clip_model_name=self.clip_model_name,
            text_template=self.clip_text_template,
            clip_top_k=self.clip_top_k,
        )

        adapter_weights = weights_in_motion_order(
            self.motion_names,
            motion_weights,
            self.motion_lora_scale,
        )
        transformer = unwrap_model(self.accelerator, self.components.transformer)
        transformer.set_adapters(self.adapter_names, adapter_weights)

    def __resolve_target_verbs(self, manifest: Dict[str, Any]) -> List[str]:
        # target_verb is the additional training target of joint training. Multiple ones are put into the same run.
        cli_targets: List[str] = []
        if self.args.target_verb:
            cli_targets.append(self.args.target_verb)
        if self.args.target_verbs:
            cli_targets.extend(self.args.target_verbs)
        if cli_targets:
            return self.__dedupe_motion_names(cli_targets)

        target_verb = manifest.get("target_verbs", manifest.get("target_verb"))
        if isinstance(target_verb, str) and target_verb.strip():
            return [target_verb]
        if isinstance(target_verb, list):
            if not target_verb:
                return []  # no joint training
            return self.__dedupe_motion_names(str(target) for target in target_verb)

        raise ValueError(
            "Specify --target_verb/--target_verbs for joint training, or set target_verb(s) in the manifest."
        )

    @staticmethod
    def __dedupe_motion_names(motion_names: Any) -> List[str]:
        resolved: List[str] = []
        seen = set()
        for motion_name in motion_names:
            motion_name = str(motion_name).strip()
            if not motion_name:
                continue
            motion_key = " ".join(motion_name.lower().replace("_", " ").split())
            if motion_key in seen:
                continue
            seen.add(motion_key)
            resolved.append(motion_name)
        if not resolved:
            raise ValueError("target_verbs must contain at least one non-empty motion.")
        return resolved

    def __set_lora_trainable(self, transformer, adapter_names: List[str]) -> None:
        # Update only the existing base-motion LoRAs. The base model and unused adapters stay frozen.
        adapter_tokens = [f".{adapter_name}." for adapter_name in adapter_names]
        for name, parameter in transformer.named_parameters():
            is_motion_lora = "lora_" in name and any(
                token in name for token in adapter_tokens
            )
            parameter.requires_grad_(is_motion_lora)

    def __prepare_motion_saving_loading_hooks(self) -> None:
        # Save inside the Accelerate checkpoint as per-motion LoRAs that are easy to reuse in the inference manifest.
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                for model in models:
                    if isinstance(
                        unwrap_model(self.accelerator, model),
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        transformer = unwrap_model(self.accelerator, model)
                        self.__save_motion_loras(transformer, output_dir)
                    else:
                        raise ValueError(f"Unexpected save model: {model.__class__}")

                    if weights:
                        weights.pop()

        def load_model_hook(models, input_dir):
            if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                raise NotImplementedError(
                    "Motion LoRA checkpoint resume is not implemented for DeepSpeed."
                )

            while len(models) > 0:
                model = models.pop()
                if isinstance(
                    unwrap_model(self.accelerator, model),
                    type(unwrap_model(self.accelerator, self.components.transformer)),
                ):
                    transformer = unwrap_model(self.accelerator, model)
                    self.__load_motion_loras(transformer, input_dir)
                else:
                    raise ValueError(
                        f"Unexpected save model: {unwrap_model(self.accelerator, model).__class__}"
                    )

        self.accelerator.register_save_state_pre_hook(save_model_hook)
        self.accelerator.register_load_state_pre_hook(load_model_hook)

    def __save_motion_loras(self, transformer, output_dir: str) -> None:
        output_dir = Path(output_dir)
        lora_paths = {}

        for index, (motion_name, adapter_name) in enumerate(
            zip(self.motion_names, self.adapter_names)
        ):
            motion_dir = (
                output_dir
                / "motion_loras"
                / self.__motion_dir_name(motion_name, index)
            )
            transformer_lora_layers = get_peft_model_state_dict(
                transformer, adapter_name=adapter_name
            )
            self.components.pipeline_cls.save_lora_weights(
                motion_dir,
                transformer_lora_layers=transformer_lora_layers,
                weight_name=self.motion_lora_weight_name,
                safe_serialization=True,
            )
            lora_paths[motion_name] = str(motion_dir.resolve())

        # Write, per checkpoint, a manifest that can be passed directly to the inference CLI.
        manifest = {
            "base_model": str(self.args.model_path),
            "weight_name": self.motion_lora_weight_name,
            "verb_dictionary": self.motion_names,
            "target_verb": self.target_verb,
            "target_verbs": self.target_verbs,
            "lora_paths": lora_paths,
            "clip_similarity_temperature": self.clip_similarity_temperature,
            "clip_top_k": self.clip_top_k,
            "clip_model_name": self.clip_model_name,
            "clip_text_template": self.clip_text_template,
            "lora_scale": self.motion_lora_scale,
            "motion_separate_optimizers": self.args.motion_separate_optimizers,
        }
        manifest_path = output_dir / "motion_lora_manifest.json"
        with manifest_path.open("w", encoding="utf-8") as file:
            json.dump(manifest, file, indent=2, ensure_ascii=False)

    def __load_motion_loras(self, transformer, input_dir: str) -> None:
        input_dir = Path(input_dir)

        for index, (motion_name, adapter_name) in enumerate(
            zip(self.motion_names, self.adapter_names)
        ):
            motion_dir = (
                input_dir
                / "motion_loras"
                / self.__motion_dir_name(motion_name, index)
            )
            if not motion_dir.is_dir():
                raise FileNotFoundError(f"Motion LoRA checkpoint not found: {motion_dir}")

            lora_state_dict = self.components.pipeline_cls.lora_state_dict(
                motion_dir, weight_name=self.motion_lora_weight_name
            )
            transformer_state_dict = {
                f'{key.replace("transformer.", "")}': value
                for key, value in lora_state_dict.items()
                if key.startswith("transformer.")
            }
            if not transformer_state_dict:
                transformer_state_dict = lora_state_dict

            incompatible_keys = set_peft_model_state_dict(
                transformer, transformer_state_dict, adapter_name=adapter_name
            )
            if incompatible_keys is not None:
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter '{adapter_name}' produced unexpected keys: "
                        f"{unexpected_keys}"
                    )

        transformer.set_adapters(self.adapter_names, self.adapter_weights)
        self.__set_lora_trainable(transformer, self.trainable_adapter_names)

    @staticmethod
    def __motion_dir_name(motion_name: str, index: int) -> str:
        safe_name = "_".join(str(motion_name).strip().lower().replace("/", "_").split())
        return safe_name or f"motion_{index}"

    def __prepare_saving_loading_hooks(self, transformer_lora_config):
        # create custom saving & loading hooks so that `accelerator.save_state(...)` serializes in a nice format
        def save_model_hook(models, weights, output_dir):
            if self.accelerator.is_main_process:
                transformer_lora_layers_to_save = None

                for model in models:
                    if isinstance(
                        unwrap_model(self.accelerator, model),
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        model = unwrap_model(self.accelerator, model)
                        transformer_lora_layers_to_save = get_peft_model_state_dict(model)
                    else:
                        raise ValueError(f"Unexpected save model: {model.__class__}")

                    # make sure to pop weight so that corresponding model is not saved again
                    if weights:
                        weights.pop()

                self.components.pipeline_cls.save_lora_weights(
                    output_dir,
                    transformer_lora_layers=transformer_lora_layers_to_save,
                )

        def load_model_hook(models, input_dir):
            if not self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                while len(models) > 0:
                    model = models.pop()
                    if isinstance(
                        unwrap_model(self.accelerator, model),
                        type(unwrap_model(self.accelerator, self.components.transformer)),
                    ):
                        transformer_ = unwrap_model(self.accelerator, model)
                    else:
                        raise ValueError(
                            f"Unexpected save model: {unwrap_model(self.accelerator, model).__class__}"
                        )
            else:
                transformer_ = unwrap_model(
                    self.accelerator, self.components.transformer
                ).__class__.from_pretrained(self.args.model_path, subfolder="transformer")
                transformer_.add_adapter(transformer_lora_config)

            lora_state_dict = self.components.pipeline_cls.lora_state_dict(input_dir)
            transformer_state_dict = {
                f'{k.replace("transformer.", "")}': v
                for k, v in lora_state_dict.items()
                if k.startswith("transformer.")
            }
            incompatible_keys = set_peft_model_state_dict(
                transformer_, transformer_state_dict, adapter_name="default"
            )
            if incompatible_keys is not None:
                # check only for unexpected keys
                unexpected_keys = getattr(incompatible_keys, "unexpected_keys", None)
                if unexpected_keys:
                    logger.warning(
                        f"Loading adapter weights from state_dict led to unexpected keys not found in the model: "
                        f" {unexpected_keys}. "
                    )

        self.accelerator.register_save_state_pre_hook(save_model_hook)
        self.accelerator.register_load_state_pre_hook(load_model_hook)

    def __maybe_save_checkpoint(self, global_step: int, must_save: bool = False):
        if (
            self.accelerator.distributed_type == DistributedType.DEEPSPEED
            or self.accelerator.is_main_process
        ):
            if must_save or global_step % self.args.checkpointing_steps == 0:
                # for training
                save_path = get_intermediate_ckpt_path(
                    checkpointing_limit=self.args.checkpointing_limit,
                    step=global_step,
                    output_dir=self.args.output_dir,
                )
                self.accelerator.save_state(save_path, safe_serialization=True)
                if self.comet_experiment is not None and self.accelerator.is_main_process:
                    self.comet_experiment.log_metric("checkpoint_saved", 1, step=global_step)
                    self.comet_experiment.log_other("last_checkpoint_path", str(save_path))
                    if self.args.comet_log_checkpoints:
                        self.comet_experiment.log_asset_folder(str(save_path), log_file_name=True)
