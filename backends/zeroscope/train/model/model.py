# Standard library imports
import inspect
import math
import random
import logging

import numpy as np
import os
import sys
from typing import Dict, List, Optional, Tuple

# Third-party library imports
import torch
from tqdm.auto import tqdm
from accelerate import Accelerator
from accelerate.logging import get_logger

# Local imports
from train.utils.logging_utils import (
    create_logging,
    accelerate_set_verbose,
    create_output_folders,
)

from train.utils.dataset_utils import get_train_dataset, extend_datasets
from train.utils.training_utils import handle_cache_latents
from train.utils.model_utils import (
    load_primary_models,
    freeze_models,
    unet_and_text_g_c,
    handle_memory_attention,
    enforce_zero_terminal_snr,
    is_mixed_precision,
    cast_to_gpu_and_type,
)
from train.model.lora_setup import setup_lora_components
from train.model.lora_training import train_lora_unet
from train.model.comet_logger import CometLogger
from train.model.validation_runner import ValidationRunner
from train.model.checkpoint_manager import CheckpointManager

# Add parent directory to path for imports
parent_dir = os.path.dirname(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
)
if parent_dir not in sys.path:
    sys.path.append(parent_dir)

logger = get_logger(__name__, log_level="INFO")

# before_temporal_backward: step the spatial optimizer right after the spatial
#   backward, as in MotionDirector (Experiment 1).
# after_temporal_backward: keep only the spatial-loss gradients and step the
#   spatial optimizer after the temporal backward (Experiment 2).
SPATIAL_UPDATE_TIMINGS = ("before_temporal_backward", "after_temporal_backward")


class TextToVideoModel:
    """Text-to-Video fine-tuning model class"""

    def __init__(
        self,
        pretrained_model_path: str,
        output_dir: str,
        train_data: Dict,
        validation_data: Dict,
        spatial_lora_per_motion_class: bool = False,
        random_hflip_img: float = -1,
        extra_train_data: list = [],
        dataset_types: Tuple[str] = ("json"),
        validation_steps: int = 1000,
        trainable_modules: Tuple[str] = None,
        extra_unet_params=None,
        train_batch_size: int = 1,
        max_train_steps: int = 500,
        learning_rate: float = 5e-5,
        lr_scheduler: str = "constant",
        lr_warmup_steps: int = 0,
        adam_beta1: float = 0.9,
        adam_beta2: float = 0.999,
        adam_weight_decay: float = 1e-2,
        adam_epsilon: float = 1e-08,
        gradient_accumulation_steps: int = 1,
        gradient_checkpointing: bool = False,
        text_encoder_gradient_checkpointing: bool = False,
        checkpointing_steps: int = 500,
        resume_from_checkpoint: Optional[str] = None,
        resume_step: Optional[int] = None,
        mixed_precision: Optional[str] = "fp16",
        use_8bit_adam: bool = False,
        enable_xformers_memory_efficient_attention: bool = True,
        enable_torch_2_attn: bool = False,
        seed: Optional[int] = 42,
        use_offset_noise: bool = False,
        rescale_schedule: bool = False,
        offset_noise_strength: float = 0.1,
        extend_dataset: bool = False,
        cache_latents: bool = False,
        cached_latent_dir=None,
        use_unet_lora: bool = False,
        unet_lora_modules: Tuple[str] = [],
        text_encoder_lora_modules: Tuple[str] = [],
        save_pretrained_model: bool = True,
        lora_rank: int = 16,
        lora_path: str = "",
        lora_unet_dropout: float = 0.1,
        logger_type: str = "tensorboard",
        disable_comet: bool = False,
        save_preview: bool = False,
        clip_similarity_temperature: float = 1.0,
        clip_top_k: int = 0,
        # CLIP backend settings (hf or openclip). See train/utils/clip_similarity.py for details
        clip_backend: str = "hf",
        clip_model_name: Optional[str] = None,
        clip_pretrained: Optional[str] = None,
        # Joint spatial/temporal update. See "ZeroScope training options" in README.md.
        spatial_lora_in_temporal_loss: bool = True,
        spatial_update_timing: str = "before_temporal_backward",
        # V2VBench metrics computed at validation; None runs all of them.
        evaluation_metrics: Optional[List[str]] = None,
        **kwargs,
    ):
        # Store all parameters as instance variables

        *_, config = inspect.getargvalues(inspect.currentframe())
        self.config = config
        self.pretrained_model_path = pretrained_model_path
        self.output_dir = output_dir
        self.train_data = train_data
        self.validation_data = validation_data
        self.spatial_lora_per_motion_class = spatial_lora_per_motion_class

        self.random_hflip_img = random_hflip_img
        self.extra_train_data = extra_train_data
        self.dataset_types = dataset_types
        self.validation_steps = validation_steps
        self.trainable_modules = trainable_modules
        self.extra_unet_params = extra_unet_params
        self.train_batch_size = train_batch_size
        self.max_train_steps = max_train_steps
        self.learning_rate = learning_rate
        self.lr_scheduler = lr_scheduler
        self.lr_warmup_steps = lr_warmup_steps
        self.adam_beta1 = adam_beta1
        self.adam_beta2 = adam_beta2
        self.adam_weight_decay = adam_weight_decay
        self.adam_epsilon = adam_epsilon
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.gradient_checkpointing = gradient_checkpointing
        self.text_encoder_gradient_checkpointing = text_encoder_gradient_checkpointing
        self.checkpointing_steps = checkpointing_steps
        self.resume_from_checkpoint = resume_from_checkpoint
        self.resume_step = resume_step
        self.mixed_precision = mixed_precision
        self.use_8bit_adam = use_8bit_adam
        self.enable_xformers_memory_efficient_attention = (
            enable_xformers_memory_efficient_attention
        )
        self.enable_torch_2_attn = enable_torch_2_attn
        self.seed = seed
        self._set_training_seed()
        self.use_offset_noise = use_offset_noise
        self.rescale_schedule = rescale_schedule
        self.offset_noise_strength = offset_noise_strength
        self.extend_dataset = extend_dataset
        self.cache_latents = cache_latents
        self.cached_latent_dir = cached_latent_dir
        self.use_unet_lora = use_unet_lora
        self.unet_lora_modules = unet_lora_modules
        self.text_encoder_lora_modules = text_encoder_lora_modules
        self.save_pretrained_model = save_pretrained_model
        self.lora_rank = lora_rank
        self.lora_path = lora_path
        self.lora_unet_dropout = lora_unet_dropout
        self.logger_type = logger_type
        self.disable_comet = disable_comet
        self.save_preview = save_preview
        self.clip_similarity_temperature = clip_similarity_temperature
        self.clip_top_k = clip_top_k
        # CLIP backend settings (hf or openclip)
        self.clip_backend = clip_backend
        self.clip_model_name = clip_model_name
        self.clip_pretrained = clip_pretrained

        if spatial_update_timing not in SPATIAL_UPDATE_TIMINGS:
            raise ValueError(
                f"spatial_update_timing must be one of {SPATIAL_UPDATE_TIMINGS}, "
                f"got {spatial_update_timing!r}"
            )

        self.spatial_lora_in_temporal_loss = spatial_lora_in_temporal_loss
        self.spatial_update_timing = spatial_update_timing
        self.kwargs = kwargs

        # Initialize components
        self._setup_accelerator()
        self._setup_logging()
        self._setup_output_folders()
        self._load_models()
        self._setup_training_components()
        self._setup_data_loader()
        self._prepare_models()
        self._setup_scheduler()
        self._calculate_training_steps()
        self._init_trackers()

        # Initialize loss tracking for validation
        self.temporal_loss_history = []  # Temporal loss per accumulation step
        self.train_loss_history = []  # Train loss after gradient accumulation

        # Initialize evaluator for validation (reused across validations to avoid memory leaks)
        self.evaluator = None
        self.evaluation_metrics = list(evaluation_metrics or [
            "aesthetic_score",
            "clip_consistency",
            "dino_consistency",
            "clip_text_alignment",
            "pick_score",
            "viclip_text_alignment",
        ])

        # Instantiate helper objects
        config_dict = {k: v for k, v in self.config.items() if k != "self"}
        self.comet_logger = CometLogger(
            config_dict=config_dict,
            disable_comet=self.disable_comet,
            output_dir=self.output_dir,
        )
        self.comet_logger.add_dataset_tags(self.dataset_types)

        self.validation_runner = ValidationRunner(
            accelerator=self.accelerator,
            unet=self.unet,
            text_encoder=self.text_encoder,
            vae=self.vae,
            noise_scheduler=self.noise_scheduler,
            pretrained_model_path=self.pretrained_model_path,
            output_dir=self.output_dir,
            validation_data=self.validation_data,
            train_data=self.train_data,
            is_motion_dataset=self.is_motion_dataset,
            verb_dictionary=self.verb_dictionary,
            target_verb=self.target_verb,
            similarity_weights=self.similarity_weights,
            spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
            clip_similarity_temperature=self.clip_similarity_temperature,
            clip_top_k=self.clip_top_k,
            gradient_checkpointing=self.gradient_checkpointing,
            text_encoder_gradient_checkpointing=self.text_encoder_gradient_checkpointing,
            checkpointing_steps=self.checkpointing_steps,
            comet_logger=self.comet_logger,
            evaluation_metrics=self.evaluation_metrics,
            # CLIP backend settings (hf or openclip)
            clip_backend=self.clip_backend,
            clip_model_name=self.clip_model_name,
            clip_pretrained=self.clip_pretrained,
        )

        # Precompute similarity weights now that validation_runner is available
        if self.is_motion_dataset and self.target_verb:
            self.similarity_weights = self.validation_runner.precompute_similarity_weights()
            self.validation_runner.similarity_weights = self.similarity_weights

        self.checkpoint_manager = CheckpointManager(
            accelerator=self.accelerator,
            pretrained_model_path=self.pretrained_model_path,
            output_dir=self.output_dir,
            unet=self.unet,
            text_encoder=self.text_encoder,
            vae=self.vae,
            lora_managers_spatial=self.lora_managers_spatial,
            lora_manager_temporal=self.lora_manager_temporal,
            unet_lora_modules=self.unet_lora_modules,
            text_encoder_lora_modules=self.text_encoder_lora_modules,
            save_pretrained_model=self.save_pretrained_model,
            is_motion_dataset=self.is_motion_dataset,
            verb_dictionary=self.verb_dictionary,
            target_verb=self.target_verb,
            video_to_verb_mapping=self.video_to_verb_mapping,
            spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
            spatial_lora_num=self.spatial_lora_num,
            checkpointing_steps=self.checkpointing_steps,
            validation_runner=self.validation_runner,
            comet_logger=self.comet_logger,
        )

    def _set_training_seed(self):
        """Set global RNG seeds before model, data, and LoRA initialization."""
        if self.seed is None:
            return
        seed = int(self.seed)
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)

    def _setup_accelerator(self):
        """Setup accelerator"""
        self.accelerator = Accelerator(
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            mixed_precision=self.mixed_precision,
            log_with=self.logger_type,
            project_dir=self.output_dir,
        )

    def _setup_logging(self):
        """Setup logging"""
        create_logging(logging, logger, self.accelerator)
        accelerate_set_verbose(self.accelerator)

    def _setup_output_folders(self):
        """Setup output folders"""
        if self.accelerator.is_main_process:
            self.output_dir = create_output_folders(self.output_dir, self.config)

    def _load_models(self):
        """Load primary models"""
        self.noise_scheduler, self.tokenizer, self.text_encoder, self.vae, self.unet = (
            load_primary_models(self.pretrained_model_path)
        )

        # Freeze models
        freeze_models([self.vae, self.text_encoder, self.unet])

        # Handle memory attention
        handle_memory_attention(
            self.enable_xformers_memory_efficient_attention,
            self.enable_torch_2_attn,
            self.unet,
        )

    def _setup_training_components(self):
        """Setup training datasets and LoRA components"""
        # Add the preview-saving parameters to train_data
        train_data_with_preview = self.train_data.copy()
        if self.save_preview:
            train_data_with_preview["save_preview"] = True
            # If the preview directory is not specified, default to output_dir/preview
            if "preview_dir" not in train_data_with_preview:
                train_data_with_preview["preview_dir"] = (
                    None  # If None, output_dir/preview is used
                )

        # Get training datasets
        self.train_datasets = get_train_dataset(
            self.dataset_types, train_data_with_preview, self.tokenizer
        )

        # Set output_dir on the datasets
        self._set_dataset_output_dir()

        # Process extra training data
        try:
            if self.extra_train_data is not None and len(self.extra_train_data) > 0:
                for dataset in self.extra_train_data:
                    d_t, t_d = dataset["dataset_types"], dataset["train_data"]
                    self.train_datasets += get_train_dataset(d_t, t_d, self.tokenizer)
        except Exception as e:
            print(f"Could not process extra train datasets due to an error : {e}")

        # Extend datasets if needed
        attrs = ["train_data", "frames", "image_dir", "video_files"]
        extend_datasets(self.train_datasets, attrs, extend=self.extend_dataset)

        # Process datasets
        if len(self.train_datasets) == 1:
            self.train_dataset = self.train_datasets[0]
        else:
            self.train_dataset = torch.utils.data.ConcatDataset(self.train_datasets)

        # Check if this is a motion dataset
        self.is_motion_dataset = False
        self.verb_dictionary = None
        self.target_verb = None
        self.similarity_weights = None  # Similarity weights target_verb -> verb_dictionary
        self.video_to_verb_mapping = None  # video index -> (verb_name, index_within_verb)

        # Single Motion Dataset
        if (
            hasattr(self.train_dataset, "__getname__")
            and self.train_dataset.__getname__() == "motions"
        ):
            self.is_motion_dataset = True
            self.verb_dictionary = self.train_dataset.verb_dictionary
            self.target_verb = self.train_dataset.target_verb
            # Build video_to_verb_mapping from verb_video_files
            if hasattr(self.train_dataset, "verb_video_files"):
                self.video_to_verb_mapping = []
                for verb in self.verb_dictionary:
                    if verb in self.train_dataset.verb_video_files:
                        num_videos = len(self.train_dataset.verb_video_files[verb])
                        for i in range(num_videos):
                            self.video_to_verb_mapping.append((verb, i))
                # Also add target_verb videos
                if hasattr(self.train_dataset, "target_verb_video_files"):
                    for target in self.target_verb:
                        if target in self.train_dataset.target_verb_video_files:
                            num_videos = len(self.train_dataset.target_verb_video_files[target])
                            for i in range(num_videos):
                                self.video_to_verb_mapping.append((target, i))
            # Similarity weights will be computed after validation_runner is created
        # Multiple Datasets
        elif hasattr(self.train_dataset, "datasets"):
            # For ConcatDataset, check if any dataset is motion
            for dataset in self.train_dataset.datasets:
                if (
                    hasattr(dataset, "__getname__")
                    and dataset.__getname__() == "motions"
                ):
                    self.is_motion_dataset = True
                    self.verb_dictionary = dataset.verb_dictionary
                    self.target_verb = dataset.target_verb
                    # Build video_to_verb_mapping from verb_video_files
                    if hasattr(dataset, "verb_video_files"):
                        self.video_to_verb_mapping = []
                        for verb in self.verb_dictionary:
                            if verb in dataset.verb_video_files:
                                num_videos = len(dataset.verb_video_files[verb])
                                for i in range(num_videos):
                                    self.video_to_verb_mapping.append((verb, i))
                        # Also add target_verb videos
                        if hasattr(dataset, "target_verb_video_files"):
                            for target in self.target_verb:
                                if target in dataset.target_verb_video_files:
                                    num_videos = len(dataset.target_verb_video_files[target])
                                    for i in range(num_videos):
                                        self.video_to_verb_mapping.append((target, i))
                    # Similarity weights will be computed after validation_runner is created
                    break


        # Setup LoRA components
        extra_text_encoder_params = (
            self.extra_unet_params if self.extra_unet_params is not None else {}
        )

        # Log Dataset and LoRA Configuration
        print(f"\n{'='*20} Dataset and LoRA Configuration {'='*20}")

        # Identify dataset object
        dataset = None
        if hasattr(self.train_dataset, "verb_video_files"):
            dataset = self.train_dataset
        elif hasattr(self.train_dataset, "datasets"):
                for ds in self.train_dataset.datasets:
                    if hasattr(ds, "verb_video_files"):
                        dataset = ds
                        break

        # Dataset Statistics
        print(f"\n[Dataset Statistics]")
        if self.verb_dictionary:
            print(f"  Verb Dictionary (Classes): {len(self.verb_dictionary)}")
            print(f"  Target Verbs (Classes): {len(self.target_verb) if self.target_verb else 0}")

            # Helper to safely retrieve keys/values from dataset attributes
            def safe_len(attr):
                val = getattr(dataset, attr, {})
                return sum(len(x) for x in val.values()) if val else 0

            # Count videos Breakdown
            total_videos = len(self.train_dataset)

            if dataset is not None:
                print(f"  Training Videos Breakdown:")
                print(f"    - Verb Dictionary: {safe_len('verb_video_files')}")
                print(f"    - Target Verbs: {safe_len('target_verb_video_files')}")
            print(f"  Total Training Videos: {total_videos}")

            if self.is_motion_dataset:
                print("  Dataset Type: Motion Dataset")
        else:
            print(f"  Dataset Type: Single/Few Video (No verb dictionary)")
            print(f"  Total Training Videos: {len(self.train_dataset)}")

        # LoRA Configuration
        print(f"\n[LoRA Configuration]")
        print(f"  Use UNet LoRA: {self.use_unet_lora}")
        print(f"  LoRA Rank: {self.lora_rank}")
        print(f"  Spatial LoRA per Motion Class: {self.spatial_lora_per_motion_class}")

        # Calculate expected LoRA counts
        expected_temporal_loras = len(self.verb_dictionary) if self.verb_dictionary else 0

        print(f"  Temporal LoRA Count: {expected_temporal_loras}")

        if self.spatial_lora_per_motion_class:
            # One spatial LoRA per verb class (verb dictionary + target verbs)
            num_verb = len(self.verb_dictionary) if self.verb_dictionary else 0
            num_target = len(self.target_verb) if self.target_verb else 0

            print(f"  Spatial LoRA Count Breakdown:")
            print(f"    - Verb Dictionary: {num_verb}")
            print(f"    - Target Verbs: {num_target}")
            print(f"    - Total: {num_verb + num_target} (Per Verb Class)")
        else:
            # One spatial LoRA per video
            expected_spatial_loras = len(self.train_dataset)
            print(f"  Spatial LoRA Count: {expected_spatial_loras} (Per Video)")

        print(f"\n{'='*72}\n")

        (
            self.lora_manager_temporal,
            self.unet_lora_params_temporal,
            self.unet_negation_temporal,
            self.optimizer_temporal,
            self.lr_scheduler_temporal,
            self.lora_managers_spatial,
            self.unet_lora_params_spatial_list,
            self.optimizer_spatial_list,
            self.lr_scheduler_spatial_list,
            self.unet_negation_all,
            self.spatial_lora_num,
        ) = setup_lora_components(
            unet=self.unet,
            spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
            train_dataset=self.train_dataset,
            use_unet_lora=self.use_unet_lora,
            lora_unet_dropout=self.lora_unet_dropout,
            lora_path=self.lora_path,
            lora_rank=self.lora_rank,
            learning_rate=self.learning_rate,
            extra_unet_params=extra_text_encoder_params,
            adam_beta1=self.adam_beta1,
            adam_beta2=self.adam_beta2,
            adam_weight_decay=self.adam_weight_decay,
            adam_epsilon=self.adam_epsilon,
            lr_scheduler=self.lr_scheduler,
            lr_warmup_steps=self.lr_warmup_steps,
            gradient_accumulation_steps=self.gradient_accumulation_steps,
            max_train_steps=self.max_train_steps,
            use_8bit_adam=self.use_8bit_adam,
        )


    def _setup_data_loader(self):
        """Setup data loader and handle cache latents"""
        self.train_dataloader = torch.utils.data.DataLoader(
            self.train_dataset, batch_size=self.train_batch_size, shuffle=False
        )

        # Handle cache latents
        cached_data_loader = handle_cache_latents(
            self.cache_latents,
            self.output_dir,
            self.train_dataloader,
            self.train_batch_size,
            self.vae,
            self.unet,
            self.pretrained_model_path,
            self.validation_data.noise_prior,
            self.cached_latent_dir,
        )

        if cached_data_loader is not None:
            self.train_dataloader = cached_data_loader

    def _prepare_models(self):
        """Prepare models with accelerator"""
        (
            self.unet,
            self.optimizer_spatial_list,
            self.optimizer_temporal,
            self.train_dataloader,
            self.lr_scheduler_spatial_list,
            self.lr_scheduler_temporal,
            self.text_encoder,
        ) = self.accelerator.prepare(
            self.unet,
            self.optimizer_spatial_list,
            self.optimizer_temporal,
            self.train_dataloader,
            self.lr_scheduler_spatial_list,
            self.lr_scheduler_temporal,
            self.text_encoder,
        )

        # Setup gradient checkpointing
        unet_and_text_g_c(
            self.unet,
            self.text_encoder,
            self.gradient_checkpointing,
            self.text_encoder_gradient_checkpointing,
        )

        # Enable VAE slicing for memory efficiency
        self.vae.enable_slicing()

        # Cast models to appropriate dtype and GPU
        weight_dtype = is_mixed_precision(self.accelerator)
        models_to_cast = [self.text_encoder, self.vae]
        cast_to_gpu_and_type(models_to_cast, self.accelerator, weight_dtype)

    def _setup_scheduler(self):
        """Setup noise scheduler"""
        if not self.use_offset_noise and self.rescale_schedule:
            self.noise_scheduler.betas = enforce_zero_terminal_snr(
                self.noise_scheduler.betas
            )

    def _calculate_training_steps(self):
        """Calculate training steps"""
        self.num_update_steps_per_epoch = math.ceil(
            len(self.train_dataloader) / self.gradient_accumulation_steps
        )
        self.num_train_epochs = math.ceil(
            self.max_train_steps / self.num_update_steps_per_epoch
        )

    def _init_trackers(self):
        """Initialize trackers"""
        if self.accelerator.is_main_process:
            self.accelerator.init_trackers("text2video-fine-tune")

    def train(self):
        """Main training loop"""
        # Training setup
        total_batch_size = (
            self.train_batch_size
            * self.accelerator.num_processes
            * self.gradient_accumulation_steps
        )

        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(self.train_dataset)}")
        logger.info(f"  Num Epochs = {self.num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {self.train_batch_size}")
        logger.info(
            f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}"
        )
        logger.info(
            f"  Gradient Accumulation steps = {self.gradient_accumulation_steps}"
        )
        logger.info(f"  Total optimization steps = {self.max_train_steps}")

        global_step = 0
        first_epoch = 0

        # Run initial validation before training starts
        # logger.info("***** Running initial validation (step 0) *****")
        # first_batch = next(iter(self.train_dataloader))
        # first_text_prompt = (
        #     first_batch["text_prompt"][0] if "text_prompt" in first_batch else ""
        # )
        # self._run_validation(global_step, first_batch, first_text_prompt)

        # Progress bar
        progress_bar = tqdm(
            range(global_step, self.max_train_steps),
            disable=not self.accelerator.is_local_main_process,
        )
        progress_bar.set_description("Steps")

        # Training loop
        for epoch in range(first_epoch, self.num_train_epochs):
            train_loss_spatial = 0.0
            train_loss_temporal = 0.0

            for step, batch in enumerate(self.train_dataloader):
                # Skip steps if resuming from checkpoint
                if (
                    self.resume_from_checkpoint
                    and epoch == first_epoch
                    and step < self.resume_step
                ):
                    if step % self.gradient_accumulation_steps == 0:
                        progress_bar.update(1)
                    continue

                global_step = self.train_step(
                    step,
                    batch,
                    global_step,
                    progress_bar,
                    train_loss_spatial,
                    train_loss_temporal,
                )

                # Check if training is complete
                if global_step >= self.max_train_steps:
                    break

            # Check if training is complete
            if global_step >= self.max_train_steps:
                break

        # Save final model
        self.checkpoint_manager.save_final_model(global_step)
        self.accelerator.end_training()

        # End Comet experiment
        self.comet_logger.end()

    def train_step(
        self,
        step,
        batch,
        global_step,
        progress_bar,
        train_loss_spatial,
        train_loss_temporal,
    ):
        """Train for one step"""
        with (
            self.accelerator.accumulate(self.unet),
            self.accelerator.accumulate(self.text_encoder),
        ):
            text_prompt = batch["text_prompt"][0]

            # Pass the step information to the datasets (for saving previews)
            self._update_dataset_steps(step, global_step)

            # Setup masking
            mask_temporal_lora, mask_spatial_lora = self._setup_masking()

            # Forward and backward pass
            loss_spatial, loss_temporal = self._forward_backward_pass(
                step, batch, global_step, mask_spatial_lora, mask_temporal_lora
            )

            # Gather losses for logging
            train_loss_spatial, train_loss_temporal = self._gather_losses(
                loss_spatial,
                loss_temporal,
                mask_spatial_lora,
                mask_temporal_lora,
                train_loss_spatial,
                train_loss_temporal,
            )

        # Check if accelerator performed optimization step
        if self.accelerator.sync_gradients:
            progress_bar.update(1)
            global_step += 1
            self.comet_logger.log_metrics({"train/train_loss": train_loss_temporal}, global_step)
            self.train_loss_history.append(train_loss_temporal)
            train_loss_temporal = 0.0

            # Checkpoint and validation
            self.temporal_loss_history, self.train_loss_history = (
                self.checkpoint_manager.checkpoint_and_validation(
                    global_step,
                    batch,
                    text_prompt,
                    self.temporal_loss_history,
                    self.train_loss_history,
                    self.validation_steps,
                    self.validation_data,
                )
            )

        # Log temporal loss
        if loss_temporal is not None:
            # Log each accumulation step individually
            accumulation_step = step % self.gradient_accumulation_steps
            temporal_loss_value = loss_temporal.detach().item()
            self.comet_logger.log_metrics(
                {"train/temporal_loss": temporal_loss_value},
                global_step * self.gradient_accumulation_steps + accumulation_step,
            )
            self.temporal_loss_history.append(temporal_loss_value)

        return global_step

    def _set_dataset_output_dir(self):
        """Set output_dir on the datasets"""
        # Set output_dir on each dataset in train_datasets
        for dataset in self.train_datasets:
            if hasattr(dataset, "output_dir"):
                dataset.output_dir = self.output_dir

    def _update_dataset_steps(self, step, global_step):
        """Pass the step information to the datasets (for saving previews)"""
        # Set the step information on each dataset in train_datasets
        for dataset in self.train_datasets:
            if hasattr(dataset, "current_step"):
                dataset.current_step = step
            if hasattr(dataset, "current_global_step"):
                dataset.current_global_step = global_step

    def _setup_masking(self):
        """Setup masking for LoRA training"""
        # For motion dataset, always train temporal LoRA (one per motion class)
        if self.is_motion_dataset:
            mask_temporal_lora = False
        else:
            mask_temporal_lora = True
        mask_spatial_lora = random.uniform(0, 1) < 0.2 and not mask_temporal_lora
        return mask_temporal_lora, mask_spatial_lora

    @staticmethod
    def _first_batch_value(value):
        """Extract the scalar value used by train_lora_unet from a collated batch field."""
        if isinstance(value, (list, tuple)):
            return value[0]
        if hasattr(value, "item"):
            return value.item() if value.numel() == 1 else str(value[0])
        return value

    def _resolve_spatial_lora_index(self, batch, step):
        """Return the Spatial LoRA index that was enabled during the forward pass."""
        if self.spatial_lora_num == 1:
            return 0

        if self.spatial_lora_per_motion_class and self.is_motion_dataset:
            selected_verb = self._first_batch_value(batch.get("selected_verb", None))

            all_classes = list(self.verb_dictionary) if self.verb_dictionary else []
            if self.target_verb:
                all_classes.extend(self.target_verb)

            if selected_verb in all_classes:
                return all_classes.index(selected_verb)

        return step % self.spatial_lora_num

    def _motion_batch_values(self, batch):
        selected_verb = self._first_batch_value(batch.get("selected_verb", None))
        is_target = self._first_batch_value(batch.get("is_target_verb", False))
        return selected_verb, bool(is_target)

    def _resolve_temporal_lora_indices(self, batch, step):
        if not (self.is_motion_dataset and isinstance(self.optimizer_temporal, list)):
            return []

        selected_verb, is_target = self._motion_batch_values(batch)
        if (
            is_target
            and self.similarity_weights is not None
            and selected_verb in self.similarity_weights
        ):
            weights = self.similarity_weights[selected_verb]
            return [
                verb_idx
                for verb_idx, verb in enumerate(self.verb_dictionary)
                if verb in weights and verb_idx < len(self.optimizer_temporal)
            ]

        if selected_verb and selected_verb in self.verb_dictionary:
            return [self.verb_dictionary.index(selected_verb)]

        return [step % len(self.optimizer_temporal)]

    @staticmethod
    def _optimizer_params(optimizer):
        for group in optimizer.param_groups:
            for param in group.get("params", []):
                yield param

    @staticmethod
    def _loss_value(loss):
        if loss is None:
            return None
        return float(loss.detach().float().item())

    def _nan_context(
        self,
        batch,
        step,
        global_step,
        spatial_lora_idx=None,
        loss_spatial=None,
        loss_temporal=None,
    ):
        selected_verb, is_target = self._motion_batch_values(batch)
        weights_top = None
        if (
            is_target
            and self.similarity_weights is not None
            and selected_verb in self.similarity_weights
        ):
            weights_top = sorted(
                self.similarity_weights[selected_verb].items(),
                key=lambda item: item[1],
                reverse=True,
            )[:5]
        return (
            f"global_step={global_step} step={step} "
            f"selected_verb={selected_verb!r} is_target_verb={is_target} "
            f"spatial_lora_idx={spatial_lora_idx} "
            f"spatial_lora_per_motion_class={self.spatial_lora_per_motion_class} "
            f"loss_spatial={self._loss_value(loss_spatial)} "
            f"loss_temporal={self._loss_value(loss_temporal)} "
            f"temporal_weights_top={weights_top}"
        )

    def _assert_loss_finite(self, loss, name, batch, step, global_step, spatial_lora_idx):
        if loss is not None and not torch.isfinite(loss.detach()).all():
            context = self._nan_context(
                batch,
                step,
                global_step,
                spatial_lora_idx=spatial_lora_idx,
                loss_spatial=loss if name == "loss_spatial" else None,
                loss_temporal=loss if name == "loss_temporal" else None,
            )
            logger.error("Non-finite %s detected before backward: %s", name, context)
            raise FloatingPointError(
                f"Non-finite {name} detected before backward: {context}"
            )

    def _optimizer_grads_finite(
        self,
        optimizer,
        name,
        batch,
        step,
        global_step,
        spatial_lora_idx,
        loss_spatial,
        loss_temporal,
    ):
        for param_idx, param in enumerate(self._optimizer_params(optimizer)):
            if param.grad is not None and not torch.isfinite(param.grad.detach()).all():
                context = self._nan_context(
                    batch,
                    step,
                    global_step,
                    spatial_lora_idx=spatial_lora_idx,
                    loss_spatial=loss_spatial,
                    loss_temporal=loss_temporal,
                )
                # fp16 gradients can overflow. Skip this update, as a gradient
                # scaler would, instead of stopping the run.
                logger.warning(
                    "Non-finite gradient in %s param_idx=%s; skipping this update: %s",
                    name,
                    param_idx,
                    context,
                )
                return False
        return True

    def _assert_optimizer_params_finite(
        self,
        optimizer,
        name,
        batch,
        step,
        global_step,
        spatial_lora_idx,
        loss_spatial,
        loss_temporal,
    ):
        for param_idx, param in enumerate(self._optimizer_params(optimizer)):
            if not torch.isfinite(param.detach()).all():
                context = self._nan_context(
                    batch,
                    step,
                    global_step,
                    spatial_lora_idx=spatial_lora_idx,
                    loss_spatial=loss_spatial,
                    loss_temporal=loss_temporal,
                )
                logger.error(
                    "Non-finite parameter in %s param_idx=%s after optimizer step: %s",
                    name,
                    param_idx,
                    context,
                )
                raise FloatingPointError(
                    f"Non-finite parameter in {name} param_idx={param_idx}: {context}"
                )

    def _clone_optimizer_grads(self, optimizer):
        cloned_grads = []
        for param in self._optimizer_params(optimizer):
            cloned_grads.append(
                None if param.grad is None else param.grad.detach().clone()
            )
        return cloned_grads

    def _restore_optimizer_grads(self, optimizer, cloned_grads):
        for param, grad in zip(self._optimizer_params(optimizer), cloned_grads):
            param.grad = None if grad is None else grad.clone()

    def _warn_if_optimizer_grads_changed(
        self,
        optimizer,
        cloned_grads,
        name,
        batch,
        step,
        global_step,
        spatial_lora_idx,
        loss_spatial,
        loss_temporal,
    ):
        for param_idx, (param, saved_grad) in enumerate(
            zip(self._optimizer_params(optimizer), cloned_grads)
        ):
            current_grad = param.grad
            if current_grad is None:
                continue
            if not torch.isfinite(current_grad.detach()).all():
                context = self._nan_context(
                    batch,
                    step,
                    global_step,
                    spatial_lora_idx=spatial_lora_idx,
                    loss_spatial=loss_spatial,
                    loss_temporal=loss_temporal,
                )
                logger.warning(
                    "Non-finite gradient leaked into %s param_idx=%s after temporal backward; "
                    "restoring spatial-only gradients: %s",
                    name,
                    param_idx,
                    context,
                )
                return
            if saved_grad is None:
                if current_grad.detach().abs().max().item() > 0:
                    logger.debug(
                        "Temporal backward wrote gradient into %s param_idx=%s; "
                        "restoring spatial-only gradients",
                        name,
                        param_idx,
                    )
                    return
            elif not torch.allclose(
                current_grad.detach(), saved_grad, rtol=1e-4, atol=1e-6
            ):
                logger.debug(
                    "Temporal backward modified %s param_idx=%s; restoring spatial-only gradients",
                    name,
                    param_idx,
                )
                return

    def _step_spatial_optimizer(self, spatial_optimizer, nan_context):
        """Update the active spatial LoRA, skipping a non-finite gradient."""
        if not self._optimizer_grads_finite(
            spatial_optimizer,
            "spatial_lora",
            *nan_context,
        ):
            return

        spatial_optimizer.step()

        self._assert_optimizer_params_finite(
            spatial_optimizer,
            "spatial_lora",
            *nan_context,
        )

    def _forward_backward_pass(
        self, step, batch, global_step, mask_spatial_lora, mask_temporal_lora
    ):
        """Perform forward and backward pass"""
        # Zero gradients
        for optimizer_spatial in self.optimizer_spatial_list:
            optimizer_spatial.zero_grad(set_to_none=True)

        if self.optimizer_temporal is not None:
            if self.is_motion_dataset and isinstance(self.optimizer_temporal, list):
                # For motion dataset, zero grad for all temporal optimizers
                for optimizer_temporal in self.optimizer_temporal:
                    optimizer_temporal.zero_grad(set_to_none=True)
            else:
                # For regular dataset, zero grad for single temporal optimizer
                self.optimizer_temporal.zero_grad(set_to_none=True)

        # Forward pass
        with self.accelerator.autocast():
            # Calculate temporal_lora_num for motion dataset
            temporal_lora_num = None
            if self.is_motion_dataset and hasattr(
                self.train_dataset, "verb_dictionary"
            ):
                temporal_lora_num = len(self.train_dataset.verb_dictionary)

            loss_spatial, loss_temporal, _, _ = train_lora_unet(
                batch=batch,
                step=step,
                unet=self.unet,
                vae=self.vae,
                text_encoder=self.text_encoder,
                noise_scheduler=self.noise_scheduler,
                global_step=global_step,
                trainable_modules=self.trainable_modules,
                unet_negation_all=self.unet_negation_all,
                cache_latents=self.cache_latents,
                use_offset_noise=self.use_offset_noise,
                rescale_schedule=self.rescale_schedule,
                offset_noise_strength=self.offset_noise_strength,
                spatial_lora_num=self.spatial_lora_num,
                random_hflip_img=self.random_hflip_img,
                mask_spatial_lora=mask_spatial_lora,
                mask_temporal_lora=mask_temporal_lora,
                is_motion_dataset=self.is_motion_dataset,
                temporal_lora_num=temporal_lora_num,
                verb_dictionary=self.verb_dictionary,
                target_verb=self.target_verb,
                similarity_weights=self.similarity_weights,
                spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
                spatial_lora_in_temporal_loss=self.spatial_lora_in_temporal_loss,
                **self.kwargs,
            )

        spatial_lora_idx = None
        if not mask_spatial_lora:
            spatial_lora_idx = self._resolve_spatial_lora_index(batch, step)
            self._assert_loss_finite(
                loss_spatial,
                "loss_spatial",
                batch,
                step,
                global_step,
                spatial_lora_idx,
            )

        train_temporal = not mask_temporal_lora and self.is_motion_dataset
        if train_temporal:
            self._assert_loss_finite(
                loss_temporal,
                "loss_temporal",
                batch,
                step,
                global_step,
                spatial_lora_idx,
            )

        spatial_optimizer = None
        spatial_only_grads = None
        update_spatial_before_temporal = (
            self.spatial_update_timing == "before_temporal_backward"
        )
        nan_context = (
            batch,
            step,
            global_step,
            spatial_lora_idx,
            loss_spatial,
            loss_temporal,
        )

        # The spatial loss is always backpropagated first.
        if not mask_spatial_lora:
            spatial_optimizer = self.optimizer_spatial_list[spatial_lora_idx]
            self.accelerator.backward(loss_spatial, retain_graph=train_temporal)

            if update_spatial_before_temporal:
                self._step_spatial_optimizer(spatial_optimizer, nan_context)
            else:
                # The temporal backward below may add gradients to the spatial
                # LoRA. Keep a copy so that only the spatial loss updates it.
                spatial_only_grads = self._clone_optimizer_grads(spatial_optimizer)

        if train_temporal:
            self.accelerator.backward(loss_temporal)

        temporal_lora_indices = self._resolve_temporal_lora_indices(batch, step)

        if not mask_spatial_lora and not update_spatial_before_temporal:
            self._warn_if_optimizer_grads_changed(
                spatial_optimizer,
                spatial_only_grads,
                "spatial_lora",
                *nan_context,
            )
            self._restore_optimizer_grads(spatial_optimizer, spatial_only_grads)
            self._step_spatial_optimizer(spatial_optimizer, nan_context)

        if train_temporal:
            if isinstance(self.optimizer_temporal, list):
                for verb_idx in temporal_lora_indices:
                    optimizer_temporal = self.optimizer_temporal[verb_idx]
                    if not self._optimizer_grads_finite(
                        optimizer_temporal,
                        f"temporal_lora[{verb_idx}]",
                        batch,
                        step,
                        global_step,
                        spatial_lora_idx,
                        loss_spatial,
                        loss_temporal,
                    ):
                        continue
                    optimizer_temporal.step()
                    self._assert_optimizer_params_finite(
                        optimizer_temporal,
                        f"temporal_lora[{verb_idx}]",
                        batch,
                        step,
                        global_step,
                        spatial_lora_idx,
                        loss_spatial,
                        loss_temporal,
                    )
            elif self.optimizer_temporal is not None and self._optimizer_grads_finite(
                self.optimizer_temporal,
                "temporal_lora",
                batch,
                step,
                global_step,
                spatial_lora_idx,
                loss_spatial,
                loss_temporal,
            ):
                self.optimizer_temporal.step()
                self._assert_optimizer_params_finite(
                    self.optimizer_temporal,
                    "temporal_lora",
                    batch,
                    step,
                    global_step,
                    spatial_lora_idx,
                    loss_spatial,
                    loss_temporal,
                )

        # Update learning rate schedulers after optimizer steps.
        if not mask_spatial_lora:
            self.lr_scheduler_spatial_list[spatial_lora_idx].step()

        if train_temporal and self.lr_scheduler_temporal is not None:
            if isinstance(self.lr_scheduler_temporal, list):
                for verb_idx in temporal_lora_indices:
                    self.lr_scheduler_temporal[verb_idx].step()
            else:
                self.lr_scheduler_temporal.step()

        return loss_spatial, loss_temporal

    def _gather_losses(
        self,
        loss_spatial,
        loss_temporal,
        mask_spatial_lora,
        mask_temporal_lora,
        train_loss_spatial,
        train_loss_temporal,
    ):
        """Gather losses for logging"""
        if not mask_spatial_lora:
            avg_loss_spatial = self.accelerator.gather(
                loss_spatial.repeat(self.train_batch_size)
            ).mean()
            train_loss_spatial += (
                avg_loss_spatial.item() / self.gradient_accumulation_steps
            )

        if not mask_temporal_lora and self.is_motion_dataset:
            avg_loss_temporal = self.accelerator.gather(
                loss_temporal.repeat(self.train_batch_size)
            ).mean()
            train_loss_temporal += (
                avg_loss_temporal.item() / self.gradient_accumulation_steps
            )

        return train_loss_spatial, train_loss_temporal

