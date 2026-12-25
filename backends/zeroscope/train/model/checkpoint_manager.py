# Standard library imports
import json
import os

# Third-party library imports
from accelerate.logging import get_logger

# First-party imports
from train.utils.validation_utils import save_pipe

logger = get_logger(__name__, log_level="INFO")


class CheckpointManager:
    """Handles checkpoint saving and final model saving"""

    def __init__(
        self,
        accelerator,
        pretrained_model_path: str,
        output_dir: str,
        unet,
        text_encoder,
        vae,
        lora_managers_spatial,
        lora_manager_temporal,
        unet_lora_modules,
        text_encoder_lora_modules,
        save_pretrained_model: bool,
        is_motion_dataset: bool,
        verb_dictionary,
        target_verb,
        video_to_verb_mapping,
        spatial_lora_per_motion_class: bool,
        spatial_lora_num: int,
        checkpointing_steps: int,
        validation_runner,
        comet_logger,
    ):
        self.accelerator = accelerator
        self.pretrained_model_path = pretrained_model_path
        self.output_dir = output_dir
        self.unet = unet
        self.text_encoder = text_encoder
        self.vae = vae
        self.lora_managers_spatial = lora_managers_spatial
        self.lora_manager_temporal = lora_manager_temporal
        self.unet_lora_modules = unet_lora_modules
        self.text_encoder_lora_modules = text_encoder_lora_modules
        self.save_pretrained_model = save_pretrained_model
        self.is_motion_dataset = is_motion_dataset
        self.verb_dictionary = verb_dictionary
        self.target_verb = target_verb
        self.video_to_verb_mapping = video_to_verb_mapping
        self.spatial_lora_per_motion_class = spatial_lora_per_motion_class
        self.spatial_lora_num = spatial_lora_num
        self.checkpointing_steps = checkpointing_steps
        self.validation_runner = validation_runner
        self.comet_logger = comet_logger

    def save_verb_mapping(self, global_step):
        """Save verb to LoRA index mapping for motion dataset"""
        # Convert ListConfig to regular Python list if needed
        verb_dictionary = (
            list(self.verb_dictionary)
            if hasattr(self.verb_dictionary, "__iter__")
            else self.verb_dictionary
        )

        # Create verb mapping
        verb_mapping = {
            "dataset_type": "motion",
            "verb_dictionary": verb_dictionary,
            "temporal_lora_mapping": {
                verb: idx for idx, verb in enumerate(verb_dictionary)
            },
            "spatial_lora_count": self.spatial_lora_num,
            "temporal_lora_count": len(verb_dictionary),
            "spatial_lora_type": "per_motion_class" if self.spatial_lora_per_motion_class else "per_video",
        }

        # Save to output directory
        mapping_path = os.path.join(self.output_dir, "verb_mapping.json")
        with open(mapping_path, "w") as f:
            json.dump(verb_mapping, f, indent=2)

        # Also save to checkpoint directory
        checkpoint_path = os.path.join(self.output_dir, f"checkpoint-{global_step}")
        os.makedirs(checkpoint_path, exist_ok=True)
        checkpoint_mapping_path = os.path.join(checkpoint_path, "verb_mapping.json")
        with open(checkpoint_mapping_path, "w") as f:
            json.dump(verb_mapping, f, indent=2)

    def checkpoint_and_validation(
        self,
        global_step: int,
        batch,
        text_prompt: str,
        temporal_loss_history: list,
        train_loss_history: list,
        validation_steps: int,
        validation_data,
    ):
        """Handle checkpoint saving and validation. Returns updated loss histories."""
        from train.utils.validation_utils import should_sample

        # Save checkpoint
        if global_step % self.checkpointing_steps == 0 and global_step > 0:
            # Save verb mapping for motion dataset
            if self.is_motion_dataset and self.verb_dictionary is not None:
                self.save_verb_mapping(global_step)

            save_pipe(
                self.pretrained_model_path,
                global_step,
                self.accelerator,
                self.unet,
                self.text_encoder,
                self.vae,
                self.output_dir,
                self.lora_managers_spatial,
                self.lora_manager_temporal,
                self.unet_lora_modules,
                self.text_encoder_lora_modules,
                is_checkpoint=True,
                save_pretrained_model=self.save_pretrained_model,
                verb_dictionary=self.verb_dictionary,
                target_verb=self.target_verb,
                is_motion_dataset=self.is_motion_dataset,
                video_to_verb_mapping=self.video_to_verb_mapping,
                spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
            )

        # Validation sampling
        if should_sample(global_step, validation_steps, validation_data):
            # Compute the mean loss since the previous validation and log it
            if len(temporal_loss_history) > 0:
                avg_temporal_loss = sum(temporal_loss_history) / len(
                    temporal_loss_history
                )
                self.comet_logger.log_metrics(
                    {"train/avg_temporal_loss": avg_temporal_loss},
                    global_step,
                )
                logger.info(
                    f"Average temporal loss since last validation: {avg_temporal_loss:.6f} "
                    f"(computed from {len(temporal_loss_history)} samples)"
                )
                temporal_loss_history = []

            if len(train_loss_history) > 0:
                avg_train_loss = sum(train_loss_history) / len(
                    train_loss_history
                )
                self.comet_logger.log_metrics(
                    {"train/avg_train_loss": avg_train_loss},
                    global_step,
                )
                logger.info(
                    f"Average train loss since last validation: {avg_train_loss:.6f} "
                    f"(computed from {len(train_loss_history)} samples)"
                )
                train_loss_history = []

            # Run validation
            self.validation_runner.run_validation(global_step, batch, text_prompt)

        return temporal_loss_history, train_loss_history

    def save_final_model(self, global_step: int):
        """Save final model"""
        self.accelerator.wait_for_everyone()
        if self.accelerator.is_main_process:
            # Save verb mapping for motion dataset
            if self.is_motion_dataset and self.verb_dictionary is not None:
                self.save_verb_mapping(global_step)

            save_pipe(
                self.pretrained_model_path,
                global_step,
                self.accelerator,
                self.unet,
                self.text_encoder,
                self.vae,
                self.output_dir,
                self.lora_managers_spatial,
                self.lora_manager_temporal,
                self.unet_lora_modules,
                self.text_encoder_lora_modules,
                is_checkpoint=False,
                save_pretrained_model=self.save_pretrained_model,
                verb_dictionary=self.verb_dictionary,
                target_verb=self.target_verb,
                is_motion_dataset=self.is_motion_dataset,
                video_to_verb_mapping=self.video_to_verb_mapping,
                spatial_lora_per_motion_class=self.spatial_lora_per_motion_class,
            )
