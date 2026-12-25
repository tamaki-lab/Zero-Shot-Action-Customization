"""
Validation and sampling utility functions.
"""

import os
import gc
import copy
import sys
import torch
import imageio
import numpy as np
from diffusers import TextToVideoSDPipeline
from accelerate.logging import get_logger

# First-party imports
from train.utils.lora_handler import LoraHandler

logger = get_logger(__name__, log_level="INFO")

parent_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
if parent_dir not in sys.path:
    sys.path.append(parent_dir)


def should_sample(global_step, validation_steps, validation_data):
    """Check if we should sample at this step."""
    return global_step % validation_steps == 0 and validation_data.sample_preview


def export_to_video(video_frames, output_video_path, fps):
    """Export video frames to video file."""
    video_writer = imageio.get_writer(output_video_path, fps=fps)
    for img in video_frames:
        video_writer.append_data(np.array(img))
    video_writer.close()


def _save_lora_weights(
    unet_out,
    lora_managers,
    save_path,
    global_step,
    lora_type: str,  # "spatial" or "temporal"
    name_mapping=None,  # list of (name, idx_within_name) or list of name strings
    per_class: bool = False,  # True = per motion class, False = per video/individual
):
    """
    Common function that saves the LoRA weights.

    Args:
        unet_out: UNet model
        lora_managers: List of LoraHandler or a single LoraHandler
        save_path: Base path of the save destination
        global_step: Current step number
        lora_type: "spatial" or "temporal"
        name_mapping: Name mapping
            - per_class=True: ["handstanding", "jumping", ...] List of class names
            - per_class=False: [("handstanding", 0), ("handstanding", 1), ...] List of (class name, index)
        per_class: True if one per class, False if one per video
    """
    from train.utils.lora import extract_lora_ups_down

    if not isinstance(lora_managers, list):
        lora_managers = [lora_managers]

    if len(lora_managers) == 0:
        return

    # Create save directory
    lora_save_path = os.path.join(save_path, lora_type, "lora")
    os.makedirs(lora_save_path, exist_ok=True)

    for idx, manager in enumerate(lora_managers):
        # Determine file name
        if name_mapping is not None and idx < len(name_mapping):
            if per_class:
                # Per-class: name_mapping is list of class names
                lora_name = str(name_mapping[idx]).replace(" ", "_").replace("/", "_")
            else:
                # Per-video: name_mapping is list of (class_name, idx_within_class)
                class_name, idx_within_class = name_mapping[idx]
                lora_name = str(class_name).replace(" ", "_").replace("/", "_") + f"_{idx_within_class}"
        else:
            lora_name = f"{lora_type}_{idx}"

        lora_file_path = os.path.join(lora_save_path, f"{global_step}_{lora_name}.pt")

        # Extract LoRA weights
        all_loras = list(
            extract_lora_ups_down(
                unet_out, target_replace_module=manager.unet_replace_modules
            )
        )

        # LoRAs are interleaved when there are multiple managers
        num_managers = len(lora_managers)
        num_modules = len(all_loras) // num_managers

        weights = []
        for module_idx in range(num_modules):
            lora_up, lora_down = all_loras[module_idx * num_managers + idx]
            weights.append(lora_up.weight.to("cpu").to(torch.float32))
            weights.append(lora_down.weight.to("cpu").to(torch.float32))

        torch.save(weights, lora_file_path)
        logger.info(f"Saved {lora_type} LoRA '{lora_name}' (index {idx}) to {lora_file_path}")


def save_pipe(
    path,
    global_step,
    accelerator,
    unet,
    text_encoder,
    vae,
    output_dir,
    lora_manager_spatial: LoraHandler,
    lora_manager_temporal: LoraHandler,
    unet_target_replace_module=None,
    text_target_replace_module=None,
    is_checkpoint=False,
    save_pretrained_model=True,
    verb_dictionary=None,
    target_verb=None,
    is_motion_dataset=False,
    video_to_verb_mapping=None,
    spatial_lora_per_motion_class=False,
):
    """Save pipeline with LoRA weights.

    For motion dataset, Temporal LoRA is always saved per motion class (verb_dictionary).
    For Spatial LoRA with spatial_lora_per_motion_class=True, saves per class (verb_dictionary + target_verb).
    """
    if is_checkpoint:
        save_path = os.path.join(output_dir, f"checkpoint-{global_step}")
        os.makedirs(save_path, exist_ok=True)
    else:
        save_path = output_dir

    # Save the dtypes so we can continue training at the same precision.
    u_dtype, t_dtype, v_dtype = unet.dtype, text_encoder.dtype, vae.dtype

    # Copy the model without creating a reference to it.
    unet_out = copy.deepcopy(
        accelerator.unwrap_model(unet.cpu(), keep_fp32_wrapper=False)
    )
    text_encoder_out = copy.deepcopy(
        accelerator.unwrap_model(text_encoder.cpu(), keep_fp32_wrapper=False)
    )

    pipeline = TextToVideoSDPipeline.from_pretrained(
        path,
        unet=unet_out,
        text_encoder=text_encoder_out,
        vae=vae,
    ).to(torch_dtype=torch.float32)

    # Save Spatial LoRA
    if lora_manager_spatial is not None:
        managers = lora_manager_spatial if isinstance(lora_manager_spatial, list) else [lora_manager_spatial]

        if len(managers) > 1:
            if spatial_lora_per_motion_class:
                # Per motion class: use verb_dictionary + target_verb for naming
                all_classes = list(verb_dictionary) if verb_dictionary else []
                if target_verb:
                    all_classes.extend(target_verb)
                _save_lora_weights(
                    unet_out, managers, save_path, global_step,
                    lora_type="spatial",
                    name_mapping=all_classes,
                    per_class=True,
                )
            else:
                # Per video: use video_to_verb_mapping for naming
                _save_lora_weights(
                    unet_out, managers, save_path, global_step,
                    lora_type="spatial",
                    name_mapping=video_to_verb_mapping,
                    per_class=False,
                )
        else:
            # Single spatial LoRA
            managers[0].save_lora_weights(
                model=copy.deepcopy(pipeline),
                save_path=save_path + "/spatial",
                step=global_step,
            )

    # Save Temporal LoRA
    if lora_manager_temporal is not None:
        managers = lora_manager_temporal if isinstance(lora_manager_temporal, list) else [lora_manager_temporal]

        if len(managers) > 1 and is_motion_dataset:
            # For motion dataset, always save per motion class (verb_dictionary)
            _save_lora_weights(
                unet_out, managers, save_path, global_step,
                lora_type="temporal",
                name_mapping=verb_dictionary,
                per_class=True,
            )
        else:
            # Single temporal LoRA
            managers[0].save_lora_weights(
                model=copy.deepcopy(pipeline),
                save_path=save_path + "/temporal",
                step=global_step,
            )

    if save_pretrained_model:
        pipeline.save_pretrained(save_path)

    if is_checkpoint:
        unet, text_encoder = accelerator.prepare(unet, text_encoder)
        models_to_cast_back = [(unet, u_dtype), (text_encoder, t_dtype), (vae, v_dtype)]
        [x[0].to(accelerator.device, dtype=x[1]) for x in models_to_cast_back]

    logger.info(f"Saved model at {save_path} on step {global_step}")

    del pipeline
    del unet_out
    del text_encoder_out
    torch.cuda.empty_cache()
    gc.collect()
