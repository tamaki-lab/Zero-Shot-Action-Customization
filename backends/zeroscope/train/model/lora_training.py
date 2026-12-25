# Standard library imports
from train.utils.model_utils import tensor_to_vae_latent, sample_noise
from train.utils.training_utils import handle_trainable_modules
from train.utils.lora import extract_lora_child_module
import random

# Third-party library imports
import torch
import torch.nn.functional as F
from torchvision import transforms

# Local imports
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

# First-party imports

# Local imports


def train_lora_unet(
    batch,
    step,
    unet,
    vae,
    text_encoder,
    noise_scheduler,
    global_step,
    trainable_modules,
    unet_negation_all,
    cache_latents,
    use_offset_noise,
    rescale_schedule,
    offset_noise_strength,
    spatial_lora_num,
    random_hflip_img,
    mask_spatial_lora=False,
    mask_temporal_lora=False,
    is_motion_dataset=False,
    temporal_lora_num=None,
    verb_dictionary=None,
    target_verb=None,
    similarity_weights=None,
    spatial_lora_per_motion_class=False,
    spatial_lora_in_temporal_loss=True,
    **kwargs,
):
    """
    Function that trains the LoRA adapters of the UNet

    Args:
        batch: Batch data
        step: Current step
        unet: UNet model (LoRA adapters already added)
        vae: VAE model
        text_encoder: Text encoder
        noise_scheduler: Noise scheduler
        global_step: Global step
        trainable_modules: Trainable modules
        unet_negation_all: UNet negation parameter
        cache_latents: Latent caching flag
        use_offset_noise: Flag to use offset noise
        rescale_schedule: Schedule rescale flag
        offset_noise_strength: Offset noise strength
        spatial_lora_num: Number of spatial LoRAs
        random_hflip_img: Random horizontal flip probability
        mask_spatial_lora: Spatial LoRA mask flag
        mask_temporal_lora: Temporal LoRA mask flag
        spatial_lora_per_motion_class: Whether to use a Spatial LoRA per class
        **kwargs: Other arguments

    Returns:
        tuple: (loss_spatial, loss_temporal, latents, noise)
    """


    # Unfreeze the UNET layers
    if global_step == 0:
        unet.train()
        handle_trainable_modules(
            unet, trainable_modules, is_enabled=True, negation=unet_negation_all
        )

    # Convert the video to latent space
    if not cache_latents:
        latents = tensor_to_vae_latent(batch["pixel_values"], vae)
    else:
        latents = batch["latents"]

    # Sample the noise to add to the latents
    use_offset_noise = use_offset_noise and not rescale_schedule
    noise = sample_noise(latents, offset_noise_strength, use_offset_noise)
    bsz = latents.shape[0]

    # Sample a random timestep for each video
    timesteps = torch.randint(
        0, noise_scheduler.config.num_train_timesteps, (bsz,), device=latents.device
    )
    timesteps = timesteps.long()

    # Add noise to the latents according to the noise magnitude at each timestep
    # (this is the forward diffusion process)
    noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)

    # Potentially modifies gradient checkpointing training
    # Reference: https://github.com/prigoyal/pytorch_memonger/blob/master/tutorial/Checkpointing_for_PyTorch_models.ipynb
    if kwargs.get("eval_train", False):
        unet.eval()
        text_encoder.eval()

    # Encode the text embeddings
    token_ids = batch["prompt_ids"]
    encoder_hidden_states = text_encoder(token_ids)[0]
    detached_encoder_state = encoder_hidden_states.clone().detach()

    # Get the loss target according to the prediction type
    if noise_scheduler.config.prediction_type == "epsilon":
        target = noise

    elif noise_scheduler.config.prediction_type == "v_prediction":
        target = noise_scheduler.get_velocity(latents, noise, timesteps)

    else:
        raise ValueError(
            f"Unknown prediction type {noise_scheduler.config.prediction_type}"
        )

    encoder_hidden_states = detached_encoder_state

    if mask_spatial_lora:
        loras = extract_lora_child_module(
            unet, target_replace_module=["Transformer2DModel"]
        )
        for lora_i in loras:
            lora_i.scale = 0.0
        loss_spatial = None
    else:
        loras = extract_lora_child_module(
            unet, target_replace_module=["Transformer2DModel"]
        )

        if spatial_lora_num == 1:
            # Single spatial LoRA: always use scale 1.0
            for lora_i in loras:
                lora_i.scale = 1.0
        elif spatial_lora_per_motion_class and is_motion_dataset:
            # Per motion class: select based on verb (verb_dictionary + target_verb)
            selected_verb = batch.get("selected_verb", None)
            if isinstance(selected_verb, (list, tuple)):
                selected_verb = selected_verb[0]
            elif hasattr(selected_verb, "item"):
                selected_verb = selected_verb.item() if selected_verb.numel() == 1 else str(selected_verb[0])

            for lora_i in loras:
                lora_i.scale = 0.0

            # Build all_classes list: verb_dictionary + target_verb
            all_classes = list(verb_dictionary) if verb_dictionary else []
            if target_verb:
                all_classes.extend(target_verb)

            if selected_verb in all_classes:
                class_idx = all_classes.index(selected_verb)
                for lora_idx in range(0, len(loras), spatial_lora_num):
                    if lora_idx + class_idx < len(loras):
                        loras[lora_idx + class_idx].scale = 1.0
            else:
                # Fallback: use step % spatial_lora_num
                video_idx = step % spatial_lora_num
                for lora_idx in range(0, len(loras), spatial_lora_num):
                    if lora_idx + video_idx < len(loras):
                        loras[lora_idx + video_idx].scale = 1.0
        else:
            # Per video: select based on step
            for lora_i in loras:
                lora_i.scale = 0.0

            video_idx = step % spatial_lora_num
            for lora_idx in range(0, len(loras), spatial_lora_num):
                if lora_idx + video_idx < len(loras):
                    loras[lora_idx + video_idx].scale = 1.0


        # Handle temporal LoRA scaling for motion dataset
        loras = extract_lora_child_module(
            unet, target_replace_module=["TransformerTemporalModel"]
        )
        if len(loras) > 0:
            # Disable all temporal LoRAs during spatial training
            # The specific temporal LoRA will be enabled in the temporal loss section
            for lora_i in loras:
                lora_i.scale = 0.0

        ran_idx = torch.randint(0, noisy_latents.shape[2], (1,)).item()

        if random.uniform(0, 1) < random_hflip_img:
            pixel_values_spatial = transforms.functional.hflip(
                batch["pixel_values"][:, ran_idx, :, :, :]
            ).unsqueeze(1)
            latents_spatial = tensor_to_vae_latent(pixel_values_spatial, vae)
            noise_spatial = sample_noise(
                latents_spatial, offset_noise_strength, use_offset_noise
            )
            noisy_latents_input = noise_scheduler.add_noise(
                latents_spatial, noise_spatial, timesteps
            )
            target_spatial = noise_spatial
            model_pred_spatial = unet(
                noisy_latents_input,
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
            ).sample
            loss_spatial = F.mse_loss(
                model_pred_spatial[:, :, 0, :, :].float(),
                target_spatial[:, :, 0, :, :].float(),
                reduction="mean",
            )
        else:
            noisy_latents_input = noisy_latents[:, :, ran_idx, :, :]
            target_spatial = target[:, :, ran_idx, :, :]
            model_pred_spatial = unet(
                noisy_latents_input.unsqueeze(2),
                timesteps,
                encoder_hidden_states=encoder_hidden_states,
            ).sample
            loss_spatial = F.mse_loss(
                model_pred_spatial[:, :, 0, :, :].float(),
                target_spatial.float(),
                reduction="mean",
            )

    # MotionDirector keeps the selected spatial LoRA active in the temporal
    # forward pass so that appearance is absorbed by the spatial path.
    # Disabling it computes the temporal loss without any spatial LoRA.
    if not spatial_lora_in_temporal_loss:
        spatial_loras = extract_lora_child_module(
            unet, target_replace_module=["Transformer2DModel"]
        )

        for lora_i in spatial_loras:
            lora_i.scale = 0.0

    if mask_temporal_lora:
        loras = extract_lora_child_module(
            unet, target_replace_module=["TransformerTemporalModel"]
        )
        for lora_i in loras:
            lora_i.scale = 0.0
        loss_temporal = None
    else:
        loras = extract_lora_child_module(
            unet, target_replace_module=["TransformerTemporalModel"]
        )

        # print(f"temporal_lora_num: {temporal_lora_num}, spatial_lora_num: {spatial_lora_num}")
        if is_motion_dataset:
            # For motion dataset, enable temporal LoRAs based on verb type
            for lora_i in loras:
                lora_i.scale = 0.0

            # Check if this is a target_verb or verb_dictionary
            is_target = (
                batch.get("is_target_verb", False) if isinstance(batch, dict) else False
            )
            selected_verb = (
                batch.get("selected_verb", None) if isinstance(batch, dict) else None
            )

            # Handle batch format: extract first element if it's a list/tensor
            if isinstance(is_target, (list, tuple)):
                is_target = is_target[0]
            if isinstance(selected_verb, (list, tuple)):
                selected_verb = selected_verb[0]
            elif hasattr(selected_verb, "item"):  # For tensor
                selected_verb = (
                    selected_verb.item()
                    if selected_verb.numel() == 1
                    else str(selected_verb[0])
                )

            if (
                is_target
                and similarity_weights is not None
                and selected_verb in similarity_weights
            ):
                # For target_verb, use similarity weights to scale LoRAs
                weights = similarity_weights[selected_verb]
                if temporal_lora_num is not None:
                    for verb_idx, verb in enumerate(verb_dictionary):
                        if verb in weights:
                            weight = weights[verb]
                            for lora_idx in range(0, len(loras), temporal_lora_num):
                                if lora_idx + verb_idx < len(loras):
                                    loras[lora_idx + verb_idx].scale = weight
            elif temporal_lora_num is not None:
                # For verb_dictionary, enable only the specific verb's temporal LoRA
                if (
                    selected_verb
                    and verb_dictionary is not None
                    and selected_verb in verb_dictionary
                ):
                    verb_index = verb_dictionary.index(selected_verb)
                    for lora_idx in range(0, len(loras), temporal_lora_num):
                        if lora_idx + verb_index < len(loras):
                            loras[lora_idx + verb_index].scale = 1.0
                else:
                    # Fallback: use step % temporal_lora_num to cycle through verbs
                    verb_index = step % temporal_lora_num
                    for lora_idx in range(0, len(loras), temporal_lora_num):
                        if lora_idx + verb_index < len(loras):
                            loras[lora_idx + verb_index].scale = 1.0
            else:
                # Fallback: use spatial_lora_num if temporal_lora_num is not provided
                for lora_idx in range(0, len(loras), spatial_lora_num):
                    if lora_idx + step < len(loras):
                        loras[lora_idx + step].scale = 1.0
        else:
            # For regular dataset, enable all temporal LoRAs
            for lora_i in loras:
                lora_i.scale = 1.0

        model_pred = unet(
            noisy_latents, timesteps, encoder_hidden_states=encoder_hidden_states
        ).sample
        loss_temporal = F.mse_loss(model_pred.float(), target.float(), reduction="mean")

        beta = 1
        alpha = (beta**2 + 1) ** 0.5
        ran_idx = torch.randint(0, model_pred.shape[2], (1,)).item()
        model_pred_decent = alpha * model_pred - beta * model_pred[
            :, :, ran_idx, :, :
        ].unsqueeze(2)
        target_decent = alpha * target - beta * target[:, :, ran_idx, :, :].unsqueeze(2)
        loss_ad_temporal = F.mse_loss(
            model_pred_decent.float(), target_decent.float(), reduction="mean"
        )
        loss_temporal = loss_temporal + loss_ad_temporal

    return loss_spatial, loss_temporal, latents, noise
