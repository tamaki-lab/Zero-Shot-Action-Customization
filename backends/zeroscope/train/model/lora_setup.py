# Third-party library imports
from train.utils.lora_utils import param_optim
from train.utils.optimization_utils import create_optimizer_params, get_optimizer
from diffusers.optimization import get_scheduler

# First-party imports
from train.utils.lora_handler import LoraHandler

# Local imports
import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(__file__))))


def setup_temporal_lora(
    unet,
    train_dataset,
    use_unet_lora: bool,
    lora_unet_dropout: float,
    lora_path: str,
    lora_rank: int,
    learning_rate: float,
    extra_unet_params: dict,
    adam_beta1: float,
    adam_beta2: float,
    adam_weight_decay: float,
    adam_epsilon: float,
    lr_scheduler: str,
    lr_warmup_steps: int,
    gradient_accumulation_steps: int,
    max_train_steps: int,
    optimizer_cls,
):
    """
    Configure the Temporal LoRA

    For the motions dataset: create one Temporal LoRA per action class in verb_dictionary
    For other datasets: create one Temporal LoRA overall

    Returns:
        tuple: (lora_manager_temporal, unet_lora_params_temporal, unet_negation_temporal,
                optimizer_temporal, lr_scheduler_temporal)
    """
    # Check if this is a motion dataset
    is_motion_dataset = (
        hasattr(train_dataset, "__getname__")
        and train_dataset.__getname__() == "motions"
    )

    if is_motion_dataset:
        # For motion dataset: create temporal LoRA for each verb (motion class)
        temporal_lora_num = len(train_dataset.verb_dictionary)

        lora_managers_temporal = []
        unet_lora_params_temporal_list = []
        optimizer_temporal_list = []
        lr_scheduler_temporal_list = []

        for i in range(temporal_lora_num):
            lora_manager_temporal = LoraHandler(
                use_unet_lora=use_unet_lora,
                unet_replace_modules=["TransformerTemporalModel"],
            )

            # Verb name for logging
            verb_name = train_dataset.verb_dictionary[i] if hasattr(train_dataset, "verb_dictionary") else f"verb_{i}"

            unet_lora_params_temporal, unet_negation_temporal = (
                lora_manager_temporal.add_lora_to_model(
                    use_unet_lora,
                    unet,
                    lora_manager_temporal.unet_replace_modules,
                    lora_unet_dropout,
                    lora_path + f"/temporal_{len(lora_managers_temporal)}/lora/",
                    r=lora_rank,
                    name=f"Temporal: {verb_name}",
                    index=i,
                    total=temporal_lora_num,
                )
            )

            lora_managers_temporal.append(lora_manager_temporal)
            unet_lora_params_temporal_list.append(unet_lora_params_temporal)

            optimizer_temporal = optimizer_cls(
                create_optimizer_params(
                    [
                        param_optim(
                            unet_lora_params_temporal,
                            use_unet_lora,
                            is_lora=True,
                            extra_params={**{"lr": learning_rate}, **extra_unet_params},
                        )
                    ],
                    learning_rate,
                ),
                lr=learning_rate,
                betas=(adam_beta1, adam_beta2),
                weight_decay=adam_weight_decay,
                eps=adam_epsilon,
            )

            optimizer_temporal_list.append(optimizer_temporal)

            lr_scheduler_temporal = get_scheduler(
                lr_scheduler,
                optimizer=optimizer_temporal,
                num_warmup_steps=lr_warmup_steps * gradient_accumulation_steps,
                num_training_steps=max_train_steps * gradient_accumulation_steps,
            )
            lr_scheduler_temporal_list.append(lr_scheduler_temporal)

        # For motion dataset, return lists
        return (
            lora_managers_temporal,
            unet_lora_params_temporal_list,
            unet_negation_temporal,
            optimizer_temporal_list,
            lr_scheduler_temporal_list,
        )

    else:
        # For regular dataset, one temporal lora
        lora_manager_temporal = LoraHandler(
            use_unet_lora=use_unet_lora,
            unet_replace_modules=["TransformerTemporalModel"],
        )

        unet_lora_params_temporal, unet_negation_temporal = (
            lora_manager_temporal.add_lora_to_model(
                use_unet_lora,
                unet,
                lora_manager_temporal.unet_replace_modules,
                lora_unet_dropout,
                lora_path + "/temporal/lora/",
                r=lora_rank,
                name="Temporal: Single",
                index=0,
                total=1,
            )
        )

        # If there are no temporal-target LoRA parameters, disable temporal optimization
        has_temporal_params = (
            isinstance(unet_lora_params_temporal, (list, tuple))
            and len(unet_lora_params_temporal) > 0
        )
        if not has_temporal_params:
            # Return None without creating an Optimizer / Scheduler (callers already handle None)
            return (
                lora_manager_temporal,
                unet_lora_params_temporal,
                unet_negation_temporal,
                None,
                None,
            )

        optimizer_temporal = optimizer_cls(
            create_optimizer_params(
                [
                    param_optim(
                        unet_lora_params_temporal,
                        use_unet_lora,
                        is_lora=True,
                        extra_params={**{"lr": learning_rate}, **extra_unet_params},
                    )
                ],
                learning_rate,
            ),
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
            weight_decay=adam_weight_decay,
            eps=adam_epsilon,
        )

        lr_scheduler_temporal = get_scheduler(
            lr_scheduler,
            optimizer=optimizer_temporal,
            num_warmup_steps=lr_warmup_steps * gradient_accumulation_steps,
            num_training_steps=max_train_steps * gradient_accumulation_steps,
        )

        return (
            lora_manager_temporal,
            unet_lora_params_temporal,
            unet_negation_temporal,
            optimizer_temporal,
            lr_scheduler_temporal,
        )


def setup_lora_components(
    unet,
    spatial_lora_per_motion_class: bool,
    train_dataset,
    use_unet_lora: bool,
    lora_unet_dropout: float,
    lora_path: str,
    lora_rank: int,
    learning_rate: float,
    extra_unet_params: dict,
    adam_beta1: float,
    adam_beta2: float,
    adam_weight_decay: float,
    adam_epsilon: float,
    lr_scheduler: str,
    lr_warmup_steps: int,
    gradient_accumulation_steps: int,
    max_train_steps: int,
    use_8bit_adam: bool,
):
    """
    Configure the Temporal LoRA and Spatial LoRAs

    Args:
        spatial_lora_per_motion_class: If True, one per motion class; if False, one per video

    Returns:
        tuple: (lora_manager_temporal, unet_lora_params_temporal, unet_negation_temporal,
                optimizer_temporal, lr_scheduler_temporal,
                lora_managers_spatial, unet_lora_params_spatial_list,
                optimizer_spatial_list, lr_scheduler_spatial_list,
                unet_negation_all)
    """

    # Initialize the optimizer
    optimizer_cls = get_optimizer(use_8bit_adam)

    # Setup Temporal LoRA
    (
        lora_manager_temporal,
        unet_lora_params_temporal,
        unet_negation_temporal,
        optimizer_temporal,
        lr_scheduler_temporal,
    ) = setup_temporal_lora(
        unet=unet,
        train_dataset=train_dataset,
        use_unet_lora=use_unet_lora,
        lora_unet_dropout=lora_unet_dropout,
        lora_path=lora_path,
        lora_rank=lora_rank,
        learning_rate=learning_rate,
        extra_unet_params=extra_unet_params,
        adam_beta1=adam_beta1,
        adam_beta2=adam_beta2,
        adam_weight_decay=adam_weight_decay,
        adam_epsilon=adam_epsilon,
        lr_scheduler=lr_scheduler,
        lr_warmup_steps=lr_warmup_steps,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_train_steps=max_train_steps,
        optimizer_cls=optimizer_cls,
    )

    # Check if this is a motion dataset
    is_motion_dataset = (
        hasattr(train_dataset, "__getname__")
        and train_dataset.__getname__() == "motions"
    )

    # Spatial LoRAs - determine the number based on configuration
    if spatial_lora_per_motion_class and is_motion_dataset:
        # One spatial LoRA per motion class (verb_dictionary + target_verb)
        num_verb_dictionary = len(train_dataset.verb_dictionary)
        num_target_verb = len(train_dataset.target_verb) if hasattr(train_dataset, 'target_verb') and train_dataset.target_verb else 0
        spatial_lora_num = num_verb_dictionary + num_target_verb
    else:
        # One spatial LoRA per video (default)
        spatial_lora_num = train_dataset.__len__()


    lora_managers_spatial = []
    unet_lora_params_spatial_list = []
    optimizer_spatial_list = []
    lr_scheduler_spatial_list = []

    for i in range(spatial_lora_num):
        lora_manager_spatial = LoraHandler(
            use_unet_lora=use_unet_lora, unet_replace_modules=["Transformer2DModel"]
        )
        lora_managers_spatial.append(lora_manager_spatial)

        # Name for logging
        spatial_name = f"Spatial: Video_{i}"
        if spatial_lora_per_motion_class and is_motion_dataset:
             num_verb = len(train_dataset.verb_dictionary)
             if i < num_verb:
                 spatial_name = f"Spatial: {train_dataset.verb_dictionary[i]}"
             else:
                 target_idx = i - num_verb
                 target_verbs = train_dataset.target_verb if hasattr(train_dataset, 'target_verb') and train_dataset.target_verb else []
                 if target_idx < len(target_verbs):
                     spatial_name = f"Spatial: {target_verbs[target_idx]}"
                 else:
                     spatial_name = f"Spatial: Target_{target_idx}"

        unet_lora_params_spatial, unet_negation_spatial = (
            lora_manager_spatial.add_lora_to_model(
                use_unet_lora,
                unet,
                lora_manager_spatial.unet_replace_modules,
                lora_unet_dropout,
                lora_path + "/spatial/lora/",
                r=lora_rank,
                name=spatial_name,
                index=i,
                total=spatial_lora_num,
            )
        )

        unet_lora_params_spatial_list.append(unet_lora_params_spatial)

        optimizer_spatial = optimizer_cls(
            create_optimizer_params(
                [
                    param_optim(
                        unet_lora_params_spatial,
                        use_unet_lora,
                        is_lora=True,
                        extra_params={**{"lr": learning_rate}, **extra_unet_params},
                    )
                ],
                learning_rate,
            ),
            lr=learning_rate,
            betas=(adam_beta1, adam_beta2),
            weight_decay=adam_weight_decay,
            eps=adam_epsilon,
        )

        optimizer_spatial_list.append(optimizer_spatial)

        # Scheduler
        lr_scheduler_spatial = get_scheduler(
            lr_scheduler,
            optimizer=optimizer_spatial,
            num_warmup_steps=lr_warmup_steps * gradient_accumulation_steps,
            num_training_steps=max_train_steps * gradient_accumulation_steps,
        )
        lr_scheduler_spatial_list.append(lr_scheduler_spatial)

    # Calculate unet_negation_all from the last spatial lora
    if len(lora_managers_spatial) > 0:
        unet_negation_all = unet_negation_spatial + unet_negation_temporal
    else:
        unet_negation_all = unet_negation_temporal

    return (
        lora_manager_temporal,
        unet_lora_params_temporal,
        unet_negation_temporal,
        optimizer_temporal,
        lr_scheduler_temporal,
        lora_managers_spatial,
        unet_lora_params_spatial_list,
        optimizer_spatial_list,
        lr_scheduler_spatial_list,
        unet_negation_all,
        spatial_lora_num,
    )
