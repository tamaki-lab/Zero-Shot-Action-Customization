import argparse
import logging
from pathlib import Path
from typing import Any, Optional

import torch
from diffusers import CogVideoXDPMScheduler, CogVideoXPipeline
from diffusers.utils import export_to_video

try:
    from .comet_video_logger import CometVideoLogger
    from .motion_lora_utils import (
        DEFAULT_CLIP_MODEL_NAME,
        DEFAULT_CLIP_TEXT_TEMPLATE,
        build_adapter_names,
        calculate_explicit_motion_lora_weights,
        calculate_motion_lora_weights,
        load_motion_lora_manifest,
        resolve_manifest_motion_entries,
        weights_in_motion_order,
    )
except ImportError:
    from comet_video_logger import CometVideoLogger
    from motion_lora_utils import (
        DEFAULT_CLIP_MODEL_NAME,
        DEFAULT_CLIP_TEXT_TEMPLATE,
        build_adapter_names,
        calculate_explicit_motion_lora_weights,
        calculate_motion_lora_weights,
        load_motion_lora_manifest,
        resolve_manifest_motion_entries,
        weights_in_motion_order,
    )


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# Recommended resolution of CogVideoX (the same values as the upstream T2V cli_demo.py).
RESOLUTION_MAP = {
    "cogvideox1.5-5b": (768, 1360),
    "cogvideox-5b": (480, 720),
    "cogvideox-2b": (480, 720),
}


def generate_video(
    prompt: str,
    prompt_verb: str,
    model_path: str,
    motion_names: list[str],
    motion_lora_paths: list[str],
    motion: Optional[str] = None,
    output_path: str = "./output.mp4",
    lora_scale: float = 1.0,
    lora_weight_name: str = "pytorch_lora_weights.safetensors",
    clip_similarity_temperature: float = 0.03,
    clip_top_k: int = 0,
    clip_model_name: str = DEFAULT_CLIP_MODEL_NAME,
    clip_text_template: str = DEFAULT_CLIP_TEXT_TEMPLATE,
    num_frames: int = 81,
    width: Optional[int] = None,
    height: Optional[int] = None,
    num_inference_steps: int = 50,
    guidance_scale: float = 6.0,
    num_videos_per_prompt: int = 1,
    dtype: torch.dtype = torch.bfloat16,
    seed: int = 42,
    fps: int = 16,
    use_dynamic_cfg: bool = True,
    enable_sequential_cpu_offload: bool = True,
    offload_strategy: str | None = None,
    scheduler_type: str = "dpm_trailing",
    generator_device: str = "cpu",
) -> dict[str, float]:
    if len(motion_names) != len(motion_lora_paths):
        raise ValueError("motion_names and motion_lora_paths must have the same length.")
    if not motion_names:
        raise ValueError("At least one motion LoRA must be specified.")

    height, width = resolve_generation_resolution(model_path, height, width)

    if motion:
        # A motion given explicitly uses only its own LoRA instead of the CLIP weights.
        motion_weights = calculate_explicit_motion_lora_weights(
            motion=motion,
            motion_names=motion_names,
        )
    else:
        clip_device = "cuda" if torch.cuda.is_available() else "cpu"
        motion_weights = calculate_motion_lora_weights(
            prompt_verb=prompt_verb,
            motion_names=motion_names,
            temperature=clip_similarity_temperature,
            device=clip_device,
            clip_model_name=clip_model_name,
            text_template=clip_text_template,
            clip_top_k=clip_top_k,
        )

    adapter_names = build_adapter_names(len(motion_names))
    adapter_weights = weights_in_motion_order(
        motion_names=motion_names,
        weights=motion_weights,
        lora_scale=lora_scale,
    )
    raw_adapter_weights = weights_in_motion_order(motion_names, motion_weights, 1.0)

    logger.info("Loading CogVideoX T2V pipeline: %s", model_path)
    pipe = CogVideoXPipeline.from_pretrained(model_path, torch_dtype=dtype)

    loaded_adapter_names = []
    loaded_adapter_weights = []
    for adapter_name, motion_name, lora_path, applied_weight in zip(
        adapter_names, motion_names, motion_lora_paths, adapter_weights
    ):
        if applied_weight <= 0:
            logger.info(
                "Skipping LoRA adapter for motion '%s' because weight is zero.",
                motion_name,
            )
            continue

        logger.info(
            "Loading LoRA adapter %s for motion '%s': %s",
            adapter_name,
            motion_name,
            lora_path,
        )
        pipe.load_lora_weights(
            lora_path,
            weight_name=lora_weight_name,
            adapter_name=adapter_name,
        )
        loaded_adapter_names.append(adapter_name)
        loaded_adapter_weights.append(applied_weight)

    if not loaded_adapter_names:
        raise ValueError(
            "No motion LoRA adapter selected. Check motion, clip_top_k, and lora_scale."
        )

    # Linear composition of multiple LoRAs is done at inference time, so do not use fuse_lora and
    # keep the adapter weights. LoRAs with weight 0 are not loaded.
    pipe.set_adapters(loaded_adapter_names, loaded_adapter_weights)

    logger.info("Applied motion LoRA weights:")
    for motion_name, adapter_name, raw_weight, applied_weight in zip(
        motion_names,
        adapter_names,
        raw_adapter_weights,
        adapter_weights,
    ):
        logger.info(
            "  %-20s adapter=%s clip_weight=%.6f applied_weight=%.6f",
            motion_name,
            adapter_name,
            raw_weight,
            applied_weight,
        )

    scheduler_type = (scheduler_type or "dpm_trailing").lower()
    if scheduler_type in {"dpm_trailing", "dpm"}:
        pipe.scheduler = CogVideoXDPMScheduler.from_config(
            pipe.scheduler.config,
            timestep_spacing="trailing",
        )
    elif scheduler_type in {"default", "pipeline_default", "none"}:
        logger.info("Using pipeline default scheduler: %s", pipe.scheduler.__class__.__name__)
    else:
        raise ValueError(f"Unknown scheduler_type: {scheduler_type}")

    if offload_strategy is None:
        offload_strategy = "sequential" if enable_sequential_cpu_offload else "none"
    offload_strategy = offload_strategy.lower()
    if offload_strategy == "sequential":
        pipe.enable_sequential_cpu_offload()
    elif offload_strategy in {"model", "model_cpu", "model_cpu_offload"}:
        pipe.enable_model_cpu_offload()
    elif offload_strategy in {"none", "cuda"}:
        pipe.to("cuda" if torch.cuda.is_available() else "cpu")
    else:
        raise ValueError(f"Unknown offload_strategy: {offload_strategy}")
    pipe.vae.enable_slicing()
    pipe.vae.enable_tiling()

    generator_device = (generator_device or "cpu").lower()
    if generator_device == "cuda" and torch.cuda.is_available():
        generator = torch.Generator(device="cuda").manual_seed(seed)
    elif generator_device in {"cpu", "cuda"}:
        generator = torch.Generator().manual_seed(seed)
    else:
        raise ValueError(f"Unknown generator_device: {generator_device}")
    video_generate = pipe(
        height=height,
        width=width,
        prompt=prompt,
        num_videos_per_prompt=num_videos_per_prompt,
        num_inference_steps=num_inference_steps,
        num_frames=num_frames,
        use_dynamic_cfg=use_dynamic_cfg,
        guidance_scale=guidance_scale,
        generator=generator,
    ).frames[0]

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    export_to_video(video_generate, output_path, fps=fps)
    logger.info("Saved video to %s", output_path)

    return motion_weights


def resolve_generation_resolution(
    model_path: str,
    height: Optional[int],
    width: Optional[int],
) -> tuple[int, int]:
    model_name = Path(model_path).name.lower()
    recommended = RESOLUTION_MAP.get(model_name)

    if recommended is None and "1.5" in model_name:
        recommended = RESOLUTION_MAP["cogvideox1.5-5b"]
    elif recommended is None:
        recommended = RESOLUTION_MAP["cogvideox-5b"]

    if height is None or width is None:
        resolved_height, resolved_width = recommended
        logger.info(
            "Using default resolution %sx%s for %s",
            resolved_height,
            resolved_width,
            model_name,
        )
        return resolved_height, resolved_width

    return height, width


def parse_dtype(dtype: str) -> torch.dtype:
    normalized = dtype.lower()
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if normalized in {"float16", "fp16"}:
        return torch.float16
    if normalized in {"float32", "fp32"}:
        return torch.float32
    raise ValueError(f"Unsupported dtype: {dtype}")


def normalize_prompt_items(prompt_items: Any) -> list[dict[str, Any]]:
    if prompt_items is None:
        return []
    if not isinstance(prompt_items, (list, tuple)):
        raise ValueError("prompt_items must be a list.")

    normalized: list[dict[str, Any]] = []
    for item in prompt_items:
        if not isinstance(item, dict):
            raise ValueError("Each prompt_items entry must be a mapping.")
        target_action = str(
            item.get("target_action") or item.get("action") or item.get("prompt_verb") or ""
        ).strip()
        generation_prompt = str(
            item.get("generation_prompt") or item.get("prompt") or target_action
        ).strip()
        if not generation_prompt:
            raise ValueError(f"prompt_items entry needs generation_prompt or target_action: {item}")
        normalized.append(
            {
                "target_action": target_action or generation_prompt,
                "generation_prompt": generation_prompt,
            }
        )
    return normalized


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate a CogVideoX T2V video with CLIP-weighted motion LoRA composition."
    )
    parser.add_argument(
        "--prompt",
        type=str,
        nargs="+",
        default=None,
        help="Generation prompt passed to CogVideoX",
    )
    parser.add_argument(
        "--prompt_verb",
        type=str,
        nargs="+",
        default=None,
        help="Motion name used to compute the LoRA composition weights",
    )
    parser.add_argument(
        "--manifest",
        type=str,
        default=None,
        help="motion LoRA manifest",
    )
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--motion_names", type=str, nargs="+", default=None)
    parser.add_argument("--motion_lora_paths", type=str, nargs="+", default=None)
    parser.add_argument("--motion", type=str, default=None)
    parser.add_argument("--motions", type=str, nargs="+", default=None)
    parser.add_argument("--output_path", type=str, default=None)
    parser.add_argument("--output_dir", type=str, default=None)
    parser.add_argument("--metadata_path", type=str, default=None)
    parser.add_argument("--lora_scale", type=float, default=None)
    parser.add_argument("--lora_weight_name", type=str, default=None)
    parser.add_argument("--clip_similarity_temperature", type=float, default=None)
    parser.add_argument("--clip_top_k", type=int, default=None)
    parser.add_argument("--clip_model_name", type=str, default=None)
    parser.add_argument("--clip_text_template", type=str, default=None)
    parser.add_argument("--num_frames", type=int, default=None)
    parser.add_argument("--width", type=int, default=None)
    parser.add_argument("--height", type=int, default=None)
    parser.add_argument("--num_inference_steps", type=int, default=None)
    parser.add_argument("--guidance_scale", type=float, default=None)
    parser.add_argument("--num_videos_per_prompt", type=int, default=None)
    parser.add_argument("--dtype", type=str, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--seeds", type=int, nargs="+", default=None)
    parser.add_argument("--repeat_num", type=int, default=None)
    parser.add_argument("--fps", type=int, default=None)
    parser.add_argument("--use_dynamic_cfg", type=parse_bool, default=None)
    parser.add_argument(
        "--enable_sequential_cpu_offload",
        type=parse_bool,
        default=None,
    )
    parser.add_argument("--offload_strategy", type=str, default=None)
    parser.add_argument("--scheduler_type", type=str, default=None)
    parser.add_argument("--generator_device", type=str, default=None)
    return parser.parse_args()


def resolve_args(args: argparse.Namespace) -> argparse.Namespace:
    manifest = load_motion_lora_manifest(args.manifest) if args.manifest else {}

    prompt_items = normalize_prompt_items(manifest.get("prompt_items"))
    if prompt_items:
        prompts = [item["generation_prompt"] for item in prompt_items]
        prompt_verbs = [item["target_action"] for item in prompt_items]
        target_actions = [item["target_action"] for item in prompt_items]
    else:
        prompts = list_from_value(
            first_not_none(args.prompt, manifest, "prompt", "prompts"),
            "prompt",
        )
        if not prompts:
            raise ValueError("Specify --prompt, or provide prompt in --manifest.")
        prompt_verbs = resolve_prompt_verbs(
            first_not_none(args.prompt_verb, manifest, "prompt_verb", "prompt_verbs"),
            len(prompts),
        )
        target_actions = [prompt_verb or prompt for prompt, prompt_verb in zip(prompts, prompt_verbs)]

    motion_list = resolve_motion_list(
        first_not_none(args.motion, manifest, "motion"),
        first_not_none(args.motions, manifest, "motions"),
        len(prompts),
    )

    # The manifest holds the fixed information of the LoRA set,
    # and the CLI is treated as the values to override for this inference run.
    motion_names = args.motion_names
    motion_lora_paths = args.motion_lora_paths
    if manifest:
        manifest_names, manifest_paths = resolve_manifest_motion_entries(
            manifest,
            motion_names=motion_names,
        )
        motion_names = motion_names or manifest_names
        motion_lora_paths = motion_lora_paths or manifest_paths

    if not motion_names or not motion_lora_paths:
        raise ValueError("Specify --motion_names and --motion_lora_paths, or provide --manifest.")

    resolved = argparse.Namespace(**vars(args))
    resolved.prompts = prompts
    resolved.prompt_verbs = prompt_verbs
    resolved.target_actions = target_actions
    resolved.motion_list = motion_list
    resolved.motion_names = list(motion_names)
    resolved.motion_lora_paths = list(motion_lora_paths)
    resolved.model_path = value_or_default(
        first_not_none(args.model_path, manifest, "model_path", "base_model"),
        "THUDM/CogVideoX-5b",
    )
    resolved.output_path = first_not_none(args.output_path, manifest, "output_path")
    resolved.lora_scale = value_or_default(
        first_not_none(args.lora_scale, manifest, "lora_scale"),
        1.0,
    )
    resolved.lora_weight_name = (
        value_or_default(
            first_not_none(args.lora_weight_name, manifest, "lora_weight_name", "weight_name"),
            "pytorch_lora_weights.safetensors",
        )
    )
    resolved.clip_similarity_temperature = (
        value_or_default(
            first_not_none(
                args.clip_similarity_temperature,
                manifest,
                "clip_similarity_temperature",
                "temperature",
            ),
            0.03,
        )
    )
    resolved.clip_top_k = value_or_default(
        first_not_none(args.clip_top_k, manifest, "clip_top_k"),
        0,
    )
    resolved.clip_model_name = (
        value_or_default(
            first_not_none(args.clip_model_name, manifest, "clip_model_name"),
            DEFAULT_CLIP_MODEL_NAME,
        )
    )
    resolved.clip_text_template = (
        value_or_default(
            first_not_none(args.clip_text_template, manifest, "clip_text_template"),
            DEFAULT_CLIP_TEXT_TEMPLATE,
        )
    )
    resolved.num_frames = value_or_default(
        first_not_none(args.num_frames, manifest, "num_frames"),
        81,
    )
    resolved.width = first_not_none(args.width, manifest, "width")
    resolved.height = first_not_none(args.height, manifest, "height")
    resolved.num_inference_steps = value_or_default(
        first_not_none(args.num_inference_steps, manifest, "num_inference_steps"),
        50,
    )
    resolved.guidance_scale = value_or_default(
        first_not_none(args.guidance_scale, manifest, "guidance_scale"),
        6.0,
    )
    resolved.num_videos_per_prompt = value_or_default(
        first_not_none(args.num_videos_per_prompt, manifest, "num_videos_per_prompt"),
        1,
    )
    resolved.dtype = value_or_default(first_not_none(args.dtype, manifest, "dtype"), "bfloat16")
    resolved.repeat_num = value_or_default(
        first_not_none(args.repeat_num, manifest, "repeat_num"),
        1,
    )
    # seed / seeds also give priority to the CLI, like the other inference arguments.
    # If either one is specified on the CLI, the seed settings on the manifest side are ignored.
    cli_seed_is_set = args.seed is not None or args.seeds is not None
    resolved.seeds = resolve_seeds(
        seeds_value=args.seeds if cli_seed_is_set else manifest.get("seeds"),
        seed_value=args.seed if cli_seed_is_set else manifest.get("seed"),
        repeat_num=resolved.repeat_num,
    )
    resolved.fps = value_or_default(first_not_none(args.fps, manifest, "fps"), 16)
    resolved.use_dynamic_cfg = coerce_bool(
        value_or_default(first_not_none(args.use_dynamic_cfg, manifest, "use_dynamic_cfg"), True)
    )
    resolved.enable_sequential_cpu_offload = first_not_none(
        args.enable_sequential_cpu_offload,
        manifest,
        "enable_sequential_cpu_offload",
    )
    resolved.enable_sequential_cpu_offload = coerce_bool(
        value_or_default(resolved.enable_sequential_cpu_offload, True)
    )
    resolved.offload_strategy = first_not_none(args.offload_strategy, manifest, "offload_strategy")
    resolved.scheduler_type = value_or_default(
        first_not_none(args.scheduler_type, manifest, "scheduler_type"),
        "dpm_trailing",
    )
    resolved.generator_device = value_or_default(
        first_not_none(args.generator_device, manifest, "generator_device"),
        "cpu",
    )
    resolved.output_dir = first_not_none(args.output_dir, manifest, "output_dir")
    resolved.metadata_path = first_not_none(args.metadata_path, manifest, "metadata_path")
    resolved.jobs = build_generation_jobs(
        prompts=resolved.prompts,
        prompt_verbs=resolved.prompt_verbs,
        target_actions=resolved.target_actions,
        motion_list=resolved.motion_list,
        seeds=resolved.seeds,
        output_path=resolved.output_path,
        output_dir=resolved.output_dir,
    )

    return resolved


def list_from_value(value: Any, field_name: str) -> list[Any]:
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        return list(value)
    if isinstance(value, str):
        return [value]
    raise ValueError(f"{field_name} must be a string or a list.")


def resolve_prompt_verbs(value: Any, prompt_count: int) -> list[str | None]:
    prompt_verbs = list_from_value(value, "prompt_verb")
    if not prompt_verbs:
        return [None] * prompt_count
    if len(prompt_verbs) == 1 and prompt_count > 1:
        return [str(prompt_verbs[0])] * prompt_count
    if len(prompt_verbs) != prompt_count:
        raise ValueError("prompt and prompt_verb must have the same length.")
    return [str(prompt_verb) for prompt_verb in prompt_verbs]


def resolve_motion_list(
    motion: Any,
    motions: Any,
    prompt_count: int,
) -> list[str | None]:
    if motion and motions:
        raise ValueError("Specify only one of motion or motions.")
    if motion:
        return [str(motion)] * prompt_count

    motion_values = list_from_value(motions, "motions")
    if not motion_values:
        return [None] * prompt_count
    if len(motion_values) != prompt_count:
        raise ValueError("prompt and motions must have the same length.")
    return [str(motion) for motion in motion_values]


def resolve_seeds(seeds_value: Any, seed_value: Any, repeat_num: int) -> list[int]:
    if repeat_num < 1:
        raise ValueError("repeat_num must be greater than or equal to 1.")

    if seeds_value is not None:
        if repeat_num != 1:
            raise ValueError("Do not use seeds with repeat_num > 1.")
        if seed_value is not None:
            raise ValueError("Do not use both seed and seeds.")
        seeds = list(seeds_value) if isinstance(seeds_value, (list, tuple)) else [seeds_value]
        if not seeds:
            raise ValueError("seeds must contain at least one value.")
        return [int(seed) for seed in seeds]

    base_seed = int(value_or_default(seed_value, 42))
    return [base_seed + repeat_index for repeat_index in range(repeat_num)]


def build_generation_jobs(
    prompts: list[str],
    prompt_verbs: list[str | None],
    target_actions: list[str],
    motion_list: list[str | None],
    seeds: list[int],
    output_path: str | None,
    output_dir: str | None,
) -> list[argparse.Namespace]:
    jobs = []
    total_jobs = len(prompts) * len(seeds)
    job_index = 0

    for prompt_index, (prompt, prompt_verb, target_action, motion) in enumerate(
        zip(prompts, prompt_verbs, target_actions, motion_list)
    ):
        for seed in seeds:
            jobs.append(
                argparse.Namespace(
                    prompt=str(prompt),
                    prompt_verb=str(prompt_verb or prompt),
                    target_action=str(target_action),
                    motion=motion,
                    seed=seed,
                    output_path=build_output_path(
                        output_path=output_path,
                        output_dir=output_dir,
                        total_jobs=total_jobs,
                        job_index=job_index,
                        prompt_index=prompt_index,
                        seed=seed,
                    ),
                )
            )
            job_index += 1

    return jobs


def build_output_path(
    output_path: str | None,
    output_dir: str | None,
    total_jobs: int,
    job_index: int,
    prompt_index: int,
    seed: int,
) -> str:
    if output_path:
        path = Path(output_path)
        if total_jobs == 1:
            return str(path)
        suffix = path.suffix or ".mp4"
        return str(path.with_name(f"{path.stem}_{job_index:03d}{suffix}"))

    if total_jobs == 1 and output_dir is None:
        return "./output.mp4"

    # For multiple prompts / seeds, to avoid overwriting,
    # split into output_dir in the Zeroscope style.
    directory = Path(output_dir or "./outputs/inference")
    return str(directory / f"prompt_{prompt_index:03d}_seed_{seed}.mp4")


def first_not_none(cli_value: Any, manifest: dict, *keys: str) -> Any:
    if cli_value is not None:
        return cli_value
    for key in keys:
        if key in manifest and manifest[key] is not None:
            return manifest[key]
    return None


def value_or_default(value: Any, default: Any) -> Any:
    return default if value is None else value


def coerce_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return parse_bool(str(value))


def parse_bool(value: str) -> bool:
    normalized = value.lower()
    if normalized in {"true", "1", "yes", "y"}:
        return True
    if normalized in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Expected a boolean value, got: {value}")


def main() -> None:
    args = resolve_args(parse_args())
    dtype = parse_dtype(args.dtype)
    metadata_records: list[dict[str, Any]] = []
    comet_video_logger = CometVideoLogger()
    for job_index, job in enumerate(args.jobs):
        logger.info(
            "Generating prompt='%s' prompt_verb='%s' motion='%s' seed=%s",
            job.prompt,
            job.prompt_verb,
            job.motion,
            job.seed,
        )
        motion_weights = generate_video(
            prompt=job.prompt,
            prompt_verb=job.prompt_verb,
            model_path=args.model_path,
            motion_names=args.motion_names,
            motion_lora_paths=args.motion_lora_paths,
            motion=job.motion,
            output_path=job.output_path,
            lora_scale=args.lora_scale,
            lora_weight_name=args.lora_weight_name,
            clip_similarity_temperature=args.clip_similarity_temperature,
            clip_top_k=args.clip_top_k,
            clip_model_name=args.clip_model_name,
            clip_text_template=args.clip_text_template,
            num_frames=args.num_frames,
            width=args.width,
            height=args.height,
            num_inference_steps=args.num_inference_steps,
            guidance_scale=args.guidance_scale,
            num_videos_per_prompt=args.num_videos_per_prompt,
            dtype=dtype,
            seed=job.seed,
            fps=args.fps,
            use_dynamic_cfg=args.use_dynamic_cfg,
            enable_sequential_cpu_offload=args.enable_sequential_cpu_offload,
            offload_strategy=args.offload_strategy,
            scheduler_type=args.scheduler_type,
            generator_device=args.generator_device,
        )
        record = {
            "target_action": job.target_action,
            "prompt": job.prompt,
            "prompt_verb": job.prompt_verb,
            "motion": job.motion,
            "seed": job.seed,
            "output_path": job.output_path,
            "motion_weights": motion_weights,
        }
        metadata_records.append(record)
        comet_video_logger.log_video(job.output_path, record, job_index)

    comet_video_logger.close()

    if args.metadata_path:
        metadata_path = Path(args.metadata_path)
        metadata_path.parent.mkdir(parents=True, exist_ok=True)
        with metadata_path.open("w", encoding="utf-8") as file:
            for record in metadata_records:
                import json

                file.write(json.dumps(record, ensure_ascii=False) + "\n")
        logger.info("Saved inference metadata to %s", metadata_path)


if __name__ == "__main__":
    main()
