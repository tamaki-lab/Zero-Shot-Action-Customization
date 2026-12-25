import json
from pathlib import Path
from typing import Any, Dict, List, Sequence

import torch
import torch.nn.functional as F
from transformers import CLIPModel, CLIPProcessor


DEFAULT_CLIP_MODEL_NAME = "openai/clip-vit-base-patch32"
DEFAULT_CLIP_TEXT_TEMPLATE = "human action of {motion}"
OPENCLIP_PREFIXES = ("open_clip:", "openclip:")


def build_adapter_names(count: int) -> List[str]:
    """Build the LoRA adapter names registered in the CogVideoX pipeline in a fixed order."""
    return [f"motion_{idx}" for idx in range(count)]


def load_motion_lora_manifest(manifest_path: str | Path) -> Dict[str, Any]:
    """Load the manifest from YAML/JSON."""
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Motion LoRA manifest not found: {path}")

    if path.suffix.lower() == ".json":
        with path.open("r", encoding="utf-8") as file:
            manifest = json.load(file)
    else:
        # For YAML, use PyYAML, which is already in the environment.
        # It is not imported when only JSON is used.
        try:
            import yaml
        except ImportError as exc:
            raise ImportError("YAML manifest requires PyYAML. Use JSON manifest instead.") from exc
        with path.open("r", encoding="utf-8") as file:
            manifest = yaml.safe_load(file)

    if not isinstance(manifest, dict):
        raise ValueError("Motion LoRA manifest must contain a mapping at the top level.")
    return manifest


def resolve_manifest_motion_names(
    manifest: Dict[str, Any],
    motion_names: Sequence[str] | None = None,
) -> List[str]:
    """Extract only the base motion names from the manifest/CLI in a fixed order."""
    resolved_names = list(
        motion_names
        or manifest.get("motion_names")
        or manifest.get("verb_dictionary")
        or []
    )
    resolved_names = [str(motion).strip() for motion in resolved_names if str(motion).strip()]
    if not resolved_names:
        raise ValueError("Manifest must define motion_names or verb_dictionary.")
    return resolved_names


def resolve_manifest_motion_entries(
    manifest: Dict[str, Any],
    motion_names: Sequence[str] | None = None,
) -> tuple[List[str], List[str]]:
    """Extract the base motion names and LoRA checkpoint paths from the manifest in the same order."""
    lora_paths = manifest.get("lora_paths", manifest.get("motion_lora_paths"))
    if lora_paths is None:
        raise ValueError("Manifest must define lora_paths or motion_lora_paths.")

    resolved_names = resolve_manifest_motion_names(manifest, motion_names=motion_names)

    if isinstance(lora_paths, dict):
        missing = [motion for motion in resolved_names if motion not in lora_paths]
        if missing:
            raise ValueError(f"Manifest lora_paths is missing entries for: {missing}")
        return resolved_names, [str(lora_paths[motion]) for motion in resolved_names]

    if isinstance(lora_paths, list):
        if len(resolved_names) != len(lora_paths):
            raise ValueError("Manifest motion names and lora_paths must have the same length.")
        return resolved_names, [str(path) for path in lora_paths]

    raise ValueError("Manifest lora_paths must be either a mapping or a list.")


def calculate_motion_lora_weights(
    prompt_verb: str,
    motion_names: Sequence[str],
    temperature: float = 0.03,
    device: str | torch.device = "cuda",
    clip_model_name: str = DEFAULT_CLIP_MODEL_NAME,
    text_template: str = DEFAULT_CLIP_TEXT_TEMPLATE,
    clip_top_k: int = 0,
) -> Dict[str, float]:
    """Compute the composition weights of the base-motion LoRAs from CLIP text similarity."""
    if not motion_names:
        raise ValueError("motion_names must contain at least one motion.")
    if temperature <= 0:
        raise ValueError("clip_similarity_temperature must be greater than 0.")

    device = resolve_clip_device(device)
    texts = [_format_motion_text(text_template, prompt_verb)]
    texts.extend(_format_motion_text(text_template, motion) for motion in motion_names)

    text_features = encode_clip_texts(
        texts=texts,
        clip_model_name=clip_model_name,
        device=device,
    )

    target_embedding = text_features[:1]
    motion_embeddings = text_features[1:]
    similarities = torch.mm(target_embedding, motion_embeddings.T).squeeze(0)
    weights = F.softmax(similarities / temperature, dim=0)

    motion_weights = {
        motion: float(weights[idx].detach().cpu())
        for idx, motion in enumerate(motion_names)
    }
    return apply_clip_top_k(motion_weights, clip_top_k)


def calculate_motion_lora_weights_for_prompts(
    prompt_verbs: Sequence[str],
    motion_names: Sequence[str],
    temperature: float = 0.03,
    device: str | torch.device = "cuda",
    clip_model_name: str = DEFAULT_CLIP_MODEL_NAME,
    text_template: str = DEFAULT_CLIP_TEXT_TEMPLATE,
    clip_top_k: int = 0,
) -> Dict[str, Dict[str, float]]:
    """Compute the CLIP weights for multiple composed motions together, loading CLIP only once."""
    if not prompt_verbs:
        raise ValueError("prompt_verbs must contain at least one motion.")
    if not motion_names:
        raise ValueError("motion_names must contain at least one motion.")
    if temperature <= 0:
        raise ValueError("clip_similarity_temperature must be greater than 0.")

    prompt_verbs = list(dict.fromkeys(str(prompt) for prompt in prompt_verbs))
    device = resolve_clip_device(device)
    texts = [_format_motion_text(text_template, prompt) for prompt in prompt_verbs]
    texts.extend(_format_motion_text(text_template, motion) for motion in motion_names)

    text_features = encode_clip_texts(
        texts=texts,
        clip_model_name=clip_model_name,
        device=device,
    )

    target_embeddings = text_features[: len(prompt_verbs)]
    motion_embeddings = text_features[len(prompt_verbs) :]
    similarities = torch.mm(target_embeddings, motion_embeddings.T)
    weights = F.softmax(similarities / temperature, dim=1)

    return {
        prompt_verb: apply_clip_top_k(
            {
                motion: float(weights[prompt_index, motion_index].detach().cpu())
                for motion_index, motion in enumerate(motion_names)
            },
            clip_top_k,
        )
        for prompt_index, prompt_verb in enumerate(prompt_verbs)
    }


def calculate_explicit_motion_lora_weights(
    motion: str,
    motion_names: Sequence[str],
) -> Dict[str, float]:
    """Build one-hot weights that use only the explicitly specified motion."""
    exact_index = find_exact_motion(motion, motion_names)
    if exact_index is None:
        raise ValueError(f"Unknown motion: {motion}. Available motions: {list(motion_names)}")
    return _one_hot_weights(motion_names, exact_index)


def apply_clip_top_k(weights: Dict[str, float], clip_top_k: int = 0) -> Dict[str, float]:
    """Keep only the top k CLIP similarities. Do not renormalize."""
    if clip_top_k <= 0 or clip_top_k >= len(weights):
        return dict(weights)

    top_motions = {
        motion
        for motion, _ in sorted(weights.items(), key=lambda item: item[1], reverse=True)[
            :clip_top_k
        ]
    }
    return {
        motion: weight if motion in top_motions else 0.0
        for motion, weight in weights.items()
    }


def _one_hot_weights(motion_names: Sequence[str], active_index: int) -> Dict[str, float]:
    return {
        motion: 1.0 if idx == active_index else 0.0
        for idx, motion in enumerate(motion_names)
    }


def weights_in_motion_order(
    motion_names: Sequence[str],
    weights: Dict[str, float],
    lora_scale: float,
) -> List[float]:
    """Convert to the same order as motion_names, to pass to pipe.set_adapters."""
    return [float(weights.get(motion, 0.0)) * lora_scale for motion in motion_names]


def find_exact_motion(prompt_verb: str, motion_names: Sequence[str]) -> int | None:
    """Absorb minor notation variations and decide whether it matches a base motion."""
    prompt_key = _normalize_motion_name(prompt_verb)
    for idx, motion in enumerate(motion_names):
        if _normalize_motion_name(motion) == prompt_key:
            return idx
    return None


def resolve_clip_device(device: str | torch.device) -> torch.device:
    """In environments where CUDA is unavailable, offload only the CLIP computation to the CPU."""
    resolved = torch.device(device)
    if resolved.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return resolved


def encode_clip_texts(
    *,
    texts: Sequence[str],
    clip_model_name: str,
    device: str | torch.device,
) -> torch.Tensor:
    """Return normalized text embeddings from Transformers CLIP or OpenCLIP."""
    if is_openclip_model_name(clip_model_name):
        return encode_openclip_texts(
            texts=texts,
            clip_model_name=clip_model_name,
            device=device,
        )
    return encode_transformers_clip_texts(
        texts=texts,
        clip_model_name=clip_model_name,
        device=device,
    )


def encode_transformers_clip_texts(
    *,
    texts: Sequence[str],
    clip_model_name: str,
    device: str | torch.device,
) -> torch.Tensor:
    processor = CLIPProcessor.from_pretrained(clip_model_name)
    model = CLIPModel.from_pretrained(clip_model_name).to(device)
    model.eval()

    inputs = processor(text=list(texts), return_tensors="pt", padding=True, truncation=True)
    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        text_features = model.get_text_features(**inputs)
        text_features = _extract_clip_text_features(text_features)
        return F.normalize(text_features, p=2, dim=1)


def encode_openclip_texts(
    *,
    texts: Sequence[str],
    clip_model_name: str,
    device: str | torch.device,
) -> torch.Tensor:
    try:
        import open_clip
    except ImportError as exc:
        raise ImportError(
            "OpenCLIP text encoding requires open_clip_torch. "
            "Install it with pip install open_clip_torch."
        ) from exc

    model_name, pretrained = parse_openclip_model_name(clip_model_name)
    model, _, _ = open_clip.create_model_and_transforms(
        model_name,
        pretrained=pretrained,
        device=device,
    )
    tokenizer = open_clip.get_tokenizer(model_name)
    model.eval()

    tokens = tokenizer(list(texts)).to(device)
    with torch.no_grad():
        text_features = model.encode_text(tokens)
        text_features = _extract_clip_text_features(text_features)
        return F.normalize(text_features, p=2, dim=1)


def is_openclip_model_name(clip_model_name: str) -> bool:
    normalized = str(clip_model_name).strip().lower()
    return normalized.startswith(OPENCLIP_PREFIXES)


def parse_openclip_model_name(clip_model_name: str) -> tuple[str, str]:
    value = str(clip_model_name).strip()
    for prefix in OPENCLIP_PREFIXES:
        if value.lower().startswith(prefix):
            value = value[len(prefix):]
            break
    if "/" not in value:
        raise ValueError(
            "OpenCLIP clip_model_name must use 'open_clip:<model>/<pretrained>', "
            "for example 'open_clip:ViT-L-14/openai'."
        )
    model_name, pretrained = value.split("/", 1)
    model_name = model_name.strip()
    pretrained = pretrained.strip()
    if not model_name or not pretrained:
        raise ValueError(
            "OpenCLIP clip_model_name must use 'open_clip:<model>/<pretrained>', "
            "for example 'open_clip:ViT-L-14/openai'."
        )
    return model_name, pretrained


def _normalize_motion_name(value: str) -> str:
    return " ".join(value.strip().lower().split())


def _format_motion_text(template: str, motion: str) -> str:
    try:
        return template.format(motion=motion)
    except KeyError as exc:
        raise ValueError("clip_text_template must contain a {motion} placeholder.") from exc


def _extract_clip_text_features(output: Any) -> torch.Tensor:
    """Convert to a Tensor even if the CLIP output format differs across transformers versions."""
    if isinstance(output, torch.Tensor):
        return output
    if getattr(output, "text_embeds", None) is not None:
        return output.text_embeds
    if getattr(output, "pooler_output", None) is not None:
        return output.pooler_output
    if isinstance(output, (list, tuple)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Unsupported CLIP text feature output type: {type(output)!r}")
