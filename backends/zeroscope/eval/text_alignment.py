"""
Text Alignment metric
Compute CLIP similarity between each frame and the prompt
"""

import torch
import torch.nn.functional as F
from typing import Union, Optional
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor

from eval.eval import load_video_frames, encode_images_with_clip


def calculate_text_alignment(
    video_path: Union[str, Path],
    prompt: str,
    clip_model: Optional[CLIPModel] = None,
    processor: Optional[CLIPProcessor] = None,
    device: str = "cuda",
    model_name: str = "openai/clip-vit-base-patch32",
) -> float:
    """
    Compute Text Alignment
    Take the CLIP similarity (cosine similarity) between each frame and the prompt, and average it over frames into the video score

    Args:
        video_path: Path to the video file
        prompt: Text prompt
        clip_model: CLIP model (if None, load it from the given model name)
        processor: CLIP processor (if None, load it from the given model name)
        device: Computation device
        model_name: Name of the CLIP model to use

    Returns:
        float: Text Alignment score (in the range 0 to 1, higher is better)
    """
    if clip_model is None:
        clip_model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
    elif processor is None:
        processor = CLIPProcessor.from_pretrained(model_name)

    clip_model.eval()

    frames = load_video_frames(video_path)  # (num_frames, height, width, channels)
    frame_features = encode_images_with_clip(frames, clip_model, processor, device)
    # (num_frames, embedding_dim)

    text_inputs = processor(
        text=[prompt], return_tensors="pt", padding=True, truncation=True
    )
    text_inputs = {k: v.to(device) for k, v in text_inputs.items()}

    with torch.no_grad():
        text_features = clip_model.get_text_features(**text_inputs)
        text_features = F.normalize(text_features, p=2, dim=1)  # (1, embedding_dim)

    similarities = torch.mm(frame_features, text_features.T).squeeze(1)  # (num_frames,)
    text_alignment_score = similarities.mean().item()

    return text_alignment_score
