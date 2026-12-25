"""
Temporal Consistency metric
Compute CLIP similarity between frames in a video
"""

import torch
import numpy as np
from typing import Union, Optional
from pathlib import Path
from transformers import CLIPModel, CLIPProcessor

from eval.eval import load_video_frames, encode_images_with_clip


def calculate_temporal_consistency(
    video_path: Union[str, Path],
    clip_model: Optional[CLIPModel] = None,
    processor: Optional[CLIPProcessor] = None,
    device: str = "cuda",
    model_name: str = "openai/clip-vit-base-patch32",
) -> float:
    """
    Compute Temporal Consistency
    Compute CLIP similarity between frames in a video and average it into the video score
    Use the average of the similarities between adjacent frames

    Args:
        video_path: Path to the video file
        clip_model: CLIP model (if None, load it from the given model name)
        processor: CLIP processor (if None, load it from the given model name)
        device: Computation device
        model_name: Name of the CLIP model to use

    Returns:
        float: Temporal Consistency score (in the range 0 to 1, higher is better)
    """
    if clip_model is None:
        clip_model = CLIPModel.from_pretrained(model_name).to(device)
        processor = CLIPProcessor.from_pretrained(model_name)
    elif processor is None:
        processor = CLIPProcessor.from_pretrained(model_name)

    clip_model.eval()

    frames = load_video_frames(video_path)  # (num_frames, height, width, channels)
    num_frames = frames.shape[0]

    if num_frames < 2:
        return 0.0

    frame_features = encode_images_with_clip(frames, clip_model, processor, device)
    # (num_frames, embedding_dim)

    similarities = []
    for i in range(num_frames - 1):
        frame_i = frame_features[i : i + 1]  # (1, embedding_dim)
        frame_j = frame_features[i + 1 : i + 2]  # (1, embedding_dim)

        similarity = torch.mm(frame_i, frame_j.T).item()
        similarities.append(similarity)

    temporal_consistency_score = np.mean(similarities)

    return temporal_consistency_score
