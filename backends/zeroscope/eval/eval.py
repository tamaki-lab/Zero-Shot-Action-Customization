"""
Evaluation metric computation module
Common helper functions for Text Alignment and Temporal Consistency
"""

import torch
import torch.nn.functional as F
import numpy as np
from typing import Union
from pathlib import Path
import decord
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

decord.bridge.set_bridge("torch")


def load_video_frames(video_path: Union[str, Path]) -> torch.Tensor:
    """
    Load all frames from a video file

    Args:
        video_path: Path to the video file

    Returns:
        torch.Tensor: Frame tensor (num_frames, height, width, channels)
                     RGB format by default
    """
    video_path = str(video_path)
    vr = decord.VideoReader(video_path)
    num_frames = len(vr)

    frames = vr.get_batch(range(num_frames))  # (num_frames, height, width, channels)

    return frames


def encode_images_with_clip(
    images: torch.Tensor,
    clip_model: CLIPModel,
    processor: CLIPProcessor,
    device: str = "cuda",
) -> torch.Tensor:
    """
    Encode images using a CLIP model

    Args:
        images: Image tensor (num_frames, height, width, channels) or (num_frames, channels, height, width)
        clip_model: CLIP model
        processor: CLIP processor
        device: Computation device

    Returns:
        torch.Tensor: Encoded image embeddings (num_frames, embedding_dim)
    """
    num_frames = images.shape[0]

    pil_images = []
    for i in range(num_frames):
        frame = images[i]

        if frame.dim() == 3:
            # (height, width, channels) or (channels, height, width)
            if frame.shape[0] == 3 or frame.shape[0] == 1:
                # (channels, height, width) -> (height, width, channels)
                frame = frame.permute(1, 2, 0)

            # Convert the value range to uint8 in [0, 255]
            if frame.dtype == torch.float32 or frame.dtype == torch.float64:
                if frame.max() <= 1.0:
                    frame = (frame * 255).clamp(0, 255)
                frame = frame.to(torch.uint8)

            # Convert to numpy, then to PIL Image
            frame_np = frame.cpu().numpy()
            if frame_np.shape[2] == 1:
                frame_np = np.repeat(frame_np, 3, axis=2)
            pil_image = Image.fromarray(frame_np)
        else:
            raise ValueError(f"Unexpected frame shape: {frame.shape}")

        pil_images.append(pil_image)

    inputs = processor(images=pil_images, return_tensors="pt", padding=True)
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        image_features = clip_model.get_image_features(**inputs)

    image_features = F.normalize(image_features, p=2, dim=1)

    return image_features
