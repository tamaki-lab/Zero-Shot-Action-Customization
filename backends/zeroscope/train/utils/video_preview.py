import os
import torch
import numpy as np
from einops import rearrange
import imageio


def save_video_preview(video_tensor, output_path, fps=8):
    """
    Save a video tensor as a preview video

    Args:
        video_tensor: Video tensor (f, c, h, w) or (f, h, w, c)
        output_path: Save destination path
        fps: Frame rate
    """
    # Check the tensor shape and convert if necessary
    if len(video_tensor.shape) == 4:
        if video_tensor.shape[1] == 3 or video_tensor.shape[1] == 1:  # (f, c, h, w)
            video_tensor = rearrange(video_tensor, "f c h w -> f h w c")
        # Make it the shape (f, h, w, c)

    # Convert the tensor to a numpy array
    if isinstance(video_tensor, torch.Tensor):
        video_np = video_tensor.detach().cpu().numpy()
    else:
        video_np = video_tensor

    # Do not save if the array is empty
    if video_np.size == 0:
        print("Warning: video_np is empty, skipping video preview save.")
        return

    # Normalize the values to the range 0-255
    if video_np.max() <= 1.0:
        video_np = (video_np * 255).astype(np.uint8)
    else:
        video_np = np.clip(video_np, 0, 255).astype(np.uint8)

    # Create the directory
    os.makedirs(os.path.dirname(output_path), exist_ok=True)

    # Save as a video
    with imageio.get_writer(output_path, fps=fps) as writer:
        for frame in video_np:
            writer.append_data(frame)


def create_preview_filename(
    step, global_step, video_path, output_dir, preview_dir=None
):
    """
    Generate the file name of the preview video

    Args:
        step: Current step
        global_step: Global step
        video_path: Original video path
        output_dir: Output directory
        preview_dir: Preview directory (if not specified, output_dir/preview is used)

    Returns:
        str: Save path of the preview video
    """
    # Get the original video file name
    video_name = os.path.splitext(os.path.basename(video_path))[0]

    # Generate the preview file name
    preview_filename = f"step_{global_step:06d}_batch_{step:04d}_{video_name}.mp4"

    # Path of the preview directory (default is output_dir/preview)
    if preview_dir is None:
        preview_dir = os.path.join(output_dir, "preview")

    return os.path.join(preview_dir, preview_filename)
