import hashlib
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Tuple

import torch
from accelerate.logging import get_logger
from safetensors.torch import load_file, save_file
from torch.utils.data import Dataset
from torchvision import transforms
from typing_extensions import override

from finetune.constants import LOG_LEVEL, LOG_NAME
from inference.motion_lora_utils import (
    load_motion_lora_manifest,
    resolve_manifest_motion_names,
)

from .utils import (
    load_prompts,
    load_videos,
    preprocess_video_with_buckets,
    preprocess_video_with_resize,
)


if TYPE_CHECKING:
    from finetune.trainer import Trainer

# Must import after torch because this can sometimes lead to a nasty segmentation fault, or stack smashing error
# Very few bug reports but it happens. Look in decord Github issues for more relevant information.
import decord  # isort:skip

decord.bridge.set_bridge("torch")

logger = get_logger(LOG_NAME, LOG_LEVEL)


class BaseT2VDataset(Dataset):
    """
    Base dataset class for Text-to-Video (T2V) training.

    This dataset loads prompts and videos for T2V training.

    Args:
        data_root (str): Root directory containing the dataset files
        caption_column (str): Path to file containing text prompts/captions
        video_column (str): Path to file containing video paths
        device (torch.device): Device to load the data on
        encode_video_fn (Callable[[torch.Tensor], torch.Tensor], optional): Function to encode videos
    """

    def __init__(
        self,
        data_root: str,
        caption_column: str,
        video_column: str,
        device: torch.device = None,
        trainer: "Trainer" = None,
        prompts: List[str] | None = None,
        videos: List[Path] | None = None,
        sample_metadata: List[Dict[str, Any]] | None = None,
        video_cache_keys: List[str] | None = None,
        *args,
        **kwargs,
    ) -> None:
        super().__init__()

        data_root = Path(data_root)
        if prompts is None or videos is None:
            self.prompts = load_prompts(data_root / caption_column)
            self.videos = load_videos(data_root / video_column)
        else:
            self.prompts = prompts
            self.videos = [Path(video) for video in videos]
        self.device = device
        self.encode_video = trainer.encode_video
        self.encode_text = trainer.encode_text
        self.trainer = trainer
        self.sample_metadata = sample_metadata
        self.video_cache_keys = video_cache_keys

        # Check if all video files exist
        if any(not path.is_file() for path in self.videos):
            raise ValueError(
                f"Some video files were not found. Please ensure that all video files exist in the dataset directory. Missing file: {next(path for path in self.videos if not path.is_file())}"
            )

        # Check if number of prompts matches number of videos
        if len(self.videos) != len(self.prompts):
            raise ValueError(
                f"Expected length of prompts and videos to be the same but found {len(self.prompts)=} and {len(self.videos)=}. Please ensure that the number of caption prompts and videos match in your dataset."
            )
        if self.sample_metadata is not None and len(self.sample_metadata) != len(self.videos):
            raise ValueError("sample_metadata must have the same length as videos.")
        if self.video_cache_keys is not None and len(self.video_cache_keys) != len(self.videos):
            raise ValueError("video_cache_keys must have the same length as videos.")

    def __len__(self) -> int:
        return len(self.videos)

    def __getitem__(self, index: int) -> Dict[str, Any]:
        if isinstance(index, list):
            # Here, index is actually a list of data objects that we need to return.
            # The BucketSampler should ideally return indices. But, in the sampler, we'd like
            # to have information about num_frames, height and width. Since this is not stored
            # as metadata, we need to read the video to get this information. You could read this
            # information without loading the full video in memory, but we do it anyway. In order
            # to not load the video twice (once to get the metadata, and once to return the loaded video
            # based on sampled indices), we cache it in the BucketSampler. When the sampler is
            # to yield, we yield the cache data instead of indices. So, this special check ensures
            # that data is not loaded a second time. PRs are welcome for improvements.
            return index

        prompt = self.prompts[index]
        video = self.videos[index]
        train_resolution_str = "x".join(str(x) for x in self.trainer.args.train_resolution)

        cache_dir = self.trainer.args.data_root / "cache"
        video_latent_dir = (
            cache_dir / "video_latent" / self.trainer.args.model_name / train_resolution_str
        )
        prompt_embeddings_dir = cache_dir / "prompt_embeddings"
        video_latent_dir.mkdir(parents=True, exist_ok=True)
        prompt_embeddings_dir.mkdir(parents=True, exist_ok=True)

        prompt_hash = str(hashlib.sha256(prompt.encode()).hexdigest())
        prompt_embedding_path = prompt_embeddings_dir / (prompt_hash + ".safetensors")
        video_cache_key = self.video_cache_keys[index] if self.video_cache_keys else video.stem
        encoded_video_path = video_latent_dir / (video_cache_key + ".safetensors")

        if prompt_embedding_path.exists():
            prompt_embedding = load_file(prompt_embedding_path)["prompt_embedding"]
            logger.debug(
                f"process {self.trainer.accelerator.process_index}: Loaded prompt embedding from {prompt_embedding_path}",
                main_process_only=False,
            )
        else:
            prompt_embedding = self.encode_text(prompt)
            prompt_embedding = prompt_embedding.to("cpu")
            # [1, seq_len, hidden_size] -> [seq_len, hidden_size]
            prompt_embedding = prompt_embedding[0]
            save_file({"prompt_embedding": prompt_embedding}, prompt_embedding_path)
            logger.info(
                f"Saved prompt embedding to {prompt_embedding_path}", main_process_only=False
            )

        if encoded_video_path.exists():
            # encoded_video = torch.load(encoded_video_path, weights_only=True)
            encoded_video = load_file(encoded_video_path)["encoded_video"]
            logger.debug(f"Loaded encoded video from {encoded_video_path}", main_process_only=False)
            # shape of image: [C, H, W]
        else:
            frames = self.preprocess(video)
            frames = frames.to(self.device)
            # Current shape of frames: [F, C, H, W]
            frames = self.video_transform(frames)
            # Convert to [B, C, F, H, W]
            frames = frames.unsqueeze(0)
            frames = frames.permute(0, 2, 1, 3, 4).contiguous()
            encoded_video = self.encode_video(frames)

            # [1, C, F, H, W] -> [C, F, H, W]
            encoded_video = encoded_video[0]
            encoded_video = encoded_video.to("cpu")
            save_file({"encoded_video": encoded_video}, encoded_video_path)
            logger.info(f"Saved encoded video to {encoded_video_path}", main_process_only=False)

        # shape of encoded_video: [C, F, H, W]
        item = {
            "prompt_embedding": prompt_embedding,
            "encoded_video": encoded_video,
            "video_metadata": {
                "num_frames": encoded_video.shape[1],
                "height": encoded_video.shape[2],
                "width": encoded_video.shape[3],
            },
        }
        if self.sample_metadata is not None:
            item.update(self.sample_metadata[index])
        return item

    def preprocess(self, video_path: Path) -> torch.Tensor:
        """
        Loads and preprocesses a video.

        Args:
            video_path: Path to the video file to load.

        Returns:
            torch.Tensor: Video tensor of shape [F, C, H, W] where:
                - F is number of frames
                - C is number of channels (3 for RGB)
                - H is height
                - W is width
        """
        raise NotImplementedError("Subclass must implement this method")

    def video_transform(self, frames: torch.Tensor) -> torch.Tensor:
        """
        Applies transformations to a video.

        Args:
            frames (torch.Tensor): A 4D tensor representing a video
                with shape [F, C, H, W] where:
                - F is number of frames
                - C is number of channels (3 for RGB)
                - H is height
                - W is width

        Returns:
            torch.Tensor: The transformed video tensor with the same shape as the input
        """
        raise NotImplementedError("Subclass must implement this method")


class T2VDatasetWithResize(BaseT2VDataset):
    """
    A dataset class for text-to-video generation that resizes inputs to fixed dimensions.

    This class preprocesses videos by resizing them to specified dimensions:
    - Videos are resized to max_num_frames x height x width

    Args:
        max_num_frames (int): Maximum number of frames to extract from videos
        height (int): Target height for resizing videos
        width (int): Target width for resizing videos
    """

    def __init__(self, max_num_frames: int, height: int, width: int, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)

        self.max_num_frames = max_num_frames
        self.height = height
        self.width = width

        self.__frame_transform = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0)]
        )

    @override
    def preprocess(self, video_path: Path) -> torch.Tensor:
        return preprocess_video_with_resize(
            video_path,
            self.max_num_frames,
            self.height,
            self.width,
        )

    @override
    def video_transform(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.__frame_transform(f) for f in frames], dim=0)


class MotionT2VDatasetWithResize(T2VDatasetWithResize):
    """Read the base motions and one or more target_verb videos as a single T2V dataset."""

    VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}

    def __init__(
        self,
        max_num_frames: int,
        height: int,
        width: int,
        data_root: str,
        caption_column: str,
        video_column: str,
        motion_lora_manifest: str | Path | None,
        target_verb: str | None,
        target_verbs: List[str] | None,
        motion_prompt_template: str,
        motion_prompt_template_basic: str | None = None,
        motion_prompt_template_composite: str | None = None,
        *args,
        **kwargs,
    ) -> None:
        if motion_lora_manifest is None:
            raise ValueError("motion_dataset_mode requires motion_lora_manifest.")

        manifest = load_motion_lora_manifest(motion_lora_manifest)
        motion_names = resolve_manifest_motion_names(manifest)
        resolved_target_verbs = self._resolve_target_verbs(target_verb, target_verbs, manifest)
        prompts, videos, sample_metadata, video_cache_keys = self._build_motion_samples(
            data_root=Path(data_root),
            motion_names=motion_names,
            target_verbs=resolved_target_verbs,
            prompt_template=motion_prompt_template,
            basic_prompt_template=motion_prompt_template_basic,
            composite_prompt_template=motion_prompt_template_composite,
        )

        self.motion_names = motion_names
        self.target_verbs = resolved_target_verbs
        self.target_verb = resolved_target_verbs[0] if resolved_target_verbs else None

        super().__init__(
            max_num_frames=max_num_frames,
            height=height,
            width=width,
            data_root=data_root,
            caption_column=caption_column,
            video_column=video_column,
            prompts=prompts,
            videos=videos,
            sample_metadata=sample_metadata,
            video_cache_keys=video_cache_keys,
            *args,
            **kwargs,
        )

    @classmethod
    def _build_motion_samples(
        cls,
        data_root: Path,
        motion_names: List[str],
        target_verbs: List[str],
        prompt_template: str,
        basic_prompt_template: str | None = None,
        composite_prompt_template: str | None = None,
    ) -> tuple[List[str], List[Path], List[Dict[str, Any]], List[str]]:
        prompts: List[str] = []
        videos: List[Path] = []
        sample_metadata: List[Dict[str, Any]] = []
        video_cache_keys: List[str] = []

        for motion_name in motion_names:
            cls._append_motion_dir(
                data_root=data_root,
                motion_name=motion_name,
                is_target_verb=False,
                prompt_template=basic_prompt_template or prompt_template,
                prompts=prompts,
                videos=videos,
                sample_metadata=sample_metadata,
                video_cache_keys=video_cache_keys,
            )

        for target_verb in target_verbs:
            cls._append_motion_dir(
                data_root=data_root,
                motion_name=target_verb,
                is_target_verb=True,
                prompt_template=composite_prompt_template or prompt_template,
                prompts=prompts,
                videos=videos,
                sample_metadata=sample_metadata,
                video_cache_keys=video_cache_keys,
            )

        if not videos:
            raise ValueError(f"No videos found for motion dataset under: {data_root}")
        return prompts, videos, sample_metadata, video_cache_keys

    @classmethod
    def _append_motion_dir(
        cls,
        data_root: Path,
        motion_name: str,
        is_target_verb: bool,
        prompt_template: str,
        prompts: List[str],
        videos: List[Path],
        sample_metadata: List[Dict[str, Any]],
        video_cache_keys: List[str],
    ) -> None:
        motion_dir = cls._resolve_motion_dir(data_root, motion_name)
        motion_videos = sorted(
            path
            for path in motion_dir.iterdir()
            if path.is_file() and path.suffix.lower() in cls.VIDEO_EXTENSIONS
        )
        if not motion_videos:
            raise ValueError(f"No video files found for motion '{motion_name}' in {motion_dir}")

        for video in motion_videos:
            prompts.append(cls._format_motion_prompt(prompt_template, motion_name))
            videos.append(video)
            sample_metadata.append(
                {
                    # These two switch between one-hot and CLIP-composed weights.
                    "selected_verb": motion_name,
                    "is_target_verb": is_target_verb,
                }
            )
            video_cache_keys.append(cls._make_video_cache_key(motion_name, video))

    @staticmethod
    def _resolve_target_verbs(
        target_verb: str | None,
        target_verbs: List[str] | None,
        manifest: Dict[str, Any],
    ) -> List[str]:
        # Receive multiple composed motions from the CLI and put them into the dataset of one run.
        cli_targets: List[str] = []
        if target_verb:
            cli_targets.append(target_verb)
        if target_verbs:
            cli_targets.extend(target_verbs)
        if cli_targets:
            return MotionT2VDatasetWithResize._dedupe_motion_names(cli_targets)

        manifest_target = manifest.get("target_verbs", manifest.get("target_verb"))
        if isinstance(manifest_target, str) and manifest_target.strip():
            return [manifest_target]
        if isinstance(manifest_target, list):
            if not manifest_target:
                return []  # no joint training
            return MotionT2VDatasetWithResize._dedupe_motion_names(
                str(target) for target in manifest_target
            )

        raise ValueError(
            "motion_dataset_mode requires --target_verb, --target_verbs, or target_verb(s) in manifest."
        )

    @staticmethod
    def _dedupe_motion_names(motion_names: Any) -> List[str]:
        resolved: List[str] = []
        seen = set()
        for motion_name in motion_names:
            motion_name = str(motion_name).strip()
            if not motion_name:
                continue
            motion_key = MotionT2VDatasetWithResize._normalize_motion_name(motion_name)
            if motion_key in seen:
                continue
            seen.add(motion_key)
            resolved.append(motion_name)
        if not resolved:
            raise ValueError("target_verbs must contain at least one non-empty motion.")
        return resolved

    @classmethod
    def _resolve_motion_dir(cls, data_root: Path, motion_name: str) -> Path:
        candidates = [
            data_root / motion_name,
            data_root / motion_name.lower(),
            data_root / motion_name.title(),
            data_root / motion_name.replace("_", " "),
            data_root / motion_name.replace(" ", "_"),
        ]
        for candidate in candidates:
            if candidate.is_dir():
                return candidate

        motion_key = cls._normalize_motion_name(motion_name)
        for child in data_root.iterdir():
            if child.is_dir() and cls._normalize_motion_name(child.name) == motion_key:
                return child

        raise FileNotFoundError(f"Motion directory not found for '{motion_name}' under {data_root}")

    @staticmethod
    def _normalize_motion_name(value: str) -> str:
        return " ".join(value.strip().lower().replace("_", " ").split())

    @staticmethod
    def _format_motion_prompt(prompt_template: str, motion_name: str) -> str:
        try:
            return prompt_template.format(motion=motion_name)
        except KeyError as exc:
            raise ValueError("motion_prompt_template must contain a {motion} placeholder.") from exc

    @staticmethod
    def _make_video_cache_key(motion_name: str, video: Path) -> str:
        # Avoid cache collisions even when videos with the same name are in different motion directories.
        motion_key = "_".join(motion_name.strip().lower().replace("/", "_").split())
        path_hash = hashlib.sha256(str(video).encode()).hexdigest()[:8]
        return f"{motion_key}_{video.stem}_{path_hash}"


class T2VDatasetWithBuckets(BaseT2VDataset):
    def __init__(
        self,
        video_resolution_buckets: List[Tuple[int, int, int]],
        vae_temporal_compression_ratio: int,
        vae_height_compression_ratio: int,
        vae_width_compression_ratio: int,
        *args,
        **kwargs,
    ) -> None:
        """ """
        super().__init__(*args, **kwargs)

        self.video_resolution_buckets = [
            (
                int(b[0] / vae_temporal_compression_ratio),
                int(b[1] / vae_height_compression_ratio),
                int(b[2] / vae_width_compression_ratio),
            )
            for b in video_resolution_buckets
        ]

        self.__frame_transform = transforms.Compose(
            [transforms.Lambda(lambda x: x / 255.0 * 2.0 - 1.0)]
        )

    @override
    def preprocess(self, video_path: Path) -> torch.Tensor:
        return preprocess_video_with_buckets(video_path, self.video_resolution_buckets)

    @override
    def video_transform(self, frames: torch.Tensor) -> torch.Tensor:
        return torch.stack([self.__frame_transform(f) for f in frames], dim=0)
