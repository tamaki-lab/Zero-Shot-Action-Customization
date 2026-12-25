from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import decord
import torch
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_AWESOME_V2V_ROOT = REPO_ROOT / "awesome-diffusion-v2v"


def main() -> None:
    args = parse_args()
    records = load_records(args.records_file)
    if not records:
        raise ValueError(f"No ViCLIP records found: {args.records_file}")

    awesome_root = resolve_repo_path(args.awesome_v2v_root)
    if str(awesome_root) not in sys.path:
        sys.path.insert(0, str(awesome_root))

    from third_party.viclip import SimpleTokenizer, ViCLIP, clip_image_transform

    tokenizer_path = resolve_repo_path(
        args.pretrained_tokenizer
        or awesome_root / "checkpoints" / "ViCLIP" / "bpe_simple_vocab_16e6.txt.gz"
    )
    checkpoint_path = resolve_repo_path(
        args.pretrained_checkpoint
        or awesome_root / "checkpoints" / "ViCLIP" / "ViClip-InternVid-10M-FLT.pth"
    )
    if not tokenizer_path.is_file():
        raise FileNotFoundError(f"ViCLIP tokenizer not found: {tokenizer_path}")
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"ViCLIP checkpoint not found: {checkpoint_path}")

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = SimpleTokenizer(bpe_path=tokenizer_path)
    model = ViCLIP(tokenizer=tokenizer, pretrain=str(checkpoint_path))
    model.to(device)
    model.eval()
    image_transform = clip_image_transform(224)

    args.output_path.mkdir(parents=True, exist_ok=True)
    csv_path = args.output_path / f"{args.model_name}_viclip_text_alignment_score.csv"

    scores: list[float] = []
    with csv_path.open("w", newline="", encoding="utf-8") as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(["name", "target_action", "prompt", "video_path", "viclip_text_alignment"])
        for record in records:
            video_path = resolve_repo_path(record["video_path"])
            prompt = str(record.get("prompt") or record.get("generation_prompt") or "").strip()
            if not prompt:
                raise ValueError(f"ViCLIP record is missing prompt: {record}")
            score = evaluate_record(
                video_path=video_path,
                prompt=prompt,
                model=model,
                image_transform=image_transform,
                device=device,
                stride=args.stride,
                num_frames=args.num_frames,
            )
            scores.append(score)
            writer.writerow([
                record.get("name") or video_path.stem,
                record.get("target_action") or "",
                prompt,
                str(video_path),
                f"{score:.8f}",
            ])
        mean_score = sum(scores) / len(scores)
        writer.writerow(["score:", "", "", "", f"{mean_score:.8f}"])

    print(f"ViCLIP text alignment score: {mean_score:.8f}")
    print(csv_path)


def evaluate_record(
    *,
    video_path: Path,
    prompt: str,
    model: torch.nn.Module,
    image_transform,
    device: torch.device,
    stride: int,
    num_frames: int,
) -> float:
    frames = load_video(video_path, stride=stride)
    sampled_frames = sample_frames(frames, num_frames=num_frames)
    video_inputs = torch.stack([image_transform(frame) for frame in sampled_frames]).to(device)[None]

    with torch.no_grad():
        text_embs = model.encode_text(prompt).float()
        text_embs = text_embs / torch.norm(text_embs, dim=-1, keepdim=True)
        video_embs = model.encode_vision(video_inputs, test=True).float()
        video_embs = video_embs / torch.norm(video_embs, dim=-1, keepdim=True)
        return float((text_embs @ video_embs.T).cpu().squeeze().item())


def load_video(video_path: Path, stride: int = 1) -> list[Image.Image]:
    if not video_path.is_file():
        raise FileNotFoundError(f"Video not found: {video_path}")
    decord.bridge.set_bridge("native")
    reader = decord.VideoReader(str(video_path), num_threads=1)
    if len(reader) == 0:
        raise ValueError(f"Video has no frames: {video_path}")
    return [
        Image.fromarray(reader[index].asnumpy()).convert("RGB")
        for index in range(0, len(reader), max(1, stride))
    ]


def sample_frames(frames: list[Image.Image], num_frames: int) -> list[Image.Image]:
    if num_frames <= 0:
        raise ValueError("num_frames must be positive")
    if not frames:
        raise ValueError("Cannot sample frames from an empty video")
    if len(frames) >= num_frames:
        indices = torch.linspace(0, len(frames) - 1, num_frames).long().tolist()
    else:
        indices = list(range(len(frames))) + [len(frames) - 1] * (num_frames - len(frames))
    return [frames[index] for index in indices]


def load_records(records_file: Path) -> list[dict[str, Any]]:
    with records_file.open("r", encoding="utf-8") as file:
        data = json.load(file)
    if isinstance(data, dict):
        data = data.get("records") or data.get("data")
    if not isinstance(data, list):
        raise ValueError("ViCLIP records file must contain a list or a mapping with records/data")
    records: list[dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            raise ValueError(f"Each ViCLIP record must be a mapping: {item}")
        if not item.get("video_path"):
            raise ValueError(f"ViCLIP record is missing video_path: {item}")
        records.append(item)
    return records


def resolve_repo_path(path: str | Path) -> Path:
    path = Path(path).expanduser()
    if path.is_absolute():
        return path
    return (REPO_ROOT / path).resolve()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate generated videos with ViCLIP text alignment.")
    parser.add_argument("--records-file", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    parser.add_argument("--model-name", default="cogvideox_validation")
    parser.add_argument("--awesome-v2v-root", type=Path, default=DEFAULT_AWESOME_V2V_ROOT)
    parser.add_argument("--pretrained-tokenizer", type=Path, default=None)
    parser.add_argument("--pretrained-checkpoint", type=Path, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--num-frames", type=int, default=8)
    return parser.parse_args()


if __name__ == "__main__":
    main()
