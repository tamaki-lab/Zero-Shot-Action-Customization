from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_COMPBENCH_ROOT = REPO_ROOT / "thirdparty" / "T2V-CompBench"
DEFAULT_T2V_PYTHON = REPO_ROOT / ".venv_t2vcompbench" / "bin" / "python"


def main() -> None:
    args = parse_args()
    command = build_action_binding_command(
        t2v_python=_resolve_repo_path(args.t2v_python),
        compbench_root=_resolve_repo_path(args.compbench_root),
        video_path=_resolve_repo_path(args.video_path),
        output_path=_resolve_repo_path(args.output_path),
        read_prompt_file=_resolve_repo_path(args.read_prompt_file),
        model_name=args.model_name,
        output_grid_path=args.output_grid_path,
        model_path=args.model_path,
        model_base=args.model_base,
        temperature=args.temperature,
        seed=args.seed,
    )
    if args.dry_run:
        print(" ".join(str(part) for part in command))
        return

    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    llava_dir = args.compbench_root / "LLaVA"
    subprocess.run(command, cwd=llava_dir, env=env, check=True)


def _resolve_repo_path(path: Path) -> Path:
    if path.is_absolute():
        return path
    return REPO_ROOT / path


def build_action_binding_command(
    *,
    t2v_python: Path,
    compbench_root: Path,
    video_path: Path,
    output_path: Path,
    read_prompt_file: Path,
    model_name: str,
    output_grid_path: Path | None,
    model_path: str,
    model_base: str | None,
    temperature: float,
    seed: int,
) -> list[str]:
    llava_dir = compbench_root / "LLaVA"
    script_path = llava_dir / "llava" / "eval" / "compbench_eval_action_binding.py"
    _validate_paths(
        t2v_python=t2v_python,
        compbench_root=compbench_root,
        llava_dir=llava_dir,
        script_path=script_path,
        video_path=video_path,
        read_prompt_file=read_prompt_file,
    )
    output_path.mkdir(parents=True, exist_ok=True)
    if output_grid_path is not None:
        output_grid_path.mkdir(parents=True, exist_ok=True)

    command = [
        str(t2v_python),
        str(script_path.relative_to(llava_dir)),
        "--video-path",
        str(video_path.resolve()),
        "--output-path",
        str(output_path.resolve()),
        "--read-prompt-file",
        str(read_prompt_file.resolve()),
        "--t2v-model",
        model_name,
        "--model-path",
        model_path,
        "--temperature",
        str(temperature),
        "--seed",
        str(seed),
    ]
    if output_grid_path is not None:
        command.extend(["--output-grid-path", str(output_grid_path.resolve())])
    if model_base is not None:
        command.extend(["--model-base", model_base])
    return command


def _validate_paths(
    *,
    t2v_python: Path,
    compbench_root: Path,
    llava_dir: Path,
    script_path: Path,
    video_path: Path,
    read_prompt_file: Path,
) -> None:
    missing = []
    for label, path in (
        ("t2v python", t2v_python),
        ("T2V-CompBench root", compbench_root),
        ("LLaVA directory", llava_dir),
        ("action binding script", script_path),
        ("video path", video_path),
        ("prompt metadata", read_prompt_file),
    ):
        if not path.exists():
            missing.append(f"{label}: {path}")
    if missing:
        joined = "\n".join(missing)
        raise FileNotFoundError(f"Missing required T2V-CompBench path(s):\n{joined}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run T2V-CompBench action binding through an isolated Python env."
    )
    parser.add_argument("--t2v-python", type=Path, default=DEFAULT_T2V_PYTHON)
    parser.add_argument("--compbench-root", type=Path, default=DEFAULT_COMPBENCH_ROOT)
    parser.add_argument("--video-path", type=Path, required=True)
    parser.add_argument("--output-path", type=Path, required=True)
    # The benchmark's own action_binding.json describes unrelated prompts, so the
    # question file must match the evaluated videos. Inference writes one under
    # t2v_compbench/action_binding_questions/ (common/action_binding_questions.py).
    parser.add_argument(
        "--read-prompt-file",
        type=Path,
        required=True,
        help="Question file whose entry names appear in the video file names",
    )
    parser.add_argument("--model-name", default="zeroscope")
    parser.add_argument("--output-grid-path", type=Path, default=None)
    parser.add_argument("--model-path", default="liuhaotian/llava-v1.5-13b")
    parser.add_argument("--model-base", default=None)
    parser.add_argument("--temperature", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"[t2v-compbench-action-binding] {exc}", file=sys.stderr)
        raise
