# Sources

`backends/zeroscope` and `backends/cogvideox` come from the authors' research code.
They keep the directory layout of the code they build on; `main.py` runs each backend
in its own process and working directory.

- `backends/zeroscope` builds on [MotionDirector](https://github.com/showlab/MotionDirector).
  Its training options are described in [README.md](README.md) ("ZeroScope training
  options").
- `backends/cogvideox` builds on the Diffusers-based fine-tuning code of
  [CogVideo](https://github.com/THUDM/CogVideo). Only the code used by the
  experiments is kept.
- Both backends include [awesome-diffusion-v2v](https://github.com/wenhao728/awesome-diffusion-v2v)
  for ViCLIP. `third_party/viclip/viclip_text.py` adds an explicit import of
  `packaging.version`; the non-commercial DOVER code was removed.
- `src/zsac_common/` holds what both backends share: Comet initialization, the
  Action Binding normalization and data staging.

## Upstream projects

Follow their own citation and license instructions as applicable to your experiment.

| Component | Upstream | Role |
| --- | --- | --- |
| Motion customization | [MotionDirector](https://github.com/showlab/MotionDirector), [SeperateMotionFromAppearance](https://github.com/LiuHuijie6410/SeperateMotionFromAppearance) | ZeroScope training. The temporal-LoRA target layers (`to_k` / `to_out` of temporal attention, `common/lora.py`) follow SeperateMotionFromAppearance |
| CogVideoX | [CogVideo](https://github.com/THUDM/CogVideo) | CogVideoX fine-tuning |
| LoRA utilities | [cloneofsimo/lora](https://github.com/cloneofsimo/lora) | LoRA layers of the ZeroScope backend |
| Diffusion pipelines | [Diffusers](https://github.com/huggingface/diffusers), [ModelScope text-to-video](https://github.com/modelscope/modelscope) | Pipeline components and the UNet source |
| Action Binding | [T2V-CompBench](https://github.com/KaiyueSun98/T2V-CompBench), [fork](https://github.com/MurakawaTakuya/T2V-CompBench) | Benchmark; the fork is the pinned `thirdparty/T2V-CompBench` submodule |
| VLM evaluator | [LLaVA](https://github.com/haotian-liu/LLaVA) | Action Binding evaluator, part of the T2V-CompBench submodule |
| Video metrics | [awesome-diffusion-v2v / V2VBench](https://github.com/wenhao728/awesome-diffusion-v2v) | Evaluation wrapper and metric implementations |
| ViCLIP | [InternVideo](https://github.com/OpenGVLab/InternVideo), [ViCLIP model card](https://huggingface.co/OpenGVLab/ViCLIP) | Video/text encoder |
| Text encoders | [CLIP](https://github.com/openai/CLIP), [OpenCLIP](https://github.com/mlfoundations/open_clip) | Text similarity for the composition weights |

See [THIRD_PARTY.md](THIRD_PARTY.md) for the retained notices and the difference
between code licenses, model licenses and dataset access conditions.
