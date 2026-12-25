# Third-party notices and license scope

The code in this repository is released under the [Apache License 2.0](LICENSE),
except where a file or directory carries its own license or notice. This covers the
research code written by the authors and the integration code. It does not replace
the terms attached to third-party code, pretrained models or datasets listed below.

## Main components

| Component | Retained source / notice |
| --- | --- |
| CogVideoX source | [Apache-2.0 text](backends/cogvideox/LICENSE); [upstream](https://github.com/THUDM/CogVideo) |
| CogVideoX model terms | [Retained model-license document](backends/cogvideox/MODEL_LICENSE); check the particular [model repository](https://huggingface.co/THUDM/CogVideoX-5b) |
| ZeroScope source | Derived from [MotionDirector](https://github.com/showlab/MotionDirector) ([Apache-2.0](backends/zeroscope/LICENSE-MotionDirector)), which builds on [Text-To-Video-Finetuning](https://github.com/ExponentialML/Text-To-Video-Finetuning) ([MIT](backends/zeroscope/LICENSE-Text-To-Video-Finetuning)) |
| Native UNet code | File-level Hugging Face / ModelScope / Alibaba notices remain in `backends/zeroscope/models/` |
| Video metrics | [Retained MIT text](backends/cogvideox/awesome-diffusion-v2v/LICENSE); [upstream](https://github.com/wenhao728/awesome-diffusion-v2v) |
| Code vendored by awesome-diffusion-v2v (`third_party/` in both backends) | `viclip/`: [InternVideo](https://github.com/OpenGVLab/InternVideo) (Apache-2.0), with `simple_tokenizer.py` from [CLIP](https://github.com/openai/CLIP) (MIT); `gmflow/`: [GMFlow](https://github.com/haofeixu/gmflow) (Apache-2.0), with DETR / detectron2 file headers. The non-commercial DOVER code and its `dover_score` metric were removed |
| T2V-CompBench and its LLaVA copy | Not included; fetched as the `thirdparty/T2V-CompBench` submodule under its own terms. [Benchmark](https://github.com/KaiyueSun98/T2V-CompBench); [LLaVA upstream](https://github.com/haotian-liu/LLaVA) (Apache-2.0) |

The backends also retain auxiliary upstream code with its own notices, under MIT and
Apache terms. Files under
`backends/` have been modified by the authors of this repository; see
[SOURCES.md](SOURCES.md). The inventory below identifies the
retained license files; read the actual text and applicable file-level notices.
The inventory is not a grant of additional rights or a claim that missing notices
can be replaced by the repository license.

## Model and data assets

Model weights and reference videos are not included. Their terms are separate
from source-code terms; for example, the ZeroScope v2 weights
([cerspense/zeroscope_v2_576w](https://huggingface.co/cerspense/zeroscope_v2_576w))
are licensed CC BY-NC 4.0, and CogVideoX-5B and LLaVA-1.5 have their own model
licenses. Obtain them from the links in
the "Models" section of [README.md](README.md), follow their access conditions, and retain
provenance when distributing any derived artifacts. No rights to redistribute
manually selected dataset clips or research checkpoints are asserted here.

## Retained license-file inventory

- [backends/cogvideox/LICENSE](backends/cogvideox/LICENSE) — Apache-2.0.
- [backends/cogvideox/awesome-diffusion-v2v/LICENSE](backends/cogvideox/awesome-diffusion-v2v/LICENSE) — MIT.
- [backends/zeroscope/LICENSE-MotionDirector](backends/zeroscope/LICENSE-MotionDirector) — Apache-2.0.
- [backends/zeroscope/LICENSE-Text-To-Video-Finetuning](backends/zeroscope/LICENSE-Text-To-Video-Finetuning) — MIT.
- [backends/zeroscope/awesome-diffusion-v2v/LICENSE](backends/zeroscope/awesome-diffusion-v2v/LICENSE) — MIT.
