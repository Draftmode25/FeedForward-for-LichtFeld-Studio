# Third-Party Notices

FeedForward is an independent wrapper. It does not distribute these projects,
weights or their datasets. Refer to the linked versions for binding terms.
Use this integration for noncommercial work within the applicable terms.

## LingBot-Map 1.0

The Robbyant Team's [repository license](https://github.com/Robbyant/lingbot-map/blob/238d9d73725a60b38de36b305494a8464f73dbb6/LICENSE.txt)
and [balanced checkpoint card](https://huggingface.co/robbyant/lingbot-map/tree/832df2c9083d335a0b0eb02859a35ae577ad37ed)
identify Apache-2.0. Preserve applicable notices for components credited
by Robbyant, including code attributed to Meta and affiliates. The wrapper
loads the balanced streaming checkpoint, not the stage-1 model.

## Windows acceleration

LoopMap setup optionally installs [triton-windows 3.4.0.post21](https://pypi.org/project/triton-windows/3.4.0.post21/).
See the [Windows port](https://github.com/woct0rdho/triton-windows) for MIT licensing
and notices for the bundled compiler components.

## Meta VGGT-Omega and LoopMap

Copyright Meta Platforms, Inc. and affiliates. The following are separate
projects and separate model access requests.

- VGGT-Omega, Wang et al. [Code license](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/LICENSE)
  and [gated 1B-512 checkpoint](https://huggingface.co/facebook/VGGT-Omega).
  The general-purpose release is intended for in-the-wild use. Follow
  upstream guidance on the reproduction checkpoint for formal benchmarks.
- LoopMap, Pan et al., Structure-from-Motion by Looping a Feedforward
  Transformer. [Code license](https://github.com/facebookresearch/loopmap/blob/08f4522114d45e253822280084aba8336fad9a29/LICENSE)
  and [gated checkpoint](https://huggingface.co/facebook/loopmap).
  [Project and citation](https://facebookresearch.github.io/loopmap/).

Both upstream source licenses are FAIR Noncommercial Research License v1.
Both model cards identify FAIR noncommercial research terms. Check the
agreements presented on access. The FAIR restrictions include outputs
and results. Use only for noncommercial research as defined by the
agreement, observe the incorporated acceptable use policy and acknowledge
the materials in research publications. Review the license before any
redistribution. Upstream credits include VGGT-Omega and the DINOv3 encoder.
The plugin cannot grant access or extend those permissions.

Review the official [LoopMap checkpoint license](https://huggingface.co/facebook/loopmap/blob/main/LICENSE)
and [VGGT-Omega checkpoint license](https://huggingface.co/facebook/VGGT-Omega/blob/main/LICENSE.txt).
The [Hugging Face gate](https://huggingface.co/docs/hub/en/models-gated)
requires individual requests. A local reminder does not accept an agreement
or submit a request. The sign-in flow uses the [Hub device authorization
protocol](https://huggingface.co/docs/hub/en/oauth) or a personal read token.
Authentication and checkpoint transfers go directly to Hugging Face.
FeedForward distributes neither upstream inference code nor checkpoints.

## LingBot-Map 2.0

Copyright 2026 The Robbyant Team Authors. Robbyant licenses its original
[LingBot-Map 2.0 code](https://github.com/Robbyant/lingbot-map-v2) and
[Base Streaming model weights](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
under [Creative Commons Attribution-NonCommercial 4.0 International](LICENSES/CC-BY-NC-4.0.txt).

The encoder and other adapted components retain their original terms.

- [DINOv3 License](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/DINOv3-License.txt)
  for components adapted from Meta's DINOv3.
- [FAIR Noncommercial Research License v1](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/FAIR-Noncommercial-Research-License-v1.txt)
  for applicable encoder components adapted from VGGT-Omega.
- [Apache License 2.0](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/Apache-2.0.txt)
  for applicable layers and visualization components.

See [Robbyant's complete third-party notices](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSES/THIRD_PARTY.md)
for file-by-file attribution and further upstream projects.

## How the plugin obtains LingBot 2

Install Dependencies downloads a pinned archive directly from
[Robbyant's official GitHub repository](https://github.com/Robbyant/lingbot-map-v2/archive/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf.zip).
The first online reconstruction fetches the default weights directly from the
official Hugging Face model repository. For local checkpoints, users can
download the files separately from
[Hugging Face](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming)
or [ModelScope](https://modelscope.cn/models/Robbyant/lingbot-map-v2).
The Git repository and its source archives contain only the wrapper,
documentation, and license texts.

Noncommercial terms apply to use covered by the upstream licenses. Obtain
separate permission from the applicable rightsholders before commercial use.
Each user is responsible for complying with the applicable third-party terms.

## Host and external tools

- [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) is the required
  host application and is distributed under
  [GPL-3.0 or later](https://github.com/MrNeRF/LichtFeld-Studio/blob/master/LICENSE).
  Its [NVIDIA exception](https://github.com/MrNeRF/LichtFeld-Studio/blob/master/LICENSE-EXCEPTION.txt)
  covers specified GPU libraries only. The host is distributed separately.
- [FFmpeg](https://ffmpeg.org/legal.html) is an optional external video decoder.
  Its license depends on the build.
- [VapourSynth](https://github.com/vapoursynth/vapoursynth) is an optional
  external video preprocessing tool licensed under
  [LGPL-2.1](https://github.com/vapoursynth/vapoursynth/blob/master/COPYING.LESSER).
  The plugin neither installs nor invokes it.
- The installer downloads PyTorch, FlashInfer, OpenCV, NumPy, SciPy, Pillow,
  einops, Hugging Face Hub, and Safetensors into the local Python environment.
  The packages and their dependencies retain their own license notices.

## Runtime packages

Worker environments are installed separately on demand. At inspection the
direct runtime packages reported the following terms. Package license files
and embedded third-party notices remain authoritative, including for native
libraries included in the wheels.

| Components | Terms |
| --- | --- |
| PyTorch, torchvision, SciPy, PyCOLMAP | BSD family, see package notices |
| NumPy | BSD-3-Clause and additional bundled component terms |
| Pillow | MIT-CMU |
| OpenCV, opencv-python-headless | Apache-2.0 for OpenCV, wheel and codec notices also apply |
| einops | MIT |
| Hugging Face Hub, hf-xet, Safetensors, FlashInfer, Apache TVM FFI, Ninja | Apache-2.0 |
| tqdm | MPL-2.0 and MIT |
| uv | MIT or Apache-2.0, supplied by LichtFeld |

CUDA and NVIDIA libraries retain their specific terms. In particular the
NVIDIA CUTLASS DSL packages report proprietary licensing. Check the notices
in each installed distribution, including CUDA runtime and codec libraries.
See [CUDA Toolkit licensing](https://docs.nvidia.com/cuda/eula/index.html).
A package metadata inventory cannot establish rights for every downstream
use. No runtime wheels or compiler toolchains are packaged with FeedForward.

The wrapper's [PolyForm Noncommercial License 1.0.0](LICENSE) applies to the original wrapper code.
The wrapper is provided as is, without warranty.
