# Third-party notices

Copyright © 2026 Joshua Trapani (Draftmode25) for original FeedForward
code under [GPL-3.0-or-later](LICENSE). The GPL permits commercial use.
All frameworks, weights, host applications, runtimes, tools and libraries
below are separately obtained. Only legal texts, documentation and plugin
source ship in the allowlisted distribution. Documentation screenshots
depict the host UI and retain applicable third-party rights. No endorsement
or rights to trademarks are implied. No model terms change your GPL rights.

## Pinned sources and checkpoints

Review the source license and model card at the versions below. Links to
current access agreements can change. Users must also review the terms in
effect when accessing or using materials. Code and weights are downloaded
directly from GitHub and Hugging Face respectively.

### LingBot-Map 1.0

- [Robbyant/lingbot-map](https://github.com/Robbyant/lingbot-map/tree/238d9d73725a60b38de36b305494a8464f73dbb6) at `238d9d73725a60b38de36b305494a8464f73dbb6`
- [robbyant/lingbot-map model card](https://huggingface.co/robbyant/lingbot-map/blob/832df2c9083d335a0b0eb02859a35ae577ad37ed/README.md) at `832df2c9083d335a0b0eb02859a35ae577ad37ed`
- [Apache-2.0 source terms](https://github.com/Robbyant/lingbot-map/blob/238d9d73725a60b38de36b305494a8464f73dbb6/LICENSE.txt). Apache terms and separate component notices apply.

### LingBot-Map 2.0

- [Robbyant/lingbot-map-v2](https://github.com/Robbyant/lingbot-map-v2/tree/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf) at `6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf`
- [robbyant/lingbot-map-v2-base-streaming model card](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming/blob/b089a8a9a0899aadfcff2a632effd4abe78913aa/README.md) at `b089a8a9a0899aadfcff2a632effd4abe78913aa`
- [CC BY-NC 4.0 source terms](https://github.com/Robbyant/lingbot-map-v2/blob/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf/LICENSE.txt). Noncommercial use only. Credit Robbyant when sharing licensed material. FAIR encoder terms restrict its use and results to noncommercial research. Follow the FAIR Acceptable Use Policy and DINOv3 terms.

### VGGT-Omega

- [facebookresearch/vggt-omega](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6) at `48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6`
- [facebook/VGGT-Omega model card](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/README.md) at `1041e80fc0e911235d3426b0a3d9a81075111a53`
- [FAIR Noncommercial Research License v1 source terms](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/LICENSE). Noncommercial research only, including results and outputs. No commercial uses. Follow the FAIR Acceptable Use Policy. Individual Hub approval required for gated downloads.
- [Checkpoint terms](https://huggingface.co/facebook/VGGT-Omega/blob/1041e80fc0e911235d3426b0a3d9a81075111a53/LICENSE.txt)

### LoopMap

- [facebookresearch/loopmap](https://github.com/facebookresearch/loopmap/tree/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae) at `e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae`
- [facebook/loopmap model card](https://huggingface.co/facebook/loopmap/blob/62fda9617533dc0da792a8ac0062b5fb86dfd051/README.md) at `62fda9617533dc0da792a8ac0062b5fb86dfd051`
- [FAIR Noncommercial Research License v1 source terms](https://github.com/facebookresearch/loopmap/blob/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae/LICENSE). Noncommercial research only, including results and outputs. No commercial uses. Follow the FAIR Acceptable Use Policy. Individual Hub approval required for gated downloads.
- [Checkpoint terms](https://huggingface.co/facebook/loopmap/blob/62fda9617533dc0da792a8ac0062b5fb86dfd051/LICENSE)

The two Meta checkpoint license Git blobs at these revisions match the
source agreement and policy (Git blob 01465aec627c2698f972ca68abcabf54a497db14).
The [full FAIR text including the AUP](LICENSES/FAIR-Noncommercial-Research-License-v1.txt)
is reproduced unchanged for review. Section 1.b covers results and outputs,
limits use to noncommercial research and requires publication acknowledgement.
If distributing covered materials or derivatives, follow the same agreement
and provide a copy. This is not a blanket grant to distribute every output.
Observe trade controls, rights and privacy, safety and disclosure obligations
and prohibitions on deception and harmful uses. Review section 8 for changes.

## LingBot-Map 1.0

The Robbyant Team's [repository license](https://github.com/Robbyant/lingbot-map/blob/238d9d73725a60b38de36b305494a8464f73dbb6/LICENSE.txt)
and [balanced checkpoint card](https://huggingface.co/robbyant/lingbot-map/tree/832df2c9083d335a0b0eb02859a35ae577ad37ed)
identify Apache-2.0. Preserve applicable notices for components credited
by Robbyant, including code attributed to Meta and affiliates. The wrapper
loads the balanced streaming checkpoint, not the stage-1 model.

Apache-2.0 generally permits commercial use and has no blanket output
restriction. Retain applicable copyright, attribution and NOTICE material,
provide the [license](LICENSES/Apache-2.0.txt) and mark modified files on
redistribution. Upstream credits include DINOv2, VGGT and other work.
Robbyant is the releasing team. No sole copyright owner is inferred.

## Experimental Fastforks

[Fastforks 0.5.1](https://github.com/kleinicke/fastforks/tree/544ddc7141cdda5a1b57e2dccb5de0674a28e3d4)
by Florian Nick and contributors is an optional inference implementation.
The plugin distributes no Fastforks code, wheels, kernels or checkpoints.
The isolated environment can install `fastforks-core` and `fastforks-nc`
0.5.1 from PyPI and fetch [CUDA kernels](https://huggingface.co/fastforks/kernel-libs).
The wheels include multiple components with different terms. Retain the
applicable license files and notices. Review the wheel metadata, individual
model cards and binary terms before any separate redistribution.

The [VGGT-Omega runner](https://github.com/kleinicke/fastforks/blob/544ddc7141cdda5a1b57e2dccb5de0674a28e3d4/src/fastforks/multiview/models/vggt_omega/card.toml)
references Meta revision `48b23c8`. The [LoopMap runner](https://github.com/kleinicke/fastforks/blob/544ddc7141cdda5a1b57e2dccb5de0674a28e3d4/src/fastforks/multiview/models/loopmap/card.toml)
references Meta revision `c9000a8307def5920f118fdb3dc70438f164d3f6`,
which differs from the native adapter's source pin. Both runners use the
same gated Meta checkpoint hashes as their respective native adapters.
The FAIR noncommercial research license, acceptable use policy, attribution
and applicable DINOv3 terms below remain in effect.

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
  Transformer. [Code license](https://github.com/facebookresearch/loopmap/blob/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae/LICENSE)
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

LoopMap also credits [ASAP3R](https://asap3r.github.io/) for importance-sampled
attention. The plugin installs no separate ASAP3R package or weights. No
independent license grant or upstream commit is inferred from a citation.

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

When sharing CC-covered material, retain supplied credits and notices,
link the material and license where practicable, indicate changes, and
follow the noncommercial condition. CC BY-NC does not automatically license
all outputs. FAIR limits use of the adapted encoder and its results. Treat
downstream results as research-only pending clarification of scope.

### Encoder terms

Meta Platforms, Inc. and affiliates, [DINOv3](https://github.com/facebookresearch/dinov3)
[agreement](LICENSES/DINOv3-License.txt), August 19, 2025. See LingBot 2
notices above and the [VGGT-Omega layer headers](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/vggt_omega/models/layers/attention.py).
LoopMap credits DINOv3. Verify component scope before redistribution.
No independent DINO checkpoint is installed. Where applicable give the
agreement with redistributed materials and derivatives, acknowledge use
in research publications, and observe restrictions including trade controls
and reverse engineering. See also the Robbyant notices for DINOv2 (Meta),
VGGT (Meta and Oxford) and Apache-covered layers. These adaptations follow
their enclosing source pins. No independent revision is asserted for them.

The [pinned config](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming/blob/b089a8a9a0899aadfcff2a632effd4abe78913aa/config.json)
identifies the legacy model_weights.pt by SHA-256. The upstream resolver
checks it against the local PyTorch file after the plugin checks the config.
The [published checksums](https://huggingface.co/robbyant/lingbot-map-v2-base-streaming/blob/b089a8a9a0899aadfcff2a632effd4abe78913aa/SHA256SUMS)
cover both formats. No unverified model revision is inferred from a path.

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

## Optional masking downloads

The user selects each download. The plugin archive contains no masking
checkpoints, upstream implementation code or Python wheels. FeedForward
verifies the pinned model files against SHA-256 digests in `mask_models.py`.
The public files below require no gated model agreement. Their terms
do not replace the reconstruction backend terms or license the footage.

* PP-HumanSeg, copyright (c) 2021 PaddlePaddle Authors, distributed by
  [OpenCV](https://huggingface.co/opencv/human_segmentation_pphumanseg/tree/e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9).
  Revision `e876e63603f6c65c1a22576bfd5fc7c07ecf9eb9` supplies the
  March 2023 INT8 BQ and FP32 ONNX files. The [model card](https://huggingface.co/opencv/human_segmentation_pphumanseg)
  covers all files under Apache 2.0. OpenCV DNN runs both versions.
* [SAM 2.1 Hiera Tiny](https://huggingface.co/facebook/sam2.1-hiera-tiny/tree/de431c4043854a71d8101e17995dfe596bf101a5),
  Meta Platforms, Inc. and affiliates. Revision
  `de431c4043854a71d8101e17995dfe596bf101a5` supplies the safetensors
  weights, configuration and preprocessor configuration under Apache 2.0.
  See the [model card](https://huggingface.co/facebook/sam2.1-hiera-tiny)
  and [upstream license section](https://github.com/facebookresearch/sam2#license).
  Detailed downloads a separate copy of PP-HumanSeg FP32 for prompts.
* Detailed installs [Transformers 4.57.6](https://pypi.org/project/transformers/4.57.6/)
  by Hugging Face and contributors under Apache 2.0 via uv. The private
  target pins huggingface-hub 0.36.2 and NumPy 2.2.6. It uses the worker's
  PyTorch, OpenCV and NumPy at inference. Check individual wheel notices
  and bundled native libraries in the installed runtime before redistribution.
  Transitive versions and licenses can vary by platform.

[Apache 2.0](LICENSES/Apache-2.0.txt) permits commercial use and imposes
no specific output restriction here. When redistributing covered files,
include the license, preserve applicable notices and attribution, identify
modified files and pass on applicable NOTICE content. This does not grant
rights to people's likenesses, trademarks or third-party inputs.

## Host and external tools

- [LichtFeld Studio](https://github.com/MrNeRF/LichtFeld-Studio) is the required
  host application and is distributed under
  [GPL-3.0 or later](https://github.com/MrNeRF/LichtFeld-Studio/blob/13917aac59e1877a5e5b0fa6c510b53717931de5/LICENSE).
  Its [NVIDIA exception](https://github.com/MrNeRF/LichtFeld-Studio/blob/13917aac59e1877a5e5b0fa6c510b53717931de5/LICENSE-EXCEPTION.txt)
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

## Distribution boundary

LichtFeld is installed independently (0.4.2 or later per manifest, no exact
host pin). The exception linked above is specific to its adopters and listed
GPU libraries. FeedForward grants no new exception. The host loads the GPL
panel. A different process receives job settings and returns status and a
dataset path. The GPL worker itself imports backend code in-process. Separate
downloads and environments reduce co-distribution but cannot decide whether
particular combinations are legally one work. FAIR and CC noncommercial
conditions cannot be imposed on the GPL code. Obtain legal review and any
necessary permissions before distributing combined workers, environments,
container images, GPU binaries or integrated products.

## Runtime packages and attribution

All items below are external. Versions are installer requirements unless
marked observed or unpinned. Copyright credits are representative, not a
replacement for full notices. For MIT and BSD retain copyright, permission,
conditions and disclaimers as applicable in source and binary documentation.
For Apache follow the notice and modification rules above. These permissive
licenses generally allow commercial use and do not generally restrict
outputs. They cannot clear model, codec, patent or content rights.

| External component and source | Revision and credit | Terms and caveats |
| --- | --- | --- |
| [PyTorch](https://github.com/pytorch/pytorch/blob/v2.8.0/LICENSE) and [torchvision](https://github.com/pytorch/vision/blob/v0.23.0/LICENSE) | 2.8.0 (cu128, rocm6.4, xpu, macOS or CPU build), vision 0.23.0 where requested. Facebook, Idiap, DeepMind, NEC and other listed holders, vision credits Soumith Chintala | BSD-3-Clause plus wheel notices and NVIDIA terms |
| [FlashInfer](https://github.com/flashinfer-ai/flashinfer/blob/v0.7.6.post1/LICENSE) | flashinfer-python 0.7.6.post1, FlashInfer contributors, LingBot 2 | Apache-2.0. Check generated kernels, optional binaries and CUTLASS separately |
| [Triton](https://github.com/triton-lang/triton/blob/v3.4.0/LICENSE) and [Windows port](https://github.com/woct0rdho/triton-windows) | 3.4.0 with Torch where resolved, optional Windows 3.4.0.post21. Philippe Tillet, OpenAI and port contributors | MIT core. The Windows wheel inspected contains ptxas and TinyCC (tcc.exe). Review LLVM, NVIDIA compiler and [TinyCC](https://bellard.org/tcc/) LGPL and runtime notices separately |
| [OpenCV](https://github.com/opencv/opencv) and [Python builds](https://github.com/opencv/opencv-python) | OpenCV contributors and Olli-Pekka Heinisuo. >=4.8,<5, Omega <4.12, LoopMap headless | Apache-2.0 core, MIT packaging. Review LICENSE-3RD-PARTY.txt for FFmpeg, codec and GUI libraries |
| [PyCOLMAP](https://github.com/colmap/colmap/blob/3.13.0/COPYING.txt) | optional 3.13.0, ETH Zurich and UNC Chapel Hill, COLMAP contributors | BSD-3-Clause core only. Linked dependencies can change obligations |
| [FFmpeg and ffprobe](https://ffmpeg.org/legal.html) | system version unpinned, FFmpeg developers | LGPL-2.1-or-later by default, GPL or other terms by build. Check -L and -buildconf, source and relinking duties, nonfree flags and patents before redistribution |
| [CUDA Toolkit](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html), [cuDNN](https://docs.nvidia.com/deeplearning/cudnn/latest/reference/eula.html), drivers and CUTLASS DSL | NVIDIA Corporation. cu128 wheel index, individual binaries vary | Proprietary component agreements include hardware, use and redistribution limits. Check the exact redistributable list and required notices. No blanket commercial grant |
| [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy) | NumPy developers, Enthought and SciPy developers. NumPy <2 for Omega, otherwise unpinned. SciPy >=1.11 | BSD family plus bundled math, Fortran runtime and other notices |
| [Pillow](https://github.com/python-pillow/Pillow), [einops](https://github.com/arogozhnikov/einops) | unpinned, Secret Labs AB and Pillow contributors, Alex Rogozhnikov | MIT-CMU and MIT, additional codec notices |
| [Hub](https://github.com/huggingface/huggingface_hub/blob/v2.7.0/LICENSE), [Safetensors](https://github.com/huggingface/safetensors), [hf-xet](https://github.com/huggingface/xet-core) | Hugging Face projects and contributors, 2.7.0, >=0.4.3 and transitive respectively | Apache-2.0. Hub service terms and model gates remain separate |
| [tqdm](https://github.com/tqdm/tqdm) | unpinned, noamraph and contributors | MIT and MPL-2.0. Preserve notices and make covered source available as required |
| [uv](https://github.com/astral-sh/uv), [Python](https://github.com/python/cpython) | host supplied, Astral contributors and Python Software Foundation and predecessors | MIT or Apache-2.0, PSF and component notices respectively |
| [TVM FFI](https://github.com/apache/tvm-ffi), [Ninja](https://github.com/ninja-build/ninja) | transitive or build tools, Apache Software Foundation and Ninja contributors, unpinned | Apache-2.0, retain applicable notices |
| [Visual Studio Build Tools](https://visualstudio.microsoft.com/license-terms/) | external Microsoft tools for applicable Windows builds, unpinned | Edition-specific proprietary terms. Check eligibility and redistribution rights |

### LoopMap device options

The [multi-device revision](https://github.com/facebookresearch/loopmap/pull/21)
retains the same source agreement and checkpoint. The installed wheel
family varies. No additional frameworks or drivers are packaged here.

- Optional [MLX 0.33.0](https://github.com/ml-explore/mlx/blob/v0.33.0/LICENSE)
  and [mlx-metal](https://pypi.org/project/mlx-metal/0.33.0/) on Apple Silicon.
  MLX copyright © 2023 Apple Inc., MIT. Preserve the copyright and permission
  notice for copies or substantial portions. Check the Metal wheel and
  [Apple SDK agreements](https://developer.apple.com/support/terms/) separately.
- [AMD ROCm](https://github.com/ROCm/ROCm) with the PyTorch ROCm 6.4 build,
  AMD and component contributors. [Intel XPU](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html)
  with the PyTorch XPU build, Intel and other contributors. Drivers,
  compilers, ROCm libraries and Intel oneAPI components are separately
  obtained or supplied in wheels. They have component-specific licenses
  and notices. Verify the actual build and redistribution terms before
  any bundling. No independent driver version or commercial grant is assumed.

These device options do not change FAIR use, result or attribution conditions.

### Observed transitive packages

The Windows LoopMap and Omega installations reviewed on 2026-12-18 included
the following additional dependencies. These are observations, not locks.
Follow the linked project notices for all contributors and third-party code.
No general model-output or noncommercial rule was identified in these
permissive core licenses.

- [anyio 4.16.0](https://github.com/agronholm/anyio), Alex Grönholm, MIT.
- [click 8.5.1](https://github.com/pallets/click), Pallets, BSD-3-Clause.
- [colorama 0.4.6](https://github.com/tartley/colorama), Jonathan Hartley, BSD.
- [filelock 4.6.1](https://github.com/tox-dev/filelock), Bernát Gábor and contributors, MIT.
- [fsspec 2026.9.0](https://github.com/fsspec/filesystem_spec), Martin Durant, BSD-3-Clause.
- [h11 0.16.0](https://github.com/python-hyper/h11), Nathaniel J. Smith and contributors, MIT.
- [httpcore2 2.18.1](https://github.com/pydantic/httpx2), Pydantic Services Inc. and contributors, BSD-3-Clause.
- [httpx2 2.18.1](https://github.com/pydantic/httpx2), Pydantic Services Inc. and contributors, BSD-3-Clause.
- [idna 3.22](https://github.com/kjd/idna), Kim Davies and contributors, BSD-3-Clause.
- [jinja2 3.1.6](https://github.com/pallets/jinja), Pallets, BSD.
- [markupsafe 3.0.3](https://github.com/pallets/markupsafe), Pallets, BSD-3-Clause.
- [mpmath 1.3.0](https://github.com/mpmath/mpmath), Fredrik Johansson and contributors, BSD.
- [networkx 3.7](https://github.com/networkx/networkx), NetworkX developers, BSD-3-Clause.
- [packaging 26.4](https://github.com/pypa/packaging), Packaging contributors, Apache-2.0 or BSD-2-Clause.
- [pyyaml 6.0.5](https://github.com/yaml/pyyaml), Ingy döt Net and other holders, MIT.
- [setuptools 78.1.0](https://github.com/pypa/setuptools), Setuptools contributors, MIT plus vendored components.
- [sympy 1.14.0](https://github.com/sympy/sympy), SymPy development team, BSD.
- [truststore 0.10.5](https://github.com/sethmlarson/truststore), Seth Michael Larson, MIT.
- [typing_extensions 4.16.0](https://github.com/python/typing_extensions), Python contributors and predecessors, PSF-2.0.

The Windows Torch wheel inspected contains cuBLAS, cuDNN 9.10.2.21, cuFFT, cuRAND,
cuSOLVER and CUDA runtime DLLs. The OpenCV wheels include separate third-party
license files. Python metadata alone cannot clear these binaries. Inspect
each actual wheel, its dist-info licenses, shared libraries, toolchain,
downloaded kernels and notices before any redistribution. No exhaustive
native dependency clearance or fixed transitive dependency graph is claimed.
