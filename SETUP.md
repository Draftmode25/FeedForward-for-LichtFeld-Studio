# FeedForward installation and user guide

Original FeedForward code © 2026 Joshua Trapani (Draftmode25),
[GPL-3.0-or-later](LICENSE). Review [model and runtime terms](THIRD_PARTY_NOTICES.md)
and [privacy](PRIVACY.md) before installation. Keep backups. This experimental
tool can fail, lose data or produce artifacts, incorrect poses and geometry
at relative scale. Independently validate any precision or safety application
and check prohibitions before use.

Install the plugin once. Then install only the models you want to use.
[Watch the installation guide on YouTube](https://youtu.be/QxSgL5dQl9E)
or follow the steps for [the Marketplace](#install-from-lichtfeld-studio) or [a plugin ZIP](#install-from-a-zip).

- [Check hardware, storage and model requirements](#hardware-and-storage)
- [Choose a reconstruction method](#choose-a-reconstruction-method)
- [Install packages and model weights](#model-access)
- [Find the sign-in code](#sign-in-with-a-browser)
- [Check model approval and download](#request-access-and-download)
- [Troubleshoot setup](#if-setup-stops)
- [Run a first reconstruction](#reconstruct)

## Install from a ZIP

Close LichtFeld Studio before replacing plugin files. Download FeedForward.zip
from the [plugin release](https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio/releases/latest)
and extract it into `%USERPROFILE%\.lichtfeld\plugins` so that
`feedforward/pyproject.toml` is directly inside the plugin folder. If upgrading
an existing `lingbot_map2_sfm` installation, copy the contents into that
directory instead and keep its settings and environment. Load only one copy.
The plugin keeps the old panel ID and recognizes prior dataset folders.

## Install from LichtFeld Studio

Use LichtFeld Studio 0.4.2 or newer with plugin API 1. This installs the
published default branch. The second screenshot shows the old repository name.
Copy the new URL below.

1. Click the puzzle-piece icon at the bottom of the left toolbar to open the
   **Plugin Marketplace**.

   ![LichtFeld Studio viewport with an arrow pointing at the Plugin Marketplace icon](docs/assets/open-plugin-marketplace.png)

2. Expand **GitHub URL or shorthand**, paste the repository URL below, and
   click **Install**.

   ```text
   https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio
   ```

   ![Plugin Marketplace with the repository URL entered and an arrow pointing at the Install button](docs/assets/install-from-github.png)

3. Load **Feed Forward** and open its tab. Check your startup preference
   after updating from the old project name.
4. Open **Setup**. Check the detected GPU and available storage. See
   [Hardware and storage](#hardware-and-storage) for the Windows prerequisites,
   including the additional build tools for LingBot-Map 2.0.

## Choose a reconstruction method

Both **Setup** and **Reconstruct** share two dropdowns. **Method** changes
the available models. **Model** selects the one engine for the entire run.

| Method | Model | What happens to your footage |
| --- | --- | --- |
| Feed-forward | LingBot-Map 1.0 | Streams images using the legacy model. |
| Feed-forward | LingBot-Map 2.0 | Streams images with the public causal checkpoint. |
| Feed-forward | VGGT-Omega | Default standalone model. Processes all selected images in one pass. |
| Iterative | LoopMap | Default active model. Encodes the images once and improves its own predictions over several passes. |

**First launch** selects **Iterative** with **LoopMap**. In **Reconstruct**,
**Feedforward model** is fixed to **VGGT-Omega** for LoopMap. Switch **Method**
to **Feed-forward** to choose LingBot-Map 1.0, LingBot-Map 2.0 or VGGT-Omega.
The active method and last model for each method are saved between sessions.
Choosing a model does not grant access or automatically install both models.

**LoopMap accepts one video, multiple clips or an image sequence.** Its trained
checkpoint includes its own VGGT-Omega-based network. The underlying
network cannot be replaced by another model from the dropdown. You do not need to install
VGGT-Omega, run LingBot first or supply a COLMAP reconstruction.
The [official LoopMap implementation](https://github.com/facebookresearch/loopmap)
refines its own internal state. FeedForward cannot use it to correct poses
from a different engine. To rerun existing footage, select the dataset's
`images` folder as a new image source. To simply inspect a completed COLMAP
dataset, use **Open Dataset**.

Optional **COLMAP pose refinement** is a separate step under **Optional camera refinement** at the bottom of Reconstruct. It checks feature matches and adjusts cameras within
the current run when enough reliable observations exist.

## Model access

### Install the selected backend

1. Under **Setup**, choose **Method** and **Model**. Read the restrictions
   and choose **Open Model License**. For Meta models, the FAIR terms cover
   the model and outputs and restrict use to noncommercial research.
2. For LingBot-Map 2.0, LoopMap or VGGT-Omega, check **I understand the restrictions** if applicable.
   This local reminder is tied to the model, pinned revisions and license
   details. It neither accepts official terms nor sends an access request.
   LingBot 2 is public but has CC BY-NC, FAIR encoder and DINOv3 terms.
   Acknowledgement is per backend and revision on this OS account, including manual,
   cached and offline use. After a terms update, return here to review again.
   Read the [FAIR license and policy](LICENSES/FAIR-Noncommercial-Research-License-v1.txt).
3. Click **Install Dependencies** if shown. Leave LichtFeld open during the
   download and import checks. You can cancel and retry. **Repair Dependencies**
   means the packages have already been detected. A separate checkpoint check
   follows because installed Python packages alone cannot reconstruct a scene.
4. Follow the relevant path below. Setup skips completed steps. If the
   checkpoint is already verified, you can go straight to reconstruction.

### Public LingBot models

Acknowledge LingBot 2 first. No Hugging Face login is needed for these public files. Select **Download Model** to prepare the
computer for offline work or start **Extract, Reconstruct & Load** in
**Reconstruct** to install missing packages and weights on first use.
LingBot 1 uses the balanced streaming weights. LingBot 2 uses the public
causal model without global loop correction.

### Sign in with a browser

For **LoopMap** or **VGGT-Omega**, if your username already appears, skip
to [Request access and download](#request-access-and-download).

1. Click **Sign in to Hugging Face** in **Setup**. Wait for the large
   **Hugging Face sign-in code** above the buttons. Keep this code private.
2. Read the code or choose **Copy code**. Then click **Open Hugging Face**.
   The code stays in LichtFeld while you switch windows. If your browser
   does not open, type the displayed verification address in your browser.
3. Sign in on Hugging Face, enter the code exactly as shown and confirm the
   account. Allow only profile and gated read access. Cancel if asked for
   write access. Never enter your Hugging Face password in LichtFeld.
4. Return to **Setup**. The prompt clears when authorization finishes.
   Wait for your username and the file access result. If you copied the
   code, clear your clipboard when finished.

### Request access and download

1. If **Download Model** is already available, skip to step 4. Otherwise
   choose **Request Access**. This opens the official
   [LoopMap](https://huggingface.co/facebook/loopmap) or
   [VGGT-Omega](https://huggingface.co/facebook/VGGT-Omega) page.
2. Use the same account as in LichtFeld. Read the terms and data sharing
   notice. Submit the request yourself if you agree. The two approvals
   are independent. Signing in alone does not grant access.
3. Return to **Setup** and choose **Check Access**. This checks each pinned
   file. If approval is pending, you can use another model and check again
   later. Closing LichtFeld does not cancel a submitted request.
4. Click **Download Model**. Progress shows the transfer size. Wait while
   FeedForward checks the downloaded files against their SHA-256 hashes.
5. When ready, choose **Choose input for LoopMap** or **Go to Reconstruct**
   for VGGT-Omega. This opens the reconstruction controls without launching a
   job. Pick the input and output, then click **Extract, Reconstruct & Load**.
   Inspect the scene before starting training yourself.

### If setup stops

| What you see | What to do |
| --- | --- |
| No sign-in code | Return to **Setup**. Public models, cached weights and existing sessions can skip sign-in entirely. |
| Expired or cancelled code | Start sign-in again and use the newest code. |
| Wrong username | Expand **Hugging Face account** and choose **Switch Account**. Check the browser account too. |
| Pending or refused file access | Check the official model page and account. A generic refusal can also mean limited token permissions. |
| Checkpoint missing or incomplete | Check free space, clear an incorrect local path, turn off **Cached weights only** and retry the download. |
| Package import check failed | Check the GPU and Windows prerequisites, then choose **Repair Dependencies**. |
| PyTorch setup fails on `filelock` with `exclude-newer` enabled | Update FeedForward and run **Repair Dependencies**. Setup now uses PyPI for ordinary dependencies and keeps your uv age limit. If the cutoff excludes a required build, retry once it qualifies. |

### Account and privacy

Under **Other sign-in options** or **Hugging Face account**, choose **Create
Read Token** to create a fine-grained personal token on Hugging Face. Enable
only read access to public gated repositories you can access. Paste it in
the masked **Use Access Token** dialog. Never paste a password, put tokens
in paths, or include them in diagnostics. Clear your clipboard after use.

New sign-ins use the official Hub credential manager in a separate
`feedforward-auth` folder under the user's Hugging Face home. All FeedForward
backends share it. Protect your OS user account and cache directory. **Switch
Account** starts a new browser authorization. **Sign Out of FeedForward** removes
plugin-managed Hub credentials and disconnects external sessions locally.
It leaves Git, browser and external Hub logins unchanged. **Use Existing Hub
Session** reconnects to the machine's active Hub account. Revoke a compromised
token in [Hugging Face settings](https://huggingface.co/settings/tokens).

### Cache and recovery

Only required files are downloaded. The Hub client retries transient
interruptions with byte-range resume when supported. Cancelling or closing
the app can discard the unfinished file. **Retry Download** reuses completed
files and can replace a corrupt cached file. Do not move the cache during a
transfer. If a network check fails, verify connectivity and retry.

**Select existing checkpoint or work offline** accepts authorized official
files. Select the matching `lingbot-map.pt`, `vggt_omega_1b_512.pt` or LoopMap
`model.safetensors`. For LingBot 2 choose the matching official config JSON
and weights, with adjacent `SHA256SUMS` for Safetensors. Choose **Validate
Checkpoint**. Clear the manual path to return to the Hub cache. Install
dependencies first, then use **Cached weights only** to prevent downloads.
A verified cached file is evidence of local readiness only. You must retain
the rights to use it under the applicable upstream terms.

## Hardware and storage

### Can I run the plugin?

FeedForward requires LichtFeld Studio **0.4.2 or newer** with plugin API
**1.x**. Windows is the tested platform. LichtFeld also supports Linux
source builds. FeedForward has not been validated end to end on Linux.

The [Windows download portal](https://portal.lichtfeld.io/) lists NVIDIA
RTX 20 series or newer and driver 570 or newer. The [LichtFeld source project](https://github.com/MrNeRF/LichtFeld-Studio)
also lists GTX 16 series at the same compute capability minimum (7.5).
Check the requirements for your specific build. For splat training,
[LichtFeld's FAQ](https://lichtfeld.io/) advises at least 8 GB of VRAM.
Training is a separate step with its own memory needs.

**No compatible NVIDIA GPU?** You can still reconstruct a COLMAP dataset
using the [standalone LoopMap worker](docs/DEVELOPMENT.md#standalone-loopmap-worker)
with Python 3.12 and uv. See [LoopMap devices](#loopmap-devices) for
experimental platforms. Transfer the result to a supported machine for training.

### Which model will run?

These are FeedForward's checks for reconstruction. The frame count is the
minimum number of usable views left after sampling and filtering.

| Model | Compute and memory | Minimum views | Setup |
| --- | --- | ---: | --- |
| [LoopMap](https://github.com/facebookresearch/loopmap/blob/7b8a2a7762b6545a3fb1912db3787881d6349a1a/docs/installation.md) | CUDA compute capability 7.0+ or [another supported device](#loopmap-devices). No fixed VRAM check. | 2 | Hugging Face approval for LoopMap only. |
| [LingBot-Map 1.0](https://github.com/Robbyant/lingbot-map/tree/238d9d73725a60b38de36b305494a8464f73dbb6) | NVIDIA CUDA, native BF16, 8 GiB VRAM | 8 | Public weights. Uses PyTorch attention. |
| [LingBot-Map 2.0](https://github.com/Robbyant/lingbot-map-v2/tree/6d38be3d17a5ed926d6e1f9edc2eb23e9e7d94cf) | NVIDIA CUDA, native BF16, 8 GiB VRAM | 8 | Public weights. Requires FlashInfer build tools below. |
| [VGGT-Omega](https://github.com/facebookresearch/vggt-omega/tree/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6) | NVIDIA CUDA, native BF16, 8 GiB VRAM | 2 | Separate Hugging Face approval. |

For the last three models, FeedForward checks the first visible CUDA device
for compute capability **8.0 or newer** and **8 GiB nominal capacity**.
An RTX 20 series card can run LoopMap but lacks native BF16, even with
8 GiB or more. On a multi-GPU machine, memory on separate cards does not
add up for these checks.

### What do I need to install?

The plugin uses LichtFeld's embedded Python and uv to install PyTorch 2.8.0
and model dependencies in separate environments. The NVIDIA build targets
CUDA 12.8. Allow internet access for initial package and model downloads
and any required [Hugging Face authentication](#model-access).

**LingBot-Map 2.0 only** uses FlashInfer and may compile kernels on the
first frame. On Windows install CUDA Toolkit 12.8 and the Visual Studio 2022
**Desktop development with C++** workload with MSVC x64 and a Windows SDK.

### How much memory and disk space should I plan for?

- **GPU memory.** Start with **Balanced** on a 16 GiB GPU. On smaller
  cards, stop training, choose **Fast** and test a short clip. The 8 GiB
  check cannot guarantee a run will fit. For example, [Meta's VGGT-Omega benchmark](https://github.com/facebookresearch/vggt-omega/blob/48b23c8ce72c9a8fcf987f0d7f43d8e4870759f6/README.md#runtime-and-gpu-memory)
  measured 9.66 GB for 50 frames and 13.37 GB for 100 at 624 x 416 on an
  A100. FeedForward presets use different resolutions and can give different results.
- **System RAM.** FeedForward has no fixed RAM check. CPU inference and
  offloading use system memory. Reduce the frame count if RAM runs low.
- **Storage.** Budget about 20 GiB free for a first NVIDIA setup, including
  roughly 12 GiB for the environment and 4.3 GiB for one checkpoint.
  Leave extra room for package caches, extracted frames, datasets and splats.
  Each backend has its own environment under
  `%USERPROFILE%\.lichtfeld\feedforward\envs` on Windows. uv can reuse
  cached wheels and Hugging Face stores checkpoints in its shared cache.

## Reconstruct

For a first test on a 16 GiB GPU, select **Balanced** and a short clip.
For LoopMap, open **Advanced model settings** and leave **Memory-efficient inference**
and **Offload to system RAM** enabled. Adaptive stopping can end the run
before the maximum number of passes.

Choose **Video**, **Multiple videos** or **Image folder** and an output folder.
For multiple clips, use **Add videos** and **Move up** to arrange overlapping
views of the same scene in capture order for one COLMAP dataset. Landscape capture works best
with LingBot 2's landscape center crop. The plugin keeps the oriented
training dimensions. Standard RGB JPEGs without rotation are copied intact.
Other images become high-quality JPEGs. Use one aspect ratio for LoopMap.

### Camera coverage

For video, **Camera coverage** sets the sampling rate for each clip, with
one frame limit across the whole sequence. It works
independently of **Model quality**, which controls model-specific settings.
Image folders keep their existing frame selection controls.

| Coverage | Target | Suggested use |
| --- | ---: | --- |
| Low | 3 FPS | Slow movement with lots of overlap |
| Medium | 10 FPS | Default for walking through a room |
| Dense | 20 FPS | Faster motion, close surfaces and turns |
| Ultra detailed | 24 FPS | Short, quick passes recorded at 24 FPS or higher |
| Custom | 0.1 to 60 FPS | Enter your own rate in **Frames per second** |

**Automatic frame limits.** FeedForward reads the duration and average
source FPS with FFprobe or the installed worker's OpenCV. It multiplies
the duration by the requested FPS, capped at the source rate when known,
and rounds up. Adaptive selection and blur filtering can keep fewer views.
If duration is unavailable, the panel warns you and keeps a frame limit.
Check the clip length and set a manual limit in that case.

When the current budget is too small, FeedForward shows a notice and
uses the next frame budget that fits. It keeps the model settings intact.
If no preset fits, **Maximum processed frames** changes to **Custom** with
the required count. Here is how LoopMap on Balanced handles a 30 FPS source.

| Clip | Requested coverage | Requested views | Frame limit |
| --- | --- | ---: | --- |
| 10 seconds | Medium, 10 FPS | 100 | 120 (Balanced) |
| 20 seconds | Medium, 10 FPS | 200 | 240 (High Quality frame budget only) |
| 60 seconds | Medium, 10 FPS | 600 | Custom, 600 |
| 60 seconds | Ultra detailed, 24 FPS | 1,440 | Custom, 1,440 |

**FPS / frame limit mismatch.** If you then type a smaller limit, the
panel keeps your edit and disables reconstruction. Choose **Match limit**
to raise it or **Lower to** to fit the clip into the smaller budget when
possible. For example, 120 frames over 60 seconds allows 2 FPS. Changing
the requested FPS again can raise the limit. A higher limit is fine because
it does not force additional frames.

Sampling faster can capture intermediate positions already in the recording.
If a wall was always occluded or filmed from only one direction, record
another pass with sideways motion and overlapping views.

**Fixed interval** samples the whole clip at the chosen FPS subject to a
frame ceiling. **Adaptive** scores a pool up to three times the ceiling by
sharpness, tracked motion, track loss and residual flow after a homography.
It retains the first and last usable views. These are parallax cues, not
measurements of translation. Inspect turns and low-texture sections.

With **Skip blurry frames** enabled, images below **Min. sharpness score**
are skipped. The default is 50. This is Laplacian variance, an edge detail
score that can exceed 100. Lower it if smooth surfaces lose too many views.

### VRAM warnings

The panel checks total and free NVIDIA memory. It estimates memory for
the expected views before filtering, or the frame limit for image folders
and clips of unknown duration. **VRAM risk** marks coverage and quality
choices that need review. You can preview those settings, but reconstruction
is disabled when the estimate reaches 90% of available memory. This is a
precaution. Actual memory use depends on the model, scene and other GPU work.

Where possible, **Reduce coverage** suggests a lower custom FPS that fits
the estimate. You can also try **Fast** or a shorter clip. Close other GPU applications
and use **Recheck VRAM** to refresh the reading. If memory cannot be verified
or several NVIDIA GPUs are detected, confirm the risk manually. The estimate
does not apply to explicitly selected CPU or non-NVIDIA LoopMap devices.

**Override VRAM warning for one run** enables the selected settings.
Changing the FPS, frame limit or model settings clears the override. It
cannot bypass a frame mismatch or a model's hardware requirements.
FeedForward checks memory again before launching the worker. A run can
still run out of memory or fail. Save your work before overriding.

### Model quality

**Custom (edit advanced settings)** opens **Advanced model settings** with
the current values. A named preset resets the model options and automatic
frame limit. Set any manual frame limit after selecting the preset.

| Backend | Starting frame limits, Fast / Balanced / High Quality | Main differences |
| --- | --- | --- |
| LingBot 1 | 160 / 320 / 512 | Camera iterations and persistent interval |
| LingBot 2 | 320 / 1200 / 1200 | 96 / 320 / 512 persistent frames, compact BF16 weights on Fast |
| VGGT-Omega | 32 / 64 / 88 | 384 or 512 long side, or balanced 512 pixel budget |
| LoopMap | 48 / 120 / 240 | 2 / 8 / 16 passes, 384 or 512 long side, adaptive cutoff |

Under **Maximum processed frames**, choose **Automatic** to match video coverage or **Custom** for a manual budget. Editing inference
options selects **Custom**. Both LingBot integrations require eight usable
views. VGGT-Omega processes all images together. LoopMap refines its own
state from images. CPU offload requires memory-efficient mode. Reduce chunk
size to save working memory, down to 8192 tokens. LoopMap provides no
trained confidence map.

### LoopMap devices

These device options apply only to the reconstruction worker. The
[editor and trainer requirements](#hardware-and-storage) still apply when
using the plugin inside LichtFeld.

Setup selects a PyTorch 2.8.0 wheel family from operating system and driver
hints. The worker checks actual availability before inference. Auto prefers
CUDA or HIP, then Intel XPU, Apple MPS and finally CPU. Available devices
depend on the installed build. No device menu is required.

| Target | Requirements and behaviour |
| --- | --- |
| NVIDIA | CUDA 12.8 build, SM70 or newer. FP16 for SM70/75 and BF16 for SM80+. |
| AMD GPU | Linux ROCm 6.4 wheel, compatible GPU and drivers. PyTorch exposes HIP through its CUDA namespace. |
| Intel GPU | XPU wheel and compatible Intel drivers on Linux or Windows. |
| Apple Silicon | Standard macOS arm64 PyTorch uses MPS. Optional native MLX (macOS 15+ arm64) uses the same verified safetensors. |
| CPU | Float32 PyTorch. No CUDA or dedicated VRAM required. Use a small frame count first. Large jobs can exhaust RAM or take a long time. |

For diagnostics or a mixed-hardware machine, set the process environment
variable `FEEDFORWARD_LOOPMAP_DEVICE` before launching to `auto`, `cuda`,
`rocm`, `xpu`, `mps`, `mlx` or `cpu`. To opt into MLX, set `mlx` on
Apple Silicon and repair dependencies. Repair also switches wheel families
after a hardware change. Clear the override to restore automatic selection.
Explicit requests fail if the device is unavailable. Inference errors
do not trigger an automatic CPU rerun. Use a fresh dataset when comparing
devices so matching previous results are not reused.

See the [upstream platform notes](https://github.com/facebookresearch/loopmap/blob/7b8a2a7762b6545a3fb1912db3787881d6349a1a/docs/installation.md).
CPU and NVIDIA execution were checked with small test models. ROCm, XPU, MPS, MLX and older NVIDIA SM70/75 GPUs are untested on real hardware here and may fail. See the [validation limits](CHANGELOG.md#experimental-hardware-support).

### LoopMap acceleration

On first use after upgrading, connect to the internet so the plugin can
refresh the LoopMap package. Your existing verified weights stay in place.
For Windows CUDA, setup also attempts to install triton-windows 3.4.0.post21
in the isolated LoopMap environment. The first run can spend time compiling kernels.

Leave **Advanced model settings > Acceleration** on **Auto** for normal use.
It selects Triton where supported, portable PyTorch on other compatible
accelerators, or ordinary PyTorch on CPU. MLX uses native kernels. Progress shows which path ran. Look in
`feedforward.json` under `diagnostics` for the actual acceleration preset,
weight quantization and token chunk size.

- **Balanced** switches to sampled attention on larger inputs.
- **Low VRAM** reduces caching and caps chunks at 16,384 tokens when memory-efficient inference is enabled.
- **Sparse** uses sampled attention even on small inputs and can affect accuracy.
- **Off** disables acceleration and INT8 weight storage while keeping your chunk and offload controls.

Explicit presets can use portable PyTorch without Triton. Try **Off** for
troubleshooting. Memory-efficient mode can use INT8 trunk weights on
accelerators. CPU runs without weight quantization. CPU and Apple unified
memory paths skip redundant host offload. The manifest records the actual
device and engine. Unavailable peak-memory counters are null.

## Geometry and training

**Auto-level cameras** under **COLMAP export and training** rotates cameras and points together. **COLMAP pose
refinement** installs optional PyCOLMAP and verifies real SIFT tracks in
three or more images. Insufficient coverage, low parallax or a poor
solution leave the original poses intact. This is separate from LoopMap.

**Depth confidence** and **Exclusion masks** affect points and training
depths. Confidence scales differ between models. For sky or moving objects
supply full-resolution grayscale PNG masks named after the selected output
frames, starting with `frame_000001.png`. White excludes pixels. There is
no automatic sky detector.

**Minimum supporting views** tests up to four temporal neighbors. Try 1
with 0.05 relative depth tolerance. Points behind a closer surface or
outside a camera's field of view receive no vote from that camera. Samples
with no visible tests remain eligible. This preserves edges and can leave
unverified ghosts. Pixel stride, seed distribution, point budget, voxel
size and isolated point removal only affect the initial cloud. Voxels use
relative scene units. Start at zero and check thin structures.

The dataset contains `images/`, `sparse/0/`, optional `depths/` and
`feedforward.json`. Matching jobs may be reused. Choose **Force a separate
dataset** to repeat a job. Use **Open Dataset** for old scans. Inspect the
small camera frustums and points before training. **Use normals** requests
missing normal generation at training start on supported builds.

## Compare results

Run one backend, then use its exported `images` folder as input to another.
Select **Fixed interval**, turn off blur rejection, and use a budget at
least equal to the first run's count. Choose a separate output parent.

```powershell
python tools/compare.py "D:\scans\first" "D:\scans\second"
```

The tool verifies hashes and frame order. Compare visible agreement with
the number of tests and unverified samples. Reprojection error needs real
tracks. Inspect the same viewpoints for wall separation, holes, drift and
floaters. Inference time includes model loading and any compilation. Warm
the caches before measuring speed. Review source basenames in the JSON
before sharing.

## Sharing and exports

Read MODEL_USAGE_NOTICE.txt and the model_usage object in feedforward.json
before using a reconstruction. The legacy LingBot 2 PyTorch file is verified
against the SHA-256 in the pinned config. Verify provenance independently. Existing datasets reused in place
are not rewritten. Use a fresh reconstruction for new notices. Keep a copy
of the notice alongside subsequent PLY, project and render exports. Host
exports do not automatically embed it. Clear input, privacy and model rights
before sharing. A notice alone grants no permission.
