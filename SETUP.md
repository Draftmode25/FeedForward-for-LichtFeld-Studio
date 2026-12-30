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
- [Upgrade LoopMap in 1.3.3](#upgrading-loopmap-in-133)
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

## Upgrading LoopMap in 1.3.3

After updating FeedForward, open **Setup** and select **Iterative** and
**LoopMap**. Review the local acknowledgement if prompted. It is tied to
the LoopMap code revision. The license and model weights are unchanged.

Choose **Install Dependencies** if shown. This step needs an internet
connection to fetch the updated code. You can reuse the verified checkpoint
or select your existing local file. Run a new reconstruction to use the
updated preprocessing. Previously exported datasets stay unchanged.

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

**LoopMap accepts one or more regular or stitched 360 videos, or an image sequence.** Its trained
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
4. Follow the relevant path below. Once the checkpoint is installed, you
   can start directly from **Reconstruct** after restarting LichtFeld Studio.
   FeedForward verifies cached or manually selected files before inference.
   If you use a checkpoint outside the cache, select its path again after a restart.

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
| [LoopMap](https://github.com/facebookresearch/loopmap/blob/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae/docs/installation.md) | CUDA compute capability 7.0+ or [another supported device](#loopmap-devices). No fixed VRAM check. | 2 | Hugging Face approval for LoopMap only. |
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

Choose **Single video**, **Multiple videos**, **360 videos**, **Mixed videos (regular + 360)** or **Image folder**, then choose an output folder.
Use **Select video** or **Select image folder** for a single source. Use
**Replace** to change the selection or **Remove** to clear it.
For clips of the same type, use **Add videos** and **Move up** to arrange overlapping
views of the same scene in capture order for one COLMAP dataset. Landscape capture works best
with LingBot 2's landscape center crop. The plugin keeps the oriented
training dimensions. Standard RGB JPEGs without rotation are copied intact.
Other images become high-quality JPEGs.

For regular video and image folders, LoopMap fits the oriented inputs to
one shared grid by cropping edges before resizing. This avoids stretching
non-square frames to the nearest model resolution. Keep important details
away from the edges, especially when combining portrait and landscape shots.
The exported images keep their oriented dimensions. FeedForward maps camera
intrinsics and depth back to those images. The 360 and mixed modes keep
their square preprocessing.

FeedForward remembers clips for the current session, even when you switch
models or visit **Image folder**. **Single video** shows the first regular
clip, **Multiple videos** shows all regular clips, and **360 videos** shows
only 360 clips. Return to **Mixed videos** to see the full sequence.
**Move up** keeps hidden clips in place. **Remove** clears the selected
clip from all modes.

### Mixed regular and 360 videos

Choose **Mixed videos (regular + 360)**. Use **Add regular videos** and
**Add 360 videos** to label your clips, then arrange them in capture order.
Include overlapping views between clips so the backend can align them in
one COLMAP dataset. Both clip types share the same sampling FPS and source
frame limit. Each regular frame contributes one image, and each 360 frame
contributes the number shown under **360 extraction**. The image count and
memory estimate include both.

The 360 extraction settings, optional rig constraint and bottom-only
masking apply to the 360 clips. If automatic masking is on, it still checks
the full frame in regular clips. LoopMap uses a square inference canvas to
fit both image shapes and exports regular frames at their original aspect ratio.

### 360 video

Choose **360 videos** and use **Add videos** for one or more stitched
equirectangular clips of the same location. The panel warns about dimensions
other than 2:1. Check the projection before continuing. Raw dual-fisheye
footage needs stitching in the camera software first.

LoopMap, VGGT-Omega and both LingBot-Map versions take the projected
views. In a six-panorama Street 360 test on an RTX 4070 Ti SUPER, all
four exported 54 cameras. We used Balanced model quality for LoopMap
and VGGT-Omega and Fast for both LingBot versions. LoopMap gave the
closest agreement between overlapping depth maps in that test.
With LingBot-Map 1.0, start with a short clip and Fast model quality.
LingBot-Map 2.0 exported the
first bottom camera without a depth map at a confidence threshold of
1.5. A lower threshold can admit unreliable geometry. Inspect the ground
and camera path before training.

**360 footage can exhaust GPU memory faster than single-lens video.**
At the same sampling rate, a standard video produces one image per frame.
Each 360 panorama produces as many images as the combined number of side,
top and bottom cameras. VRAM does not necessarily grow linearly with that
count. Start with a short clip at 1 FPS. **Maximum processed frames** counts
source panoramas. Blur filtering and adaptive selection run before splitting.
With the defaults, 20 seconds at 2 FPS produces up to 40 panoramas and
320 training images. Dense (3 FPS) raises this to 60 panoramas and 480
training images. Check the projected image count and memory warning
before running. Moving through the scene gives the model more information
about depth than rotating in place.

Choose a **360 extraction** preset to control the number and size of the
views generated from each panorama. The panel shows the live total and
breakdown for every preset. The three named presets use level side cameras
and one view straight up and one straight down, both with a 110° field of view.

| Preset | Side | Top | Bottom | Total | Side yaw step | Side FOV | Size per view |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Fast | 4 | 1 | 1 | 6 | 90° | 110° | 384 x 384 |
| Balanced (default) | 6 | 1 | 1 | 8 | 60° | 90° | 512 x 512 |
| Detailed | 8 | 1 | 1 | 10 | 45° | 90° | 768 x 768 |

**Custom** starts with the selected preset and shows the six controls below.
Your edits are remembered when you switch back to Custom during the same
session. **Camera coverage** (FPS), **Model quality** and **Constrain 360 rig**
stay independent. Larger views take more disk space. The model's inference
resolution still depends on its own settings.

| Setting | Default | Range |
| --- | ---: | --- |
| Side views | 6 | 2 to 24, evenly spaced in yaw |
| Top views | 1 | 0 to 6 |
| Bottom views | 1 | 0 to 6 |
| Side FOV (degrees) | 90 | 10 to 170 |
| Side pitch (degrees) | 0 | -90 to 90, positive looks up |
| View size (px) | 512 | 64 to 2048, square |

Set either end to zero to skip it. A single camera points vertically.
Two or more cameras at an end use evenly spaced yaw angles and a pitch of
+60° or -60° so their views overlap without repeating the same direction.
All top and bottom cameras use a 110° FOV. For six total views, choose
four side, one top and one bottom with a 110° side FOV. Six sides and no
vertical views also gives six, but leaves the ground and sky incomplete.
Bottom-only masking needs at least one bottom view.

Use a field of view wider than the yaw step (60 degrees by default) to
keep adjacent views overlapping. Narrow fields of view or steep side pitches
in Custom can leave gaps. Each filename identifies the clip, retained frame within the clip
and view, for example `video_001_frame_000001_view_01.jpg`. The first view
faces the panorama center at the selected pitch. Side views turn right in sequence,
followed by the top views and then the bottom views. Balanced uses view 07
for the sky and 08 for the ground. All clips contribute to one COLMAP dataset.

**Constrain 360 rig** is on by default. It shares a center across each
frame's views, enforces their relative rotations and uses each camera's
known focal length and principal point. Turn it off to keep independent
camera estimates while still extracting all views. This runs after inference and any
pose refinement. The exporter uses the corrected cameras to unproject the
predicted camera-Z depths. When multiple overlapping side views agree,
FeedForward rescales sky and ground depths for that frame to reduce
duplicate floors and walls. This requires the rig constraint. The
`pole_depth_alignment` report in `feedforward.json` records the scales.
Stitching errors or inconsistent depth predictions
can still cause artifacts. Textureless sky, tripod occlusions and moving
objects can also lead to unreliable depth. Consider exclusion masks if needed.

In either mode, `feedforward.json` lists the camera layout and intrinsics in
`rig.cameras` and records the original predictions' deviations
under `rig.before_correction`. Each frame has RMS center spread in reconstruction
units, RMS rotation error in degrees and per-view differences from the known
intrinsics in pixels (fx, fy, cx, cy). The report uses OpenCV pixel centers.
COLMAP uses a half-pixel offset for the principal point.

### Camera coverage

For video, **Camera coverage** sets the sampling rate for each clip, with
one frame limit across the whole sequence. It works
independently of **Model quality**, which controls model-specific settings.
Image folders keep their existing frame selection controls.

| Coverage | Regular video | 360 or mixed videos | Suggested use |
| --- | ---: | ---: | --- |
| Low | 3 FPS | 1 FPS | Slow movement with lots of overlap |
| Medium | 10 FPS | 2 FPS | Default for walking through a room |
| Dense | 20 FPS | 3 FPS | Faster motion, close surfaces and turns |
| Ultra detailed | 24 FPS | 4 FPS | Short, quick passes with sufficient memory |
| Custom | 0.1 to 60 FPS | 0.1 to 60 FPS | Enter your own rate in **Frames per second** |

Mixed videos use the 360 coverage setting for all clips in the sequence.
Regular-only videos keep a separate coverage setting during the session.
For sped-up clips, FPS refers to the exported video timeline. Check overlap
between sampled frames, especially around turns.

**Automatic frame limits.** FeedForward reads the duration and average
source FPS with FFprobe or the installed worker's OpenCV. It multiplies
the duration by the requested FPS, capped at the source rate when known,
and rounds up. Adaptive selection and blur filtering can keep fewer views.
If duration is unavailable, the panel warns you and keeps a frame limit.
Check the clip length and set a manual limit in that case.

When the current budget is too small, FeedForward shows a notice and
uses the next frame budget that fits. It keeps the model settings intact.
If no preset fits, **Maximum processed frames** changes to **Custom** with
the required count. Here is how LoopMap on Balanced handles regular 30 FPS video.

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

### Skip blurry frames

Enable **Skip blurry frames** to reveal **Blur threshold**. For 360 video,
filtering happens before each panorama is split into views.

**Auto** is the default. It scores each clip or image folder separately and
rejects frames with no edge detail or less than 60% of the median positive
Laplacian variance. Uniformly soft shots may still pass, and smooth walls
may be skipped.

**Custom** reveals **Min. sharpness score**. It starts at 5.0 and accepts
values from 0.1 upward. This fixed minimum applies to all clips. Switching
to Auto and back restores the last custom value during the session.
If too few frames pass, lower the minimum or switch to Auto. The previous
fixed default of 50 could reject an entire high-resolution clip.

### System RAM and progress

FeedForward displays available physical system RAM before and during
reconstruction on Windows and Linux where supported. It refreshes about
once per second while the panel is open. The advisory warning appears
below 10% available RAM, with a threshold between 2 and 4 GiB. This is
a system-wide reading. It does not cancel a run. LoopMap can move work
to system RAM, so check both RAM and VRAM. Windows also shows committed
memory and its limit. A CPU allocator failure can occur even with free
VRAM. Close other applications, check page file space and try fewer
views or Fast quality. LoopMap offload estimates are rough. Completed
jobs record sampled system-wide peaks where available.

On the supported PyTorch path, LoopMap reports input preparation, each
refinement pass and camera/depth decoding. Adaptive stopping can finish
early. Progress percentages mark stages, not estimated time remaining.
After ten seconds without a progress event, the panel shows how long
it has been since the last update. Some backends only report whole stages.

### VRAM warnings

The panel checks total and free NVIDIA memory. It estimates memory for
the expected views before filtering, or the frame limit for image folders
and clips of unknown duration. **VRAM risk** marks coverage and quality
choices that need review. You can preview those settings, but reconstruction
is disabled when the estimate reaches 90% of available memory. This is a
precaution. Actual memory use depends on the model, scene and other GPU work.

Where possible, **Reduce coverage** suggests a lower custom FPS that fits
the estimate. It accounts for each clip's native frame rate and duration.
VRAM checks and FPS suggestions count every projected 360 view and one
image per regular frame. You can also try **Fast** or a shorter clip. Close other GPU applications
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

See the [upstream platform notes](https://github.com/facebookresearch/loopmap/blob/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae/docs/installation.md).
CPU and NVIDIA execution were checked with small test models. ROCm, XPU, MPS, MLX and older NVIDIA SM70/75 GPUs are untested on real hardware here and may fail. See the [validation limits](CHANGELOG.md#experimental-hardware-support).

### Experimental Fastforks

Select **VGGT-Omega** or **LoopMap**, choose quality first, then enable
**Advanced model settings > Fastforks (experimental)**. This opt-in
setting uses Fastforks 0.5.1 CUDA kernels. Changing quality presets or
models restores native inference. Start with a short clip. Use an NVIDIA
GPU with compute capability 8.0 or newer and a recent driver. Hardware
and driver support varies. Disable the option to return to native inference.

The first online run installs optional packages and fetches GPU-specific
kernels. Complete the usual gated model setup first. **Cached weights only**
also requires the optional packages and kernels to be cached. No additional
model checkpoint is needed. The same Meta noncommercial research and
acceptable use terms apply to the models and results.

VGGT-Omega uses the runner's precision and patch budget. Long-side grids
can be rounded internally. LoopMap retains the pass limit and stopping
controls, but replaces native acceleration, RAM offload and chunking.
The kernels can sample attention on large scenes. Results, memory use and
timings can differ. Keep the VRAM warning enabled, especially for 360 input.
Compare equivalent settings on the same frames using `feedforward.json`.
Reported inference time includes model loading and preprocessing.
`export_seconds` measures COLMAP export separately.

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

## Automatic masking

Install the selected backend's worker first. In **Reconstruct**, find
**Automatic masking** below **Skip blurry frames**. Selecting **360 videos** or **Mixed videos**
enables and expands masking. Switching to single
video, multiple videos or an image folder disables and collapses masking.
You can change either setting until you switch sources again.
In **Setup**, choose **Masking** from the **Method** menu to review model
licenses, download a preset or remove it. The same preset selection
appears under **Automatic masking**. If the model is missing, use
**Set up masking** or disable masking for the run.
Switching presets does not initiate a download. Turn off
**Cached weights only** for the initial download. No account is required
for these masking files. Reconstruction permissions remain separate.

**Lightweight** uses quantized PP-HumanSeg (1.73 MB). **Balanced** uses
the full version (6.16 MB). **Detailed** uses that detector to supply
boxes for SAM 2.1 Tiny (155.91 MB). Detailed runs more slowly and can
still miss people the detector missed. Its separate runtime brought the
test installation to about 275 MB before package caches. Disk use varies.

For a 360 walk, try **Balanced** and **Detect only in bottom views**.
The detector runs on every bottom view. Its masks extend into overlapping
side cameras. This can reduce false detections on walls but miss bystanders
or the operator when the camera tilts. Turn it off for side detection.
Top cameras skip person detection. For a horizontal-only dataset, leave
bottom-only detection off. Review the masks before training.

New runs exclude detected people without a fixed circular cutout. To
recover depths excluded by an older mask, start with an unmasked dataset
with saved depths or reconstruct again from the original footage.
Expansion grows boundaries by the chosen number of pixels. Temporal
smoothing fills video gaps where the same view in both neighboring frames
agrees. It stops at clip boundaries.

**Preview masks** shows a sample with red exclusions from the automatic
settings. It uses the middle of the first video (the first 360 clip in mixed mode), the first image or a
middle frame group from a saved dataset. Check for missed people, thin
sticks and false detections on buildings. Manual and existing masks are
combined during processing. Masks leave training photos unchanged and
cannot recover surfaces hidden in every view.

The masking worker uses CPU memory and exits automatically before
reconstruction. **Remove selected model from disk** asks for confirmation
and deletes only that preset, including its own runtime if present.
Other presets, package manager caches and datasets are separate.

FeedForward estimates poses from the original images. It filters exported
seed points and depths and writes training masks to `masks/<image stem>.png`.
Black means ignore and white means keep. This is the reverse of the manual
**Exclusion masks** input. When opening through FeedForward, check that
LichtFeld has **Ignore** selected with mask inversion off.

For an existing reconstruction, choose the original FeedForward dataset in
**Open Dataset**, open **Automatic masking** and click **Create masked copy**.
This needs space for another dataset beside the original. The copy reuses
the saved cameras. With saved depth it rebuilds the seed cloud, otherwise
the original seed points remain. Train the new dataset separately. Existing
trained splats and project files are unchanged.

### Street 360 example

The [research example](https://draftmode25.github.io/FeedForward-for-LichtFeld-Studio/#street-360)
starts with a 20-second, 3840 x 1920 stitched video at 25 FPS. We sampled
one panorama per second at fixed intervals. Custom extraction used six level
side views at 90° FOV, two top views and one bottom view, all 512 x 512.
The 20 panoramas produced 180 training images. The rig constraint was on.
LoopMap ran eight passes at 512 with balanced acceleration, CPU offload
and a 350,000-point budget on an RTX 4070 Ti SUPER.

PP-HumanSeg FP32 ran on the 20 bottom images with temporal smoothing and
14 px expansion. Manual exclusions covered missed regions, including the
camera operator in side views. Privacy editing was separate. The downloadable
video has no audio stream and uses baked-in blur. The public dataset reuses
the original reconstruction's poses and depths with reprojected redacted
photos, extra exclusions and a rebuilt seed cloud. Reconstructing the
blurred video can yield different poses and depth estimates.

The **Original-Masked** LichtFeld project and PLY contain the original
splat trained on unblurred views using Ignore masks. Masking can miss
people. Treat the 3D scene as potentially identifiable. The video and the
180 downloadable JPEGs retain their privacy blur. The project has a
redacted thumbnail and references external photos. It includes no original
JPEGs. The public COLMAP folder can be used for viewing and further work,
but retraining on it will differ from training on the original images.

LichtFeld Studio 0.5.5-dev (a323c6c48) used MRNF, 12,000 iterations,
a step multiplier of 1.0, a two-million-Gaussian cap, full resolution
and SSI-depth supervision. Extract the ZIP beside the project and relink
to `Street-360-COLMAP` if prompted. The earlier unsuffixed project and
PLY on the examples release were trained on blurred images. Review the
[Street 360 notice](https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio/releases/download/examples-v1/Street-360-Original-Masked-NOTICE.txt)
and the included FAIR agreement before use. Noncommercial research only.

## Geometry and training

**Auto-level cameras** under **COLMAP export and training** rotates cameras and points together. **COLMAP pose
refinement** installs optional PyCOLMAP and verifies real SIFT tracks in
three or more images. Insufficient coverage, low parallax or a poor
solution leave the original poses intact. This is separate from LoopMap.

**Depth confidence** and **Exclusion masks** affect points and training
depths. Confidence scales differ between models. For sky or moving objects
supply full-resolution grayscale PNG masks named after the selected output
frames, starting with `frame_000001.png` or, for 360 video, one PNG per
projected view such as `video_001_frame_000001_view_01.png`. White excludes pixels. There is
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
