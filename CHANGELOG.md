# Changelog

## 1.3.3 (2026-12-30)

- Updated LoopMap to [Meta's aspect-preserving loader](https://github.com/facebookresearch/loopmap/pull/39)
  for regular videos and image folders, including the Fastforks path.
  Inference crops are mapped back to the original oriented training images
  for COLMAP and depth export. The 360 and mixed paths keep their square
  preprocessing.
- Regular inputs can combine portrait and landscape images. LoopMap uses
  the oriented image dimensions to select a shared grid and records each
  crop in `feedforward.json`. [Calibrated worker jobs](docs/DEVELOPMENT.md)
  can supply per-image principal points for off-center crops.
- The LoopMap code revision changed. Review the local acknowledgement
  when prompted and [update dependencies](SETUP.md#upgrading-loopmap-in-133)
  in Setup. The license and model weights are unchanged.

## 1.3.2 (2026-12-28)

### Blur filtering

- Fixed a failure where **Skip blurry frames** could reject every frame
  of a high-resolution video. **Auto** calculates a threshold for each clip
  or image folder. **Custom** shows a fixed minimum sharpness score.
- The panel remembers the custom score when switching modes. Errors now
  distinguish unreadable frames from low scores and offer recovery steps.
  Frame scoring also handles Unicode paths on Windows.

### Experimental Fastforks acceleration

- VGGT-Omega and LoopMap can use Fastforks 0.5.1 on supported NVIDIA CUDA
  GPUs. Enable it under **Advanced model settings**. It is off by default.
  First use downloads separate packages and kernels. The existing gated
  checkpoints and Meta noncommercial research terms still apply.
- Fastforks replaces LoopMap's native acceleration, RAM offload and token
  chunking. VRAM use can increase. Results and speed vary by scene and GPU.
  Start with a short clip. Large 360 jobs and other GPU configurations
  were not benchmarked for this release.
- Dataset manifests record the inference engine for experimental runs
  and separate COLMAP export time. The comparison tool reports both.

## 1.3.1.1 (2026-12-26)

- FeedForward remembers selected clips during the session when you switch
  sources or reconstruction models. **Single video** shows the first regular
  clip, **Multiple videos** shows all regular clips, and **360 videos** shows
  only panoramas. **Mixed videos** restores the full sequence.
- Reordering a filtered list keeps hidden clips in place. Removing a clip
  removes it from the shared selection.

## 1.3.1 (2026-12-26)

- Fixed a repeated Setup prompt for LoopMap and VGGT-Omega after restarting
  LichtFeld Studio or changing **Cached weights only**. Reconstruction checks
  the selected checkpoint automatically. Missing or invalid weights still
  prompt you to complete Setup.
- Choose **Mixed videos (regular + 360)** to reconstruct overlapping regular
  and stitched 360 clips of one location in a single COLMAP dataset.
- Both clip types share a sampling rate and frame limit. VRAM estimates
  count each regular frame once and include all projected 360 views.
- Rig constraints and bottom-only detection apply to the 360 clips.
  Automatic masking checks the full frame in regular clips. Optional depth
  consistency checks stay within each clip and follow the same view direction.
- LoopMap fits both formats on a square inference grid and preserves the
  original proportions of regular frames in the exported dataset.

## 1.3.0 (2026-12-23)

### 360 video reconstruction

- Combine one or more stitched 2:1 equirectangular clips of one location
  into a single COLMAP dataset. The source picker warns about aspect
  ratios and groups Single video, Multiple videos, 360 videos and Image
  folder with consistent file pickers.
- Choose Fast (4 side, 1 top, 1 bottom), Balanced (6, 1, 1) or Detailed
  (8, 1, 1). Custom supports 2 to 24 side views and 0 to 6 each for
  top and bottom, with adjustable side field of view, pitch and image size.
  The panel shows the breakdown, total views per frame and image budget.
- 360 coverage has independent 1, 2, 3 and 4 FPS presets and Custom.
  Frame limits apply to source panoramas. The exporter records the clip,
  frame and camera in each filename. The comparison tool understands these names.
- Constrain 360 rig defaults on. It fits a shared center and rotation per
  frame, applies known intrinsics and checks overlapping side depths to
  reduce doubled surfaces. Diagnostics are saved in `feedforward.json`.
  Turn the constraint off to keep the model's independent poses.

### Automatic masking

- Masking starts enabled and expanded for 360 videos. Switching to another
  source disables and collapses it. Manual overrides remain available.
- Choose Lightweight (PP-HumanSeg INT8 BQ), Balanced (PP-HumanSeg FP32)
  or Detailed (SAM 2.1 Tiny with PP-HumanSeg prompts). Find licenses,
  downloads and confirmed removal under **Setup > Method > Masking**.
  CPU workers exit before reconstruction. No model files ship in the ZIP.
- Preview a sample, expand detected regions, smooth one-frame gaps or limit
  detection to bottom cameras. Detections project into overlapping side
  views. There is no fixed circular cutout. Manual exclusions still work.
- Filter seed points, saved depths and training with per-image masks.
  **Open Dataset** can create a masked copy and rebuild the cloud from
  saved depth. Training masks do not anonymize photos or videos.

### Memory, diagnostics and examples

- **360 video can exhaust VRAM much sooner than single-lens video.**
  Balanced produces eight images per sample. Try 1 FPS first. Risk labels,
  lower-FPS suggestions and the manual override use the expanded view count.
- Added system RAM readings, Windows commit warnings, estimated LoopMap
  offload RAM, sampled system peaks and CPU allocation failure guidance.
  LoopMap reports PyTorch refinement passes and time since the last update.
- Added a Street 360 research example with a silent, privacy-blurred clip,
  a redacted COLMAP dataset, a 12,000-iteration LichtFeld project and a
  trained PLY. Noncommercial research only under the applicable Meta terms.
- Tested on Windows with an RTX 4070 Ti SUPER. Apple Silicon, AMD GPU and
  Linux paths were not hardware-tested for this release and may fail.
  Keep backups and check masks, poses and scene scale before relying on results.

## 1.2.2 (2026-12-22)

### Multiple videos in one reconstruction

- Select **Reconstruct > Source > Multiple videos** to combine overlapping
  clips of one location into a single COLMAP dataset.
- Use **Add videos**, **Move up** and **Remove** to arrange clips in capture
  order. Each row has aligned controls, with **Move up** disabled on the first clip.
- FeedForward samples each clip at the selected FPS where the source allows,
  shares the frame limit across clips and estimates VRAM for the combined sequence.
- Reordering clips or changing a source file triggers a fresh reconstruction.

## 1.2.1 (2026-12-21)

### PyTorch installation

Fix [issue #2](https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio/issues/2).
Setup now gets ordinary dependencies such as `filelock` from PyPI and
reserves the PyTorch index for device-specific wheels. This preserves
uv's `exclude-newer` policy. If setup failed at **Installing PyTorch for cuda**,
update FeedForward, restart LichtFeld and retry dependency installation
or repair in **Setup**. Keep your existing uv settings.

### Camera coverage and frame limits

- Choose Low (3 FPS), Medium (10 FPS, default), Dense (20 FPS), Ultra
  detailed (24 FPS) or Custom (0.1 to 60 FPS).
- FeedForward matches the frame limit to the clip length and requested
  rate, accounting for source FPS when available. It shows automatic
  increases and uses a custom count beyond the largest preset without
  changing model quality.
- Lowering the limit manually keeps your edit. If it conflicts with the
  selected FPS, choose whether to raise the limit or lower the rate before
  starting. If the duration is unavailable, check the limit manually.
- Added the [video installation guide](https://youtu.be/QxSgL5dQl9E).

### GPU memory warnings

Higher sampling rates can increase memory use significantly on long clips.
The panel marks risky presets and disables reconstruction when estimated
usage reaches 90% of available NVIDIA VRAM. It suggests a lower FPS when
possible and rechecks memory before launching the worker. A one-run
override is available for memory warnings, including unverifiable readings.
Hardware requirements and frame mismatches still apply.

Estimates cannot guarantee a run will fit. Save your work before overriding.
Apple Silicon, AMD ROCm, Intel XPU and older NVIDIA SM70/75 paths remain
experimental and untested on physical hardware here. They may fail or
produce incorrect results. These alternatives apply to LoopMap reconstruction only.

## 1.2.0 (2026-12-18)

### Experimental hardware support

**Apple Silicon (MPS and MLX), AMD GPUs (ROCm), Intel GPUs (XPU) and
older NVIDIA SM70/75 GPUs were not tested on physical hardware for this
release.** Installation or reconstruction may fail, and results may be
incorrect. Use caution, keep backups and try a short clip before a large job.

Testing used small, untrained LoopMap networks on Windows with a Ryzen 5
9600X CPU and an RTX 4070 Ti SUPER, including CUDA with and without Triton.
The CPU-only PyTorch build was also tested. We did not validate Intel CPUs,
Linux or macOS installations, full pretrained reconstruction quality or
performance, live gated sign-in, or an end-to-end LichtFeld session for
this release. Simulated checks cannot establish hardware compatibility.

These options apply only to LoopMap reconstruction. LichtFeld Studio and
its splat trainer still require supported NVIDIA hardware. See the
[standalone worker instructions](https://github.com/Draftmode25/FeedForward-for-LichtFeld-Studio/blob/v1.2.0/docs/DEVELOPMENT.md#standalone-loopmap-worker)
for machines without a compatible host.

### Changes

- License original FeedForward code under GPL-3.0-or-later going forward.
  Earlier PolyForm and GPL distributions retain their own grants.
- Add copyright, privacy, experimental-use guidance, pinned model notices
  and the complete FAIR agreement and Acceptable Use Policy.
- Require local review for LingBot-Map 2.0 and refresh restricted model
  receipts, including manual, cached and offline paths. Hub gates remain separate.
- Write model usage notices and JSON metadata for new reconstructions.
  Restrict logged diagnostics and published settings.
- Package legal documents via the explicit allowlist. Keep existing example assets.
- Update LoopMap to [7b8a2a77](https://github.com/facebookresearch/loopmap/commit/7b8a2a7762b6545a3fb1912db3787881d6349a1a)
  for automatic device selection, portable PyTorch acceleration, ROCm,
  Intel XPU, Apple MPS, optional MLX and CPU. Keep the checkpoint, CUDA
  acceleration presets, training settings and other backend pins.
- Match dependency installation, memory reporting and offload behaviour
  to the selected LoopMap device. Document standalone worker use.

## 1.1.0 (2026-12-16)

### LoopMap acceleration

- Update LoopMap to [08f4522114](https://github.com/facebookresearch/loopmap/commit/08f4522114d45e253822280084aba8336fad9a29).
  After updating the plugin, the next LoopMap run refreshes the backend
  and reuses the verified checkpoint. Internet access is needed for setup.
- Install optional Triton support in the Windows LoopMap environment.
  **Auto** uses Balanced when supported and falls back to PyTorch if the
  Triton probe fails. The first run may take longer while kernels compile.
- Use INT8 storage for supported weights with memory-efficient inference
  enabled. **Off** disables acceleration and INT8 storage.
- Keep the existing panel layout and add one **Acceleration** selector
  under **Advanced model settings** with Auto, Balanced, Low VRAM, Sparse
  and Off. Sparse can affect reconstruction accuracy.
- Show the active backend during reconstruction and record the acceleration
  preset, weight quantization and chunk size in `feedforward.json`.

### Local benchmark

On one RTX 4070 Ti SUPER, LoopMap inference on the same 120 street frames
took 53.11 seconds in 1.0.0 and 20.97 seconds in 1.1.0 with five passes
each and a warm Triton cache. Peak GPU allocation fell from 6.31 to 3.31 GiB.
These measurements cover reconstruction only. Results vary by scene and GPU.

## 1.0.0

First packaged GitHub release of FeedForward for LichtFeld Studio.
Includes the four reconstruction backends, guided setup, adaptive frame
selection, COLMAP export and automatic scene loading from 0.3.7.
The plugin keeps its existing settings and model environments.

## 0.3.7

- Explain the minimum sharpness score and open Advanced model settings when selecting Custom model quality.
- Publish the multi-model FeedForward plugin under PolyForm Noncommercial 1.0.0 for original code. Earlier GPL grants remain unchanged.
- Update the Marketplace URL after the initial rebranding.

## 0.3.6 (local preview)

- Shorten the displayed plugin name to Feed Forward and stabilize the reconstruction layout.
- Group frame sampling controls, add Automatic and Custom frame limits and move optional camera refinement to the bottom.

## 0.3.5 (local preview)

- Show only VGGT-Omega for LoopMap on Reconstruct. Keep the last independent
  model selection when switching back to Feed-forward.

## 0.3.4 (local preview)

- Keep the Feedforward model preference in Reconstruct and simplify Setup.
- Group the Custom FPS field directly below Camera coverage.

## 0.3.3 (local preview)

- Add Low, Medium, Dense and Custom video sampling with a coverage preview.
- Account for the source frame rate and warn when the frame budget limits coverage.
- Start with LoopMap and remember the separate feed-forward model, initially VGGT-Omega.

## 0.3.2 (local preview)

- Show the one-time code in a large sign-in panel before opening the browser.
- Group model choices by reconstruction method in Setup and Reconstruct.
- Document model installation, separate access requests and LoopMap input.
- Handle float32 rounding in the homogeneous row of valid camera poses.

## 0.3.1 (local preview)

- Guide gated model setup through Hub device sign-in, masked read tokens,
  official license pages, individual requests and per-file access checks.
- Verify pinned checkpoint sizes and hashes, reuse the Hub cache, and
  support background downloads, cancellation, repair and offline checks.
- Keep account credentials separate from scene settings and diagnostics.

## 0.3.0 (local preview)

- Rename the plugin FeedForward and keep the legacy panel identifier.
- Isolate four selectable backends, pin official source and checkpoint revisions,
  and keep model dependencies in per-backend worker environments.
- Track each training image and its pixel transform, correct COLMAP center
  coordinates and write per-run measurements for reproducible comparisons.
- Add adaptive sampling, masks, voxel and outlier filters, depth agreement tests,
  and optional pose adjustment with verified SIFT tracks.
- Preserve depth, normal generation, auto-level, timing, manual dataset opening
  and the small post-import viewport settings.

## 0.2.8

- Install missing dependencies from **Extract, Reconstruct & Load** and
  continue reconstruction when setup succeeds.
- Align file and folder pickers with the other controls at every panel width.

## 0.2.7

- Restore optional geometry presets with the same confidence threshold in
  every preset. Balanced remains the default.
- Let field labels grow and wrap with the panel, and rename the normals
  checkbox to **Use normals**.

## 0.2.6

- Restore the original checkpoint-sized model input and COLMAP camera
  calibration. The default model uses a 512 × 288 landscape center crop.

## 0.2.5

- Remove the geometry presets and restore even point sampling with a single
  confidence threshold.

## 0.2.4

- Correct camera focal lengths for square-pixel images so COLMAP frustums
  match the footage aspect ratio and the initial points use the same calibration.

## 0.2.3

- Match the streaming model's input to the source aspect ratio, preserving
  much more of portrait and non-widescreen footage.
- Add Balanced, Nearby surfaces, and Distant surfaces presets for the
  initial point cloud.
- Enable LichtFeld Studio's normal supervision and automatic generation
  of missing normal maps by default when importing a dataset.

## 0.2.2

- Dataset imports apply the smallest point size and camera frustum scale after
  LichtFeld finishes loading, including when the Training tab is active.
- Automatic frame count samples the full source at the chosen video FPS, up to
  1,200 frames. Manual caps also spread frames across the full source.
- Automatic keyframes limit the persistent GPU cache while keeping predictions
  for every sampled frame.

## 0.2.1

- Added a live elapsed timer and a final duration for reconstruction.
- Fixed OpenCV loading in Windows vcpkg builds and made setup display the
  dependency check failure ahead of compiler warnings.

## 0.2.0

First public version of the plugin.

- Reconstructs video and image sequences into a COLMAP dataset and opens the
  cameras and initial point cloud in LichtFeld Studio.
- Exports optional depth maps for supported LichtFeld training builds and
  offers auto-leveling from the camera orientations.
- Reopens saved datasets and provides in-app hardware and storage checks,
  dependency installation, and third-party license notices.
