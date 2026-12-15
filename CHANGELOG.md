# Changelog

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
