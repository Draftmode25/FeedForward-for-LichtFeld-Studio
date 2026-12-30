# FeedForward development

## Architecture

The entry point and panel import only the host API and standard library.
The legacy panel ID, old output folder when present, and depth marker are
kept for upgrades. There is no installation-time import of Torch in the GUI.

1. `panels/main_panel.py` snapshots the controls, checks the hardware,
   and starts a background job. `installer.py` uses the bundled uv and host
   interpreter for a separate environment per model. It checks imports and
   the chosen device in a fresh process. `native_runtime.py` handles Windows python3.dll.
2. `runtime.py` launches `worker.py` with isolated Python paths, JSON settings
   over stdin and progress on stdout. The parent owns a temporary staging
   folder on the output volume. Cancellation signals the worker, then stops
   an unresponsive process after a grace period.
3. `pipeline.py` fingerprints inputs and settings, prepares images through
   `extraction.py`, dispatches the chosen adapter, and records device memory
   peaks where supported. Completed runs are renamed into place. The parent waits for
   worker exit before handing a result to LichtFeld on the UI thread.
4. `refinement.py` optionally matches mutual SIFT features in nearby frames,
   performs fundamental matrix RANSAC, joins observations, triangulates with
   the predicted cameras and checks cheirality, reprojection and parallax.
   It anchors two poses, fixes intrinsics and runs robust CPU PyCOLMAP BA
   only on a connected graph. Accepted poses replace the originals before
   depth unprojection. Sparse seed points with empty tracks never enter BA.
5. `colmap.py` handles validation, masks, optional consistency filtering,
   downsampling and text export. TIFFs contain camera-Z depth in relative
   units. The panel configures SSI depth and normals and waits for scene
   import before applying viewport settings. Training remains manual.

In **Mixed videos**, `settings.panorama_clips` lists the one-based indices
of the 360 clips. Regular images omit the `_view_NN` suffix. Use
`panorama.image_groups` to distinguish single images from complete rigs.
LoopMap pads mixed inputs to a square grid and excludes padding from depth.

For **360 videos**, `panorama.py` expands retained panoramas in clip, frame,
then yaw order, followed by top and bottom cameras for each frame. The worker
caches remaps per source resolution for the job. `pano_views_per_frame`
is the sum of `pano_count`, `pano_top` and `pano_bottom`. Legacy jobs with
vertical views default to one at each end. Multiple cameras at an end
have evenly spaced yaw and a pitch of +60° or -60°. Use
`rig.cameras` for the intrinsics of each view. The legacy `rig.known_K_px`
describes the side views. Auto-leveling uses side cameras and regular frames.
Depth support checks compare matching directions across sampled frames.
The frame budget applies before splitting and memory estimates include every
projected view. After optional refinement, the rig fit removes each known
view-to-rig rotation from the camera-to-world rotation and projects the mean
onto SO(3) with a determinant-corrected SVD. With the constraint enabled,
the depth-grid intrinsics become `T @ K_pinhole`. Camera-Z stays pixel-aligned
and export recomputes world points. Keep calibration diagnostics in the
original pinhole image grid. After masking, the exporter compares valid
same-frame rays in overlapping side and pole cameras. It rotates the
side rays into each pole's axes before comparing camera-Z values. A
median log scale per direction limits the influence of large surfaces.
Only apply a scale with multiple agreeing directions and a substantial
residual improvement. Both the seed cloud and TIFFs use the resulting
depths. The `pole_depth_alignment` report prevents reapplying corrections
when creating masked copies. Bump `DEPTH_ALIGNMENT_VERSION` if this
algorithm changes to invalidate cached constrained reconstructions.

## Model setup worker

`model_access.py` runs in a fresh process per action. The Hub client is
pinned to 2.7.0 because device polling, OAuth persistence and scoped logout
use version-specific helpers. Verify these again before upgrading. The
device grant requests only `openid profile gated-repos`. Never send an
access token as a job setting. The private worker receives any fallback
credential on a separate stdin line and discards stderr and diagnostic
tails. Keep progress messages and error classifications free of raw
responses, signed download URLs and credentials.

Specify required files, sizes and SHA-256 values from official revisions
in the registry. Update license metadata when terms change. The local
receipt includes both revisions, model identity, displayed terms and hashes
of applicable LICENSES files. Review upstream agreements before each release.
Update licensing.py, registry entries, bundled texts, the ZIP allowlist,
notices and VERSION together. Remote changes cannot be detected offline.
Check SPDX ownership before accepting code. Keep model trees, environments
and downloaded binaries out of the source archive. There is no local substitute for a Hub access check. Run the account tests with mock
credentials only. For an approved real account, check sign-in, approval,
download, cancellation, offline reopening and LoopMap Balanced with CPU
offload on the same test clip before reporting end-to-end support.

## Adding a backend

The Spec method field groups models in both dropdowns. Each selection runs
independently from images. Add a Spec in [the registry](../backends/__init__.py), an adapter module
named after its key and any packages or model controls it needs. Include
the new file in the packaging allowlist. Review source and checkpoint
licenses separately. Pin both revisions, verify local files, and add tests.
The module exports check_imports() and a reconstruct callable matching
Backend. An adapter returns a CPU Result with one View for each ordered
training JPEG. Never depend on the upstream name for pose direction.

View conventions are OpenCV axes, X right, Y down and Z forward. Poses
map camera to world. Depth is Z in the same arbitrary units as translations.
K is defined on the depth grid. The 3x3 transform T maps oriented source
pixel centers to depth pixel centers, including any crop and padding.
Invalidate padding and never infer RGB from padded pixels. The optional
RGB and world arrays use depth-grid order. Export derives world points
from camera-Z and the final poses so adjustments cannot leave stale geometry.

The exporter solves T K_source = K_depth. Internal first-pixel centers
are (0,0), so the COLMAP principal point and measured observations shift
by (+0.5,+0.5). Inverting a rigid pose gives R transpose and negative R
transpose times the center. Export uses scalar-first Hamilton quaternions.
See [COLMAP format](https://colmap.github.io/format.html) and
[LoopMap calibration](https://github.com/facebookresearch/loopmap/blob/e0c9bdab1cff5ddd8823a269ac3f5178cf75a3ae/loopmap/utils/colmap.py).

For regular LoopMap inputs, the pinned loader uses `resize_policy="crop"`
and `apply_exif=True`. FeedForward normalizes orientation when creating
training JPEGs. The adapter uses the full `source_to_inference` matrix,
including the crop offset. The manifest stores `diagnostics.crop_boxes_xyxy`
in selected frame order. The right and bottom bounds are exclusive.

For calibrated worker jobs only, `loopmap_principal_points` accepts one
`[cx, cy]` pair or `None` per selected image after sampling and filtering.
Use oriented source pixels with the first pixel center at (0, 0). These
points guide the crop and do not override estimated intrinsics. Omit the
setting for automatic center crops. Projected 360 and mixed clips use a
separate square canvas and reject this option.

LingBot 2 retains its 512 x 288 cover resize and causal loader. A future
mixed-mode checkpoint needs a separate verified adapter and matching
official runtime. Do not weaken the current configuration checks.

## Local checks

From the repository root, after installing a backend in Setup, use that
backend's Python to run the tests. The BA test requires the optional
PyCOLMAP dependency. A typical Windows example follows.

```powershell
& "$HOME\.lichtfeld\feedforward\envs\lingbot2\Scripts\python.exe" -m unittest discover -s tests -v
python tools/package_plugin.py
git diff --check
```

The local ZIP includes only allowlisted plugin files, docs, comparison
utility and notices. Inspect the archive before distribution. Do not add
upstream sources, model files, credentials, footage or datasets.

Test both a clip and its saved frame sequence. Reopen the dataset, verify
the exact camera count and depth matches, and check cancellation and an
offline run. Follow [comparison instructions](../SETUP.md#compare-results)
to compare backends. Record the GPU, memory settings and revisions.
Use overlapping views with repeated passes through a room. Inspect wall
cross sections and held-out training views. Reprojection error here is
in-sample and does not establish generalization.

## Local preview validation

Windows, RTX 4070 Ti Super, CUDA Torch 2.8.0, Python 3.12. All four pinned
source packages installed and passed imports. Both LingBot models ran
trained inference on matching frames from Robbyant's courthouse example.
LichtFeld imported a video reconstruction, matched depth sidecars, and
applied the viewport and training flags. LoopMap also ran offline with its verified trained checkpoint on 18 video
frames using Balanced and CPU offload. It stopped at pass four and exported
5,000 points. VGGT-Omega has only had untrained CUDA API and shape probes.
Long trajectories, training convergence, comparative quality and memory
estimates on other devices remain unverified.

## Standalone LoopMap worker

The worker API can reconstruct without importing LichtFeld. It does not
train or open a scene. Use Python 3.12 and uv on PATH from the unpacked
plugin directory. Run the following in one Python session. First review
the terms, including the linked model card, FAIR policy and DINOv3 license.

```python
import worker
worker.bootstrap()
from feedforward import installer, licensing, runtime
from feedforward.backends import MODELS
spec = MODELS["loopmap"]
print(licensing.notice(licensing.usage(spec)))
print(licensing.receipt(spec).name)
```

Only if you understand the restrictions, confirm the exact review identifier
printed above by entering it manually in place of the placeholder.
This records the same local acknowledgement as Setup. It cannot grant Hub
access. Obtain individual approval and download the official pinned
model.safetensors via your authorized Hub account separately.

```python
import shutil, sys, threading
licensing.record_review(spec, "paste the reviewed identifier here")
cancel = threading.Event()
installer.install_dependencies(cancel, print, spec.key,
                               uv=shutil.which("uv"), host_python=sys.executable)
```

For repeat offline runs use the existing reviewed installation and skip
the installer. Initialize cancel = threading.Event() in each new session. Update the paths below.
For video, set `input_is_images=False` and pass a single path or an ordered
list of video paths in `input_path` for one reconstruction. Use the original release environment per model, never a combined
redistribution of these runtimes.

```python
job = dict(spec.options(0), input_is_images=True, input_path="/data/frames",
           output_dir="/data/results", point_budget=100000, offline=True,
           checkpoint="/data/model.safetensors")
print(runtime.run_worker(job, cancel, print))
```

For blur filtering, set `blur_filter=True`. An omitted or zero
`blur_threshold` selects Auto. A positive value selects Custom.
The panel remembers the custom value separately from the active threshold.

For experimental VGGT-Omega or LoopMap comparisons on NVIDIA CUDA, set
`fastforks=True` in the job. The panel installs optional packages before
launching the worker. A standalone caller must first run
`accelerator.install(job, cancel, print, uv=shutil.which("uv"))` using
`accelerator` from the plugin's `backends` package. The first installation
and kernel fetch require an online job unless both are already cached.
Compare the same ordered image hashes and check `diagnostics`,
`inference_seconds`, `export_seconds` and `peak_allocated_gib` in each manifest.

The parent uses a separate environment under ~/.lichtfeld/feedforward/envs.
Do not invoke these steps inside an active plugin or reuse confidential
credentials as job settings. No gated checkpoint is downloaded implicitly.
