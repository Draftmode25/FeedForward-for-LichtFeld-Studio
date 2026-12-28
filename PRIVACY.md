# FeedForward privacy and data handling

## What stays on the computer

FeedForward processes selected files, masks and camera information locally.
It invokes local FFmpeg/ffprobe or OpenCV, and runs inference and optional
PyCOLMAP refinement in a separate Python process. It asks LichtFeld Studio
to import the result and configure training options. Training, project storage,
rendering and exports are handled by the host. The integration has no
footage upload or analytics endpoint. Network drives and sync clients may
transmit files you place there. Only use inputs you have rights and any
necessary consent to process and disclose.

Dataset folders include images, poses, points, possibly depths and normals,
a model notice and a JSON manifest with settings, source basenames or frame
identifiers, hashes, GPU details, timings and diagnostics. Images can carry
metadata. Filenames and host logs can expose personal information. Inspect
files before sharing. Never use secrets in names, paths or settings.

Automatic masking runs locally. The masks guide processing and training.
The photos in the dataset and any masked copies still show the original
people and scene. Previewing writes a sample to
`~/.lichtfeld/feedforward/previews/mask-preview.jpg`, replacing the
previous preview. The system image viewer may keep its own history.
Delete the preview separately when no longer needed. Temporary masks
are staged during processing. Interrupted jobs may leave temporary files.
Saved datasets include masks, hashes, model identifiers and settings.

## When connections occur

Enabling experimental Fastforks installs optional packages from PyPI
under the selected environment's `optional/` folder. Its CUDA loader
may request GPU-specific kernel binaries from Hugging Face
(`fastforks/kernel-libs`) and cache them in the user Fastforks cache.
FeedForward passes the verified checkpoint locally. **Cached weights only**
blocks installation of missing Fastforks packages and sets
`FASTFORKS_OFFLINE=1` for kernel loading.

An explicit masking download requests public files from Hugging Face
without a sign-in. Detailed also installs dependencies from PyPI using
uv. Each preset has a directory in `~/.lichtfeld/feedforward/masking/`.
Removing a preset leaves package caches, previews and existing datasets
in place.

Installation and repair use the host's uv, PyPI and PyTorch indexes and
GitHub source archives. Build steps and dependencies may fetch additional
resources. Model checks, access requests, account identity checks and
weight transfers can contact Hugging Face and delivery providers. Browsers
open links you choose. Services may see IP addresses, account details,
request headers and requested models. Review the [Hub privacy policy](https://huggingface.co/privacy)
and the gate's disclosures to Meta before submitting information.

The worker disables Hub telemetry and implicit token use via environment
settings. Explicit account operations still send credentials to the Hub.
No guarantee is made about logging, telemetry or connections by the host,
browser, OS, package managers, drivers or dependencies. Cached weights only
prevents weight downloads. Install dependencies and verify files first.
Offline work cannot check changes to external terms.

## Credentials and local state

For gated models Setup can discover the existing Hub login (including
environment credentials) or use a browser device grant or personal read
token. Authentication uses the official Hub client. Tokens go to the setup
worker via stdin, outside job settings and command arguments. Device codes
are displayed separately and can be copied. Protect the clipboard and its
history. The worker suppresses raw stderr and filters diagnostics. Do not
share unreviewed logs. Worker isolation is not a security sandbox.

New plugin logins use the Hub credential files token and stored_tokens under
HF_HOME/feedforward-auth (normally ~/.cache/huggingface/feedforward-auth).
The official client may also store OAuth refresh information and expiry.
Treat these as secrets readable by processes with your account privileges.
Do not assume encryption. Both gated models share the store. Use **Sign Out
of FeedForward** in Setup to remove managed logins and disconnect automatic
external login locally. This leaves browser, Git, environment and independent
Hub credentials intact. Remove those separately at their source. Revoke
tokens and application authorizations on Hugging Face if compromised.
Signing out does not erase models or projects.

Preferences, revision-specific acknowledgement markers and environments
live under ~/.lichtfeld/feedforward. Legacy installations can reuse the
lingbot_map2_sfm plugin environment. Hub caches (HF_HOME or HF_HUB_CACHE),
uv caches and compiler caches can outlive the plugin. Setup uses system
temporary storage. Reconstruction stages files under the output parent
(.feedforward-control- and .feedforward- folders). Cleanup normally runs
on exit, but crashes can leave files. After jobs stop, back up important
data and inspect residual folders. Use each cache manager with care because
other applications may share these files. Removing acknowledgement files
requires review again. No automatic expiry is promised.
