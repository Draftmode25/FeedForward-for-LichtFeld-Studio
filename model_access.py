# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Hub account and pinned-file operations. Imported only by an isolated worker.

Only allowlisted status information crosses the worker boundary. In particular,
Hub exceptions can contain signed URLs, response bodies and request headers.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import re
import shutil

from huggingface_hub import (
    constants,
    get_token,
    get_hf_file_metadata,
    hf_hub_url,
    hf_hub_download,
    try_to_load_from_cache,
    whoami,
)
from huggingface_hub.errors import DeviceCodeError, GatedRepoError
from huggingface_hub.utils import get_session
from huggingface_hub.utils._oauth_device import poll_device_token
from huggingface_hub._login import _save_oauth_token, login, _logout_from_token, get_stored_tokens

from .backends import MODELS
from .licensing import acknowledged

HUB = "https://huggingface.co"
SCOPES = "openid profile gated-repos"
STORE = Path(constants.HF_HOME) / "feedforward-auth"
MIB = 1024**2


class Issue(Exception):
    """Safe to display. Never construct these messages from raw upstream errors."""

    def __init__(self, state, message):
        super().__init__(message)
        self.state = state


def classify(exc, *, identifying=False):
    if isinstance(exc, Issue):
        return exc
    if isinstance(exc, DeviceCodeError):
        return Issue(
            "login_failed",
            "Browser sign-in expired, was declined or could not finish. Try again or use a read token.",
        )
    status = getattr(getattr(exc, "response", None), "status_code", None)
    reason = str(getattr(exc, "server_message", "") or "").lower()
    if status in (401, 403) and identifying:
        return Issue(
            "invalid", "Hugging Face rejected this credential. Sign in again or use a valid read token."
        )
    if status in (401, 403) or isinstance(exc, GatedRepoError):
        if (
            "fine-grained" in reason
            or "token permissions" in reason
            or "enable access to public gated" in reason
        ):
            return Issue(
                "permissions",
                "Check token permissions. Allow read access to public gated models you can access.",
            )
        if any(
            term in reason
            for term in ("awaiting a review", "pending approval", "awaiting review", "pending a review")
        ):
            return Issue(
                "pending", "Hugging Face reports that approval is pending. Check access again later."
            )
        if any(term in reason for term in ("has been rejected", "has been denied", "request was rejected")):
            return Issue("denied", "Hugging Face declined this account's request. Review the model page.")
        return Issue(
            "restricted",
            "File access was refused. Review the terms, request access and check account and token permissions.",
        )
    if status == 404:
        return Issue("unavailable", "The pinned file was not accessible. Check the model page and revision.")
    if status == 429:
        return Issue("rate_limit", "Hugging Face rate limit reached. Try again later.")
    if status or any(
        s in type(exc).__name__
        for s in ("Timeout", "Connect", "Offline", "Network", "Protocol", "LocalEntryNotFound")
    ):
        return Issue(
            "network", "Could not reach the Hub or finish the transfer. Check connectivity and retry."
        )
    if isinstance(exc, OSError) and "consistency check failed" in str(exc).lower():
        return Issue("corrupt", "File transfer was incomplete. Retry the download.")
    if isinstance(exc, OSError):
        return Issue("storage", "Could not read or write the file. Check disk space and folder permissions.")
    return Issue("failed", "Setup could not finish. Retry or repair the backend dependencies.")


def check_cancel(cancel):
    if cancel.is_set():
        raise InterruptedError()


def private_credentials():
    # Scope the official Hub credential manager to one per-user store shared
    # by all backends. This process handles exactly one setup action.
    for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        os.environ.pop(name, None)
    constants.HF_TOKEN_PATH = str(STORE / "token")
    constants.HF_STORED_TOKENS_PATH = str(STORE / "stored_tokens")


def session(action, secret, cancel, on_device):
    """Use an existing Hub session until the user explicitly switches or disconnects."""
    disconnected = STORE / "signed-out"
    if action in ("logout", "existing"):
        # Switching back to an external session releases plugin credentials.
        external = get_token() if action == "existing" else None
        if action == "existing":
            if not external:
                raise Issue(
                    "no_session", "No external Hub session found. Sign in with the browser or a read token."
                )
            identify(external)
        private_credentials()
        STORE.mkdir(parents=True, exist_ok=True)
        disconnected.touch()
        for name in list(get_stored_tokens()):
            _logout_from_token(name)  # Hub logout() would also clear Git credentials.
        # Clean up orphaned plugin credentials after interrupted Hub writes.
        for name in ("token", "stored_tokens"):
            (STORE / name).unlink(missing_ok=True)
        if action == "existing":
            disconnected.unlink(missing_ok=True)
        return external
    if action in ("browser", "token"):
        private_credentials()
        if action == "browser":
            # The pinned client's no-arg helper requests the default scopes.
            # Explicitly limit its device grant to identity and approved gated reads.
            response = get_session().post(
                HUB + "/oauth/device",
                data={"client_id": constants.DEVICE_CODE_OAUTH_CLIENT_ID, "scope": SCOPES},
                timeout=12,
                follow_redirects=False,
            )
            response.raise_for_status()
            info = response.json()
            url, code = info["verification_uri"], info["user_code"]
            if url not in ("https://hf.co/oauth/device", HUB + "/oauth/device") or not re.fullmatch(
                r"[A-Za-z0-9-]{4,24}", code
            ):
                raise Issue("login_failed", "Unexpected sign-in response. Use a read token or retry.")
            info.setdefault("interval", 5)
            info.setdefault("expires_in", 900)
            check_cancel(cancel)
            if on_device is None:
                raise Issue("login_failed", "Start browser sign-in from the Setup panel.")
            # Keep the short user code out of generic progress, diagnostics and
            # the browser URL. The private OAuth device_code stays in this process.
            on_device(code, url)
            try:
                grant = poll_device_token(info, on_pending=lambda: check_cancel(cancel))
            finally:
                on_device("", "")
            check_cancel(cancel)
            if "scope" in grant and not set(grant["scope"].split()) <= set(SCOPES.split()):
                raise Issue("login_failed", "Unexpected browser permissions. Use a fine-grained read token.")
            try:
                _save_oauth_token(grant)
            except Exception as exc:
                raise classify(exc, identifying=True) from None
        else:
            if not secret or not re.fullmatch(r"hf_[A-Za-z0-9]{10,256}", secret):
                raise Issue("invalid", "Enter a personal Hugging Face read token, not a password.")
            try:
                check_cancel(cancel)
                login(token=secret, add_to_git_credential=False, skip_if_logged_in=False)
            except InterruptedError:
                raise
            except Exception as exc:
                raise classify(exc, identifying=True) from None
        disconnected.unlink(missing_ok=True)
    elif disconnected.exists():
        return None
    elif (STORE / "token").exists():
        private_credentials()
    return get_token()


def identify(token):
    try:
        name = whoami(token=token)["name"]
    except Exception as exc:
        raise classify(exc, identifying=True) from None
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_-]{0,95}", name) or name.startswith("hf_"):
        raise Issue("invalid", "Could not verify the account name.")
    return name


def verify(spec, token, cancel):
    # whoami or a public model card alone does not prove file access.
    for item in spec.files:
        check_cancel(cancel)
        url = hf_hub_url(spec.hub, item.filename, revision=spec.weights_revision, endpoint=HUB)
        meta = get_hf_file_metadata(url, token=token, timeout=12, endpoint=HUB)
        if meta.commit_hash != spec.weights_revision or meta.size != item.size:
            raise Issue(
                "incompatible", "Hub metadata differs from the pinned revision. Check for a plugin update."
            )


def cached(spec, item):
    path = try_to_load_from_cache(spec.hub, item.filename, revision=spec.weights_revision)
    return Path(path) if isinstance(path, str) else None


def matches(path, item, cancel):
    if not path or not path.is_file() or path.stat().st_size != item.size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(4 * MIB):
            check_cancel(cancel)
            digest.update(block)
    return digest.hexdigest() == item.sha256


def validate_local(spec, settings, cancel):
    path = Path(settings["checkpoint"]).expanduser()
    if spec.key == "lingbot2":
        config = Path(settings.get("config", "")).expanduser()
        if not config.is_file() or not path.is_file():
            raise Issue("local", "Choose the official weights and matching config JSON.")
        if path.suffix != ".safetensors":
            # Retain support for the original official PyTorch export.
            if not matches(config, spec.files[1], cancel):
                raise Issue("local", "Choose the published causal config for this checkpoint.")
            from lingbot_map2.utils.checkpoint import resolve_checkpoint

            try:
                resolve_checkpoint(path, config)
            except Exception:
                raise Issue(
                    "local", "LingBot rejected the checkpoint or config. Check the published pair."
                ) from None
            return path
        paths = [path, config, path.parent / "SHA256SUMS"]
    else:
        paths = [path, *(path.parent / item.filename for item in spec.files[1:])]
    for file, item in zip(paths, spec.files, strict=True):
        if not matches(file, item, cancel):
            raise Issue(
                "local",
                f"Missing file or incorrect checksum for {item.filename}. Choose the pinned official files.",
            )
    return path


def byte_progress(item, start, total, cancel, progress):
    from tqdm import tqdm

    class Meter(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.update(disable=True)
            super().__init__(*args, **kwargs)
            self.n = kwargs.get("initial", 0)
            self.update(0)

        def update(self, n=1):
            check_cancel(cancel)
            self.n += n
            done = start + min(self.n, item.size)
            size = f"{done / MIB:.1f} / {total / MIB:.1f} MiB" if total >= MIB else f"{done} / {total} bytes"
            progress(0.1 + 0.85 * done / total, f"Downloading {item.filename}   {size}")

    return Meter


def transfer(spec, missing, token, cancel, progress):
    cache = Path(constants.HF_HUB_CACHE)
    cache.mkdir(parents=True, exist_ok=True)
    total = sum(item.size for item, _ in missing)
    if shutil.disk_usage(cache).free < total + 64 * MIB:
        raise Issue(
            "disk", f"Free at least {total / MIB + 64:.0f} MiB on the Hugging Face cache drive and retry."
        )
    done = 0
    for item, repair in missing:
        check_cancel(cancel)
        path = hf_hub_download(
            spec.hub,
            item.filename,
            revision=spec.weights_revision,
            token=token,
            endpoint=HUB,
            force_download=repair,
            tqdm_class=byte_progress(item, done, total, cancel, progress),
        )
        check_cancel(cancel)
        progress(0.1 + 0.85 * (done + item.size) / total, f"Validating {item.filename} checksum...")
        if not matches(Path(path), item, cancel):
            raise Issue("corrupt", f"Invalid or incomplete {item.filename}. Retry the download.")
        done += item.size


def execute(settings, secret, cancel, progress, *, on_device=None):
    """Return structured UI state. No raw responses, credentials or exception text."""
    # Signed transfer URLs can appear in library retry warnings. Only emit
    # the structured messages below, including during public first-run setup.
    from huggingface_hub.utils import logging as hub_logging

    hub_logging.set_verbosity_error()
    spec = MODELS[settings["backend"]]
    action = settings["setup_action"]
    result = {"user": "", "access": False, "ready": False}
    try:
        check_cancel(cancel)
        if action != "logout" and not acknowledged(spec):
            raise Issue("acknowledgement", f"Review {spec.name} restrictions in Setup first.")
        if constants.ENDPOINT != HUB:
            raise Issue("failed", "Setup requires the official Hugging Face endpoint.")
        if action == "logout":
            session(action, None, cancel, on_device)
            return dict(
                result,
                state="signed_out",
                message="Signed out of FeedForward. External Hub sessions are unchanged.",
            )
        if action in ("inspect", "download", "prepare"):
            progress(0.02, "Checking local model files and SHA-256 hashes...")
            if settings.get("checkpoint"):
                validate_local(spec, settings, cancel)
                return dict(
                    result,
                    state="ready",
                    ready=True,
                    message="Local checkpoint verified. Ready to reconstruct.",
                )
            missing = []
            for item in spec.files:
                path = cached(spec, item)
                if not matches(path, item, cancel):
                    missing.append((item, bool(path)))
            if not missing:
                return dict(
                    result,
                    state="ready",
                    ready=True,
                    message="Checkpoint verified. Ready to reconstruct offline.",
                )
            result["repair"] = any(repair for _, repair in missing)
            if settings.get("offline"):
                raise Issue(
                    "offline",
                    "Cache missing or incomplete. Disable Cached weights only to download, or choose a local checkpoint.",
                )
            if action == "prepare" and spec.gated:
                raise Issue(
                    "restricted",
                    f"Open Setup for {spec.name} to verify access and download the checkpoint first.",
                )
            if action == "inspect" and not spec.gated:
                return dict(
                    result, state="missing", message="Download the model here or on first reconstruction."
                )
        token = False
        if spec.gated:
            token = session(action, secret, cancel, on_device)
            if not token:
                return dict(
                    result,
                    state="signed_out",
                    message="Sign in with the Hugging Face account that will request access.",
                )
            result["user"] = identify(token)
            if action == "account" or settings.get("account_only"):
                return dict(result, state="account", message="Signed in to Hugging Face.")
        progress(0.09, "Verifying access to the pinned checkpoint files...")
        verify(spec, token, cancel)
        result["access"] = True
        if action in ("download", "prepare"):
            transfer(spec, missing, token, cancel, progress)
            return dict(
                result,
                state="ready",
                ready=True,
                message="Checkpoint verified. Ready to reconstruct offline.",
            )
        return dict(result, state="granted", message="File access verified. Download the checkpoint.")
    except InterruptedError:
        raise
    except Exception as exc:
        issue = classify(exc)
        if issue.state in ("denied", "permissions", "restricted", "pending", "invalid"):
            result["access"] = False
        return dict(result, state=issue.state, message=str(issue))
