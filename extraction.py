# SPDX-FileCopyrightText: 2026 Joshua Trapani (Draftmode25)
# SPDX-License-Identifier: GPL-3.0-or-later

"""Video and image-folder normalization into ordered RGB JPEG frames."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
import tempfile
import threading
import time
from fractions import Fraction
from math import ceil, isfinite
from pathlib import Path
from statistics import median
from typing import Callable


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi"}
AUTO_FRAME_LIMIT = 1200
Progress = Callable[[float, str], None]


def _natural_key(path: Path) -> list[object]:
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def _cancelled(cancel: threading.Event) -> None:
    if cancel.is_set():
        raise InterruptedError("Cancelled by user")


def _cv2():
    try:
        import cv2

        return cv2
    except ImportError:
        return None


def _pil_image(path: Path):
    try:
        from PIL import Image

        return Image.open(path).convert("RGB")
    except ImportError as exc:
        raise RuntimeError("Install Pillow or OpenCV to read image files.") from exc


def _gray_frame(path: Path):
    import cv2
    import numpy as np

    # imread can silently fail on Windows paths outside the active code page.
    data = np.fromfile(path, dtype=np.uint8)
    image = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE) if data.size else None
    if image is None:
        raise ValueError(f"Unreadable frame {path.name}")
    return image


def _sharpness(path: Path) -> float:
    cv2 = _cv2()
    if cv2 is not None:
        image = _gray_frame(path)
        return float(cv2.Laplacian(image, cv2.CV_64F).var())
    try:
        import numpy as np
    except ImportError as exc:
        raise RuntimeError("Blur filtering requires OpenCV or NumPy plus Pillow.") from exc
    with _pil_image(path) as rgb:
        image = rgb.convert("L")
        pixels = np.asarray(image, dtype=np.float32)
    # The finite-difference Laplacian matches the OpenCV variance score closely.
    laplacian = (
        -4.0 * pixels[1:-1, 1:-1]
        + pixels[:-2, 1:-1]
        + pixels[2:, 1:-1]
        + pixels[1:-1, :-2]
        + pixels[1:-1, 2:]
    )
    return float(laplacian.var())


def _filter_scores(scores, threshold):
    if threshold > 0:
        return [p for p, score in scores.items() if score >= threshold]
    # Each clip has its own resolution, texture and compression. Ignore
    # featureless frames when estimating typical detail for that clip.
    groups = {}
    for p, score in scores.items():
        if score > 0:
            groups.setdefault(p.parent, []).append(score)
    cutoffs = {folder: 0.6 * median(values) for folder, values in groups.items()}
    return [p for p, score in scores.items() if score > 0 and score >= cutoffs[p.parent]]


def _write_jpeg(source: Path, destination: Path) -> None:
    from PIL import Image, ImageOps

    with Image.open(source) as image:
        if image.format == "JPEG" and image.mode == "RGB" and image.getexif().get(274, 1) == 1:
            image.verify()
            shutil.copyfile(source, destination)
        else:
            ImageOps.exif_transpose(image).convert("RGB").save(destination, quality=97)


def _positive(raw) -> float | None:
    try:
        value = float(Fraction(str(raw)))
        return value if isfinite(value) and value > 0 else None
    except (TypeError, ValueError, ZeroDivisionError, OverflowError):
        return None


def probe_video(video: Path, *, allow_opencv=True, dimensions=None) -> tuple[float | None, float | None]:
    """Read duration and native average FPS. The host never imports OpenCV."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe:
        try:
            result = subprocess.run(
                [
                    ffprobe,
                    "-v",
                    "error",
                    "-select_streams",
                    "v:0",
                    "-show_entries",
                    "stream=duration,avg_frame_rate,width,height:format=duration",
                    "-of",
                    "json",
                    str(video),
                ],
                capture_output=True,
                text=True,
                timeout=10,
                check=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            info = json.loads(result.stdout)
            stream = (info.get("streams") or [{}])[0]
            if dimensions is not None and stream.get("width") and stream.get("height"):
                dimensions[:] = [stream["width"], stream["height"]]
            duration = _positive(stream.get("duration")) or _positive(info.get("format", {}).get("duration"))
            if duration:
                return duration, _positive(stream.get("avg_frame_rate"))
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    if not allow_opencv:
        return None, None
    cv2 = _cv2()
    if cv2 is None:
        return None, None
    capture = cv2.VideoCapture(str(video))
    try:
        if dimensions is not None:
            dimensions[:] = [int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)), int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))]
        fps = _positive(capture.get(cv2.CAP_PROP_FPS))
        count = _positive(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        return (count / fps if count and fps else None), fps
    finally:
        capture.release()


def sample_rate(fps: float, duration: float | None, limit: int, source_fps=None) -> float:
    """Cover the entire clip without asking a decoder to invent extra views."""
    requested = min(fps, source_fps) if source_fps else fps
    return min(requested, limit / duration) if duration else requested


def _evenly_spaced(paths: list[Path], limit: int) -> list[Path]:
    if len(paths) <= limit:
        return paths
    if limit == 1:
        return paths[:1]
    last = len(paths) - 1
    return [paths[round(index * last / (limit - 1))] for index in range(limit)]


def _extract_ffmpeg(
    video: Path,
    temporary: Path,
    fps: float,
    max_frames: int,
    identifiers: list,
    cancel: threading.Event,
    progress: Progress,
) -> list[Path]:
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise FileNotFoundError("ffmpeg was not found on PATH")
    pattern = temporary / "candidate_%08d.jpg"
    duration, source_fps = probe_video(video)
    sample_fps = sample_rate(fps, duration, max_frames, source_fps)
    started = time.monotonic()
    progress(0.02, f"Sampling the full video at {sample_fps:.3g} FPS (frame limit {max_frames}).")
    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-stats_period",
        "0.5",
        "-progress",
        "pipe:1",
        "-i",
        str(video),
        "-map",
        "0:v:0",
        "-vf",
        f"fps={sample_fps:.9g}",
        "-q:v",
        "2",
        str(pattern),
    ]
    # Recent FFmpeg builds can report the original input frame index and PTS
    # for each output, including VFR sources and duplicate FPS samples.
    mapping = temporary / "source-frames.txt"
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    help_text = subprocess.run(
        [ffmpeg, "-hide_banner", "-h", "full"],
        capture_output=True,
        text=True,
        errors="replace",
        creationflags=flags,
    ).stdout
    if "-stats_enc_pre_fmt" in help_text:
        command[-1:-1] = ["-stats_enc_pre", str(mapping), "-stats_enc_pre_fmt", "{ni} {ptsi} {tbi}"]
    process = subprocess.Popen(
        command,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        errors="replace",
        bufsize=1,
        creationflags=flags,
    )
    errors = []
    elapsed_output = 0.0
    while True:
        if cancel.is_set():
            process.terminate()
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                process.kill()
            raise InterruptedError("Cancelled during FFmpeg extraction")
        if process.stdout is None:
            break
        line = process.stdout.readline()
        if not line:
            if process.poll() is not None:
                break
            continue
        key, separator, value = line.strip().partition("=")
        if not separator:
            errors = [*errors[-4:], line.strip()]
        if separator and key in {"out_time_us", "out_time_ms"}:
            try:
                elapsed_output = max(0.0, float(value) / 1_000_000.0)
            except ValueError:
                pass
            if duration:
                fraction = min(0.99, elapsed_output / duration)
                progress(
                    0.02 + 0.13 * fraction,
                    f"Extracting video frames: {min(elapsed_output, duration):.0f}/{duration:.0f} seconds",
                )
            else:
                progress(0.02, f"Extracting video frames: {time.monotonic() - started:.0f} seconds elapsed")
    stderr = " ".join(errors)
    process.stdout.close()
    if process.returncode:
        raise RuntimeError(f"FFmpeg extraction failed: {stderr.strip() or process.returncode}")
    paths = sorted(temporary.glob("candidate_*.jpg"), key=_natural_key)
    mapped = mapping.read_text().splitlines() if mapping.exists() else []
    if mapped and len(mapped) == len(paths) and all(len(row.split()) == 3 for row in mapped):
        for row in mapped:
            index, pts, base = row.split()
            identifiers.append(f"{video.name}#frame={index},pts={pts},timebase={base}")
    else:
        identifiers.extend(f"{video.name}#sample={i}@{sample_fps:.12g}fps" for i in range(len(paths)))
    return paths


def _extract_opencv(
    video: Path,
    temporary: Path,
    fps: float,
    max_frames: int,
    identifiers: list,
    cancel: threading.Event,
    progress: Progress,
) -> list[Path]:
    cv2 = _cv2()
    if cv2 is None:
        raise RuntimeError("Video extraction needs ffmpeg on PATH or the opencv-python package.")
    capture = cv2.VideoCapture(str(video))
    if not capture.isOpened():
        raise RuntimeError(f"OpenCV could not open video: {video}")
    source_fps = capture.get(cv2.CAP_PROP_FPS)
    source_fps = source_fps if isfinite(source_fps) and source_fps > 0 else fps
    total_frames = capture.get(cv2.CAP_PROP_FRAME_COUNT)
    duration = total_frames / source_fps if isfinite(total_frames) and total_frames > 0 else None
    sample_fps = sample_rate(fps, duration, max_frames, source_fps)
    step = source_fps / sample_fps
    progress(0.02, f"Sampling the full video at {sample_fps:.3g} FPS (frame limit {max_frames}).")
    candidates: list[Path] = []
    frame_index = 0
    try:
        while True:
            _cancelled(cancel)
            if not capture.grab():
                break
            if frame_index >= round(len(candidates) * step):
                ok, frame = capture.retrieve()
                path = temporary / f"candidate_{len(candidates) + 1:08d}.jpg"
                if not ok or not cv2.imwrite(str(path), frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95]):
                    raise RuntimeError(f"OpenCV could not decode or write frame {frame_index}")
                identifiers.append(f"{video.name}#frame={frame_index}")
                candidates.append(path)
            frame_index += 1
            if frame_index % 120 == 0:
                fraction = min(1.0, frame_index / total_frames) if duration else 0.0
                progress(
                    0.02 + 0.13 * fraction,
                    f"Decoding video frame {frame_index}" + (f"/{total_frames:.0f}" if duration else ""),
                )
    finally:
        capture.release()
    return candidates


def extract_frames(
    input_path: str | Path | list[str],
    output_images: str | Path,
    *,
    is_image_dir: bool,
    fps: float,
    blur_filter: bool,
    blur_threshold: float,
    max_frames: int,
    cancel: threading.Event,
    progress: Progress,
    minimum=8,
    adaptive=False,
    source_ids=None,
    clip_indices=None,
    keep_each_clip=False,
) -> list[Path]:
    """Write sorted frame_000001.jpg files and return their paths."""
    if not 0.1 <= fps <= 60.0:
        raise ValueError("Target FPS must be between 0.1 and 60.")
    if max_frames != 0 and max_frames < minimum:
        raise ValueError(f"Choose at least {minimum} frames.")
    limit = max_frames or AUTO_FRAME_LIMIT
    identifiers = []
    pool = limit * 3 if adaptive else limit
    if blur_threshold < 0:
        raise ValueError("Blur threshold cannot be negative.")
    multiple = isinstance(input_path, list)
    sources = [Path(p).expanduser().resolve() for p in (input_path if multiple else [input_path])]
    if not sources or (multiple and is_image_dir):
        raise ValueError("Choose at least one video for the combined sequence.")
    if multiple and (len(set(sources)) != len(sources) or limit < len(sources)):
        raise ValueError("Choose distinct videos and allow at least one frame per clip.")
    source = sources[0]
    output = Path(output_images).expanduser().resolve()
    if not source.exists():
        raise FileNotFoundError(f"Input path does not exist: {source}")
    if is_image_dir and not source.is_dir():
        raise NotADirectoryError(f"Image input is not a directory: {source}")
    if not is_image_dir and source.suffix.lower() not in VIDEO_EXTENSIONS:
        raise ValueError(f"Unsupported video extension: {source.suffix or '(none)'}")
    if is_image_dir and source == output:
        raise ValueError("Use an output folder separate from the source image folder.")
    output.mkdir(parents=True, exist_ok=True)
    existing = list(output.iterdir())
    if existing:
        raise FileExistsError(f"Output images folder is not empty: {output}")

    with tempfile.TemporaryDirectory(prefix=".feedforward_extract_", dir=output.parent) as temp_dir:
        temporary = Path(temp_dir)
        if is_image_dir:
            sources = sorted(
                (p for p in source.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS),
                key=_natural_key,
            )
            if not sources:
                raise ValueError(f"No supported images found in {source}")
            sources = _evenly_spaced(sources, pool)
            identifiers.extend(p.name for p in sources)
            candidates: list[Path] = []
            for i, image in enumerate(sources, 1):
                _cancelled(cancel)
                temp_path = temporary / f"candidate_{i:08d}.jpg"
                _write_jpeg(image, temp_path)
                candidates.append(temp_path)
                if i % 20 == 0:
                    progress(0.1 * i / len(sources), f"Normalizing images {i}/{len(sources)}")
        else:
            if multiple:
                candidates = _extract_video_sequence(sources, temporary, fps, pool, identifiers, cancel, progress)
            else:
                try:
                    candidates = _extract_ffmpeg(source, temporary, fps, pool, identifiers, cancel, progress)
                except FileNotFoundError:
                    candidates = _extract_opencv(source, temporary, fps, pool, identifiers, cancel, progress)

        if blur_filter and _cv2() is None:
            raise RuntimeError(
                "Blur filtering requires opencv-python. Install it, or turn off the blur filter."
            )
        kept = candidates
        scores = {}
        if blur_filter:
            for i, candidate in enumerate(candidates, 1):
                _cancelled(cancel)
                scores[candidate] = _sharpness(candidate)
                if i % 20 == 0:
                    progress(0.15 + 0.03 * i / len(candidates), f"Filtering frames {i}/{len(candidates)}")
            kept = _filter_scores(scores, blur_threshold)
            progress(0.18, f"Blur filter kept {len(kept)} of {len(candidates)} frames")
        if len(kept) < minimum:
            hint = ""
            if scores and len(kept) < len(scores):
                hint = f" Best sharpness among {len(scores)} frames was {max(scores.values()):.2f}."
                hint += (" Switch Blur threshold to Auto or lower the minimum sharpness score."
                         if blur_threshold else " Try more samples or turn off Skip blurry frames.")
            raise ValueError(f"This backend needs at least {minimum} usable frames; found {len(kept)}.{hint}")
        if keep_each_clip:
            by_clip = {}
            for path in kept:
                by_clip.setdefault(path.parent.name, []).append(path)
            if len(by_clip) != len(sources):
                missing = next(i for i in range(1, len(sources) + 1) if str(i) not in by_clip)
                raise ValueError(f"No usable frames from clip {missing}. Try turning off blur filtering.")
            eligible = kept
        if adaptive:
            kept = adaptive_selection(kept, limit, minimum, cancel, progress)
        else:
            kept = _evenly_spaced(kept, limit)
        if keep_each_clip:
            mandatory = {}
            for path in kept:
                mandatory.setdefault(path.parent.name, path)
            for clip, frames in by_clip.items():
                mandatory.setdefault(clip, frames[len(frames) // 2])
            selected = set(mandatory.values())
            remaining = len(kept) - len(selected)
            if remaining > 0:
                selected.update(_evenly_spaced([p for p in kept if p not in selected], remaining))
            kept = [p for p in eligible if p in selected]
        if source_ids is not None:
            lookup = dict(zip(candidates, identifiers, strict=True))
            source_ids.extend(lookup[path] for path in kept)
        frame_paths: list[Path] = []
        for i, candidate in enumerate(kept, 1):
            _cancelled(cancel)
            if clip_indices is not None:
                clip_indices.append(int(candidate.parent.name) if multiple else 1)
            destination = output / f"frame_{i:06d}.jpg"
            shutil.move(str(candidate), str(destination))
            frame_paths.append(destination)
        progress(0.2, f"Prepared {len(frame_paths)} RGB frames")
        return frame_paths


def _extract_video_sequence(sources, temporary, fps, pool, identifiers, cancel, progress):
    weights = []
    for source in sources:
        _cancelled(cancel)
        if not source.is_file() or source.suffix.lower() not in VIDEO_EXTENSIONS:
            raise ValueError(f"Missing or unsupported video: {source.name}")
        duration, native = probe_video(source)
        weights.append(max(1, ceil(duration * min(fps, native or fps) - 1e-8)) if duration else None)
    if any(weight is None for weight in weights):
        # Use equal shares when the relative lengths cannot be measured.
        weights = [1] * len(sources)
        budget = pool
    else:
        budget = min(pool, sum(weights))
    extra = budget - len(sources)
    total = sum(weights) - len(sources)
    candidates = []
    assigned = cumulative = 0
    for index, (source, weight) in enumerate(zip(sources, weights, strict=True), 1):
        _cancelled(cancel)
        cumulative += weight - 1
        share = extra * cumulative // total if total else extra * index // len(sources)
        limit = 1 + share - assigned
        assigned = share
        folder = temporary / str(index)
        folder.mkdir()
        ids = []

        def report(fraction, message):
            progress((0.15 * (index - 1) + fraction) / len(sources), f"Clip {index}/{len(sources)}. {message}")

        try:
            paths = _extract_ffmpeg(source, folder, fps, limit, ids, cancel, report)
        except FileNotFoundError:
            paths = _extract_opencv(source, folder, fps, limit, ids, cancel, report)
        if not paths:
            raise ValueError(f"No frames decoded from clip {index}: {source.name}")
        # Some decoders return an extra frame at a rounding boundary.
        selected = _evenly_spaced(list(range(len(paths))), limit)
        candidates.extend(paths[i] for i in selected)
        identifiers.extend(f"clip{index}:{ids[i]}" for i in selected)
    return candidates


def adaptive_selection(paths, limit, minimum, cancel, progress):
    """Select sharp views across accumulated visual motion, retaining endpoints.

    Residual flow after a homography is a parallax cue, not metric translation.
    Split coverage by path length with a small time floor for stationary views.
    """
    import numpy as np
    import cv2

    if len(paths) <= minimum:
        return paths
    scores, distances = [], []
    prev = None
    for i, path in enumerate(paths):
        _cancelled(cancel)
        gray = _gray_frame(path)
        gray = cv2.resize(gray, (384, 240), interpolation=cv2.INTER_AREA)
        scores.append(np.log1p(cv2.Laplacian(gray, cv2.CV_32F).var()))
        gap = 0.0
        if prev is not None:
            gap = min(2.0, cv2.absdiff(gray, prev).mean() / 18)
            pts = cv2.goodFeaturesToTrack(prev, 256, 0.01, 8)
            if pts is not None and len(pts) >= 12:
                nxt, ok, err = cv2.calcOpticalFlowPyrLK(prev, gray, pts, None)
                good = (ok.ravel() == 1) & (err.ravel() < 25)
                if good.sum() >= 12:
                    a, b = pts[good], nxt[good]
                    H, _ = cv2.findHomography(a, b, cv2.RANSAC, 2.0)
                    motion = np.median(np.linalg.norm(a - b, axis=2))
                    residual = (
                        0
                        if H is None
                        else np.median(np.linalg.norm(cv2.perspectiveTransform(a, H) - b, axis=2))
                    )
                    gap = min(3.0, motion / 14 + residual / 3 + 0.5 * (1 - good.mean()))
        distances.append(float(gap))
        prev = gray
        if i % 20 == 0:
            progress(0.18 + 0.02 * i / len(paths), f"Scoring motion and sharpness {i + 1}/{len(paths)}")
    count = min(limit, len(paths), max(minimum, 1 + int(np.ceil(sum(distances)))))
    if count == 1:
        return paths[:1]
    cumulative = np.cumsum(np.asarray(distances) + 0.08)
    selected = [0]
    for i in range(1, count - 1):
        target = cumulative[-1] * i / (count - 1)
        candidates = np.arange(selected[-1] + 1, len(paths) - (count - i) + 1)
        score = np.abs(cumulative[candidates] - target) * (count - 1) / cumulative[-1]
        score -= 0.10 * np.asarray(scores)[candidates]
        selected.append(int(candidates[np.argmin(score)]))
    return [paths[i] for i in [*selected, len(paths) - 1]]
