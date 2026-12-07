"""Video validation, audio extraction, and YouTube URL deduplication helpers."""

import json
import os
import re
import subprocess
import time
from urllib.parse import parse_qs, urlparse

ALLOWED_EXTENSIONS = {
    "mp4", "mov", "mkv", "avi", "webm"
}
MAX_VIDEO_SIZE_BYTES = 2048 * 1024 * 1024  # 2 GB


def allowed_file(filename):
    return (
        "." in str(filename or "")
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def extract_youtube_video_id(url):
    """Return the 11-char YouTube video ID if url is a YouTube link, else None."""
    try:
        parsed = urlparse(str(url or "").strip())
    except ValueError:
        return None

    host = (parsed.hostname or "").lower()
    video_id = ""
    if host == "youtu.be":
        video_id = parsed.path.strip("/").split("/")[0]
    elif host in (
        "youtube.com", "www.youtube.com", "m.youtube.com",
        "music.youtube.com", "youtube-nocookie.com", "www.youtube-nocookie.com",
    ):
        if parsed.path == "/watch":
            video_id = (parse_qs(parsed.query).get("v") or [""])[0]
        else:
            match = re.match(r"^/(?:embed|shorts|live)/([^/?#]+)", parsed.path)
            if match:
                video_id = match.group(1)

    if video_id and re.fullmatch(r"[A-Za-z0-9_-]{11}", video_id):
        return video_id
    return None


def find_cached_video_for_url(video_url, download_dir="uploads"):
    """Reuse an already-downloaded valid video for the same YouTube ID or cached URL."""
    if not os.path.isdir(download_dir):
        return None

    yt_id = extract_youtube_video_id(video_url)
    if yt_id:
        suffix = f"-{yt_id}.mp4"
        for name in os.listdir(download_dir):
            if name.endswith(suffix):
                candidate = os.path.join(download_dir, name)
                try:
                    validate_video_file(candidate)
                    return candidate
                except Exception:
                    continue

    cache_path = os.path.join(download_dir, "url_cache.json")
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                cache = json.load(f)
            candidate = cache.get(str(video_url).strip())
            if candidate and os.path.isfile(candidate):
                validate_video_file(candidate)
                return candidate
        except Exception:
            pass
    return None


def record_cached_url(video_url, filepath, download_dir="uploads"):
    """Record URL -> local filepath mapping so repeated submissions avoid re-downloading."""
    cache_path = os.path.join(download_dir, "url_cache.json")
    cache = {}
    if os.path.isfile(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                cache = loaded
        except (OSError, json.JSONDecodeError):
            cache = {}

    cache[str(video_url).strip()] = filepath
    tmp = cache_path + ".tmp"
    try:
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(cache, f, ensure_ascii=False, indent=2)
        os.replace(tmp, cache_path)
    except OSError:
        if os.path.exists(tmp):
            os.remove(tmp)


def validate_video_file(video_path):
    """Validate that the video file is readable, non-corrupt, within size bounds, and has audio."""
    if not os.path.isfile(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    size_bytes = os.path.getsize(video_path)
    if size_bytes < 1024:
        raise ValueError("The video file is empty or corrupted.")
    if size_bytes > MAX_VIDEO_SIZE_BYTES:
        raise ValueError("The video file exceeds the 2 GB size limit.")

    try:
        result = subprocess.run(
            [
                "ffprobe",
                "-v", "error",
                "-show_entries", "format=duration:stream=codec_type,width,height",
                "-of", "json",
                video_path,
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            check=True,
        )
        info = json.loads(result.stdout or "{}")
    except (subprocess.CalledProcessError, json.JSONDecodeError) as error:
        raise ValueError(
            "The uploaded or downloaded video file appears corrupted or unreadable."
        ) from error

    streams = info.get("streams") or []
    has_video = any(s.get("codec_type") == "video" for s in streams)
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if not has_video:
        raise ValueError("The selected file does not contain a valid video stream.")
    if not has_audio:
        raise ValueError("The selected video does not contain an audio track.")

    duration = float((info.get("format") or {}).get("duration") or 0.0)
    if duration <= 0.1:
        raise ValueError("The video duration is too short or unreadable.")
    return duration


def has_audio_stream(video_path):
    """Return True if the video file contains at least one audio stream."""
    result = subprocess.run(
        [
            "ffprobe",
            "-v", "error",
            "-select_streams", "a",
            "-show_entries", "stream=index",
            "-of", "csv=p=0",
            video_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return bool(result.stdout.strip())


def run_cancellable_subprocess(command, cancel_check=None, proc_callback=None):
    """Run a child process via Popen so active cancellation immediately terminates it."""
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")

    proc = subprocess.Popen(
        command,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if proc_callback:
        proc_callback(proc, True)
    try:
        while True:
            if cancel_check and cancel_check():
                try:
                    proc.terminate()
                except OSError:
                    pass
                try:
                    proc.communicate(timeout=2)
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except OSError:
                        pass
                    proc.communicate()
                raise InterruptedError("Video processing cancelled successfully.")
            try:
                # communicate drains stderr while waiting. Polling first can deadlock
                # when a verbose child (such as FFmpeg) fills the stderr pipe.
                _, stderr_text = proc.communicate(timeout=0.15)
                if proc.returncode != 0:
                    raise subprocess.CalledProcessError(
                        proc.returncode, command, output="", stderr=stderr_text
                    )
                return stderr_text
            except subprocess.TimeoutExpired:
                continue
    finally:
        if proc_callback:
            proc_callback(proc, False)


def extract_audio(video_path, audio_path, cancel_check=None, proc_callback=None):
    """Extract 16 kHz mono WAV audio from a video file."""
    validate_video_file(video_path)

    audio_dir = os.path.dirname(audio_path)
    if audio_dir:
        os.makedirs(audio_dir, exist_ok=True)

    command = [
        "ffmpeg", "-y",
        "-i", video_path,
        "-vn",
        "-acodec", "pcm_s16le",
        "-ar", "16000",
        "-ac", "1",
        audio_path
    ]

    run_cancellable_subprocess(
        command,
        cancel_check=cancel_check,
        proc_callback=proc_callback,
    )
