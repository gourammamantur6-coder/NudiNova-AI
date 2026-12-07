
import json
import logging
import os
import shutil
import socket
import subprocess
import sys
from threading import Event, Lock, Thread
import time
import traceback
from urllib.parse import urlparse
import uuid

from flask import (
    Flask,
    flash,
    jsonify,
    make_response,
    redirect,
    render_template,
    request,
    send_from_directory,
    session,
    url_for,
)
from werkzeug.utils import secure_filename
import yt_dlp

from module1_video.video_processing import (
    allowed_file,
    extract_audio,
    extract_youtube_video_id,
    find_cached_video_for_url,
    record_cached_url,
    validate_video_file,
)
from module2_speech.speech_to_text import (
    transcribe_audio,
    unload_model as unload_asr_model,
)
from module3_translation.translate import (
    clean_kannada_text,
    is_kannada_translation,
    translate_segments,
    unload_model as unload_translation_model,
)
from module4_dubbing.dubbing import (
    combine_audio_segments,
    generate_audio_for_segments,
)
from module5_subtitles.subtitle_generator import (
    generate_subtitles,
    srt_to_vtt,
    validate_kannada_srt,
)
from module6_video_output.video_generator import (
    create_final_video,
    get_duration as get_media_duration,
    validate_output_video,
)


def _load_env_file():
    """Load key=value pairs from .env without printing or overwriting existing env vars."""
    env_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.isfile(env_path):
        return
    try:
        with open(env_path, "r", encoding="utf-8") as env_file:
            for raw_line in env_file:
                line = raw_line.strip()
                if not line or line.startswith("#"):
                    continue
                if line.startswith("export "):
                    line = line[7:].strip()
                if "=" not in line:
                    continue
                key, value = line.split("=", 1)
                key = key.strip()
                value = value.strip().strip("\"'")
                if key and value:
                    os.environ.setdefault(key, value)
    except OSError:
        pass


_load_env_file()

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        try:
            _stream.reconfigure(line_buffering=True)
        except Exception:
            pass

app = Flask(__name__)

app.secret_key = os.environ.get("FLASK_SECRET_KEY") or os.urandom(32)

app.config["SESSION_PERMANENT"] = False
app.config["MAX_CONTENT_LENGTH"] = 2048 * 1024 * 1024  # 2 GB for long videos

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_FOLDER = os.path.join(BASE_DIR, "uploads")
AUDIO_FOLDER = os.path.join(BASE_DIR, "extracted_audio")
OUTPUT_FOLDER = os.path.join(BASE_DIR, "output")
JOBS_FOLDER = os.path.join(BASE_DIR, "jobs")
LOG_FOLDER = os.path.join(BASE_DIR, "logs")
POT_SERVER_DIR = os.path.join(BASE_DIR, "bgutil-ytdlp-pot-provider", "server")

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(AUDIO_FOLDER, exist_ok=True)
os.makedirs(OUTPUT_FOLDER, exist_ok=True)
os.makedirs(JOBS_FOLDER, exist_ok=True)
os.makedirs(LOG_FOLDER, exist_ok=True)

# Use an isolated logger so Werkzeug's terminal startup banner ("Running on http://127.0.0.1:5000")
# is never captured or hidden by Python's root logger.
logger = logging.getLogger("kannada_ai")
logger.setLevel(logging.INFO)
logger.propagate = False
if not logger.handlers:
    _file_handler = logging.FileHandler(
        os.path.join(LOG_FOLDER, "kannada_ai.log"),
        encoding="utf-8",
    )
    _file_handler.setFormatter(
        logging.Formatter("%(asctime)s [%(levelname)s] %(message)s")
    )
    logger.addHandler(_file_handler)

JOBS_LOCK = Lock()
PIPELINE_EXEC_LOCK = Lock()
JOBS = {}
JOB_CANCEL_EVENTS = {}
JOB_SUBPROCESSES = {}
LATEST_JOB_ID = None


class JobCancelledError(InterruptedError):
    """Raised when an active processing job is cancelled by the user."""


def _get_cancel_event(job_id):
    with JOBS_LOCK:
        ev = JOB_CANCEL_EVENTS.get(job_id)
        if ev is None:
            ev = Event()
            JOB_CANCEL_EVENTS[job_id] = ev
        return ev


def _is_job_cancelled(job_id):
    if not job_id:
        return False
    with JOBS_LOCK:
        ev = JOB_CANCEL_EVENTS.get(job_id)
        if ev is not None and ev.is_set():
            return True
        st = JOBS.get(job_id) or {}
        return st.get("status") == "cancelled"


def _check_job_cancelled(job_id):
    if _is_job_cancelled(job_id):
        raise JobCancelledError("Video processing cancelled successfully.")


def _register_job_subprocess(job_id, proc, register=True):
    if not job_id or proc is None:
        return
    with JOBS_LOCK:
        procs = JOB_SUBPROCESSES.setdefault(job_id, set())
        if register:
            procs.add(proc)
        else:
            procs.discard(proc)


def _terminate_job_subprocesses(job_id):
    with JOBS_LOCK:
        procs = list(JOB_SUBPROCESSES.get(job_id) or [])
    for proc in procs:
        try:
            if proc.poll() is None:
                proc.terminate()
        except OSError:
            pass
    deadline = time.time() + 1.5
    for proc in procs:
        remaining = max(0.0, deadline - time.time())
        try:
            if proc.poll() is None:
                proc.wait(timeout=remaining)
        except (subprocess.TimeoutExpired, OSError):
            try:
                proc.kill()
            except OSError:
                pass


def _remove_path_with_retry(target):
    """Delete a file or directory, retrying briefly on Windows file-handle close delay."""
    for attempt in range(5):
        try:
            if os.path.isdir(target):
                shutil.rmtree(target)
            elif os.path.isfile(target):
                os.remove(target)
            return
        except OSError:
            if attempt < 4:
                time.sleep(0.1)


def _cleanup_cancelled_job_files(job_id, uploaded_filepath=None):
    """Safely clean temporary processing artifacts of a cancelled job only."""
    safe_id = os.path.basename(str(job_id or "").strip())
    if safe_id:
        job_dir = os.path.join(JOBS_FOLDER, safe_id)
        if os.path.isdir(job_dir):
            for entry in os.listdir(job_dir):
                if entry == "state.json":
                    continue
                _remove_path_with_retry(os.path.join(job_dir, entry))

    if uploaded_filepath and safe_id:
        try:
            abs_up = os.path.abspath(uploaded_filepath)
            abs_dir = os.path.abspath(UPLOAD_FOLDER)
            stem = os.path.splitext(os.path.basename(abs_up))[0]
            if (
                os.path.dirname(abs_up) == abs_dir
                and stem.endswith(f"_{safe_id}")
                and os.path.isfile(abs_up)
            ):
                _remove_path_with_retry(abs_up)
        except OSError:
            pass


def cancel_job(job_id):
    """Cancel an active or queued processing job and terminate its subprocesses."""
    safe_id = os.path.basename(str(job_id or "").strip())
    if not safe_id:
        return None
    _get_cancel_event(safe_id).set()
    _terminate_job_subprocesses(safe_id)
    with JOBS_LOCK:
        current = JOBS.get(safe_id) or _default_job_state(safe_id)
        if current.get("status") == "done":
            return dict(current)
        current.update({
            "status": "cancelled",
            "stage": "cancelled",
            "stage_label": "Cancelled",
            "progress": 0,
            "detail": "Video processing cancelled successfully.",
            "message": "Video processing cancelled successfully.",
            "video_ready": False,
            "output_path": "",
        })
        JOBS[safe_id] = current
        snapshot = dict(current)
    _persist_job_state(safe_id, snapshot)
    return snapshot


def _default_job_state(job_id=""):
    return {
        "job_id": job_id,
        "status": "idle",
        "stage": "idle",
        "stage_label": "Idle",
        "progress": 0,
        "detail": "",
        "detected_language": "",
        "output_mode": "dub_and_sub",
        "voice_override": "",
        "message": "",
        "video_ready": False,
        "video_version": 0,
        "output_path": "",
    }


def _job_state_path(job_id):
    safe_id = os.path.basename(str(job_id or "").strip())
    if not safe_id:
        return None
    return os.path.join(JOBS_FOLDER, safe_id, "state.json")


def _persist_job_state(job_id, state):
    state_path = _job_state_path(job_id)
    if not state_path:
        return
    try:
        os.makedirs(os.path.dirname(state_path), exist_ok=True)
        tmp = state_path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, ensure_ascii=False, indent=2)
        os.replace(tmp, state_path)
    except OSError:
        pass


def _set_job_state(job_id, **updates):
    with JOBS_LOCK:
        if job_id not in JOBS:
            JOBS[job_id] = _default_job_state(job_id)
        # Never allow late progress updates from a stopping thread to clobber cancelled state
        if JOBS[job_id].get("status") == "cancelled" and updates.get("status") != "cancelled":
            return
        JOBS[job_id].update(updates)
        snapshot = dict(JOBS[job_id])
    _persist_job_state(job_id, snapshot)


def _get_job_state(job_id=None):
    with JOBS_LOCK:
        target_id = job_id or LATEST_JOB_ID
        if target_id and target_id in JOBS:
            return dict(JOBS[target_id])

    # Recover job state from disk if the server restarted.
    if job_id:
        safe_id = os.path.basename(job_id)
        state_path = _job_state_path(safe_id)
        if state_path and os.path.isfile(state_path):
            try:
                with open(state_path, "r", encoding="utf-8") as f:
                    saved = json.load(f)
                if isinstance(saved, dict):
                    if saved.get("status") in ("running", "queued"):
                        saved["status"] = "error"
                        saved["stage"] = "error"
                        saved["stage_label"] = "Interrupted"
                        saved["progress"] = 0
                        saved["message"] = "Server restarted while processing. Please resubmit."
                        saved["detail"] = saved["message"]
                        saved["video_ready"] = False
                    return saved
            except (OSError, json.JSONDecodeError):
                pass

        job_mp4 = os.path.abspath(os.path.join(JOBS_FOLDER, safe_id, "kannada_video.mp4"))
        if os.path.isfile(job_mp4):
            return {
                "job_id": safe_id,
                "status": "done",
                "stage": "done",
                "stage_label": "Completed",
                "progress": 100,
                "detail": "Your Kannada dubbed video is ready to watch and download.",
                "detected_language": "",
                "message": "Kannada video generated successfully!",
                "video_ready": True,
                "video_version": int(os.path.getmtime(job_mp4)),
                "output_path": job_mp4,
            }

    return _default_job_state("")


LANGUAGE_CODES = {
    "English": "en",
    "Hindi": "hi",
    "Tamil": "ta",
    "Telugu": "te",
    "Malayalam": "ml",
    "Marathi": "mr",
    "Bengali": "bn",
}

LANGUAGE_NAMES = {
    "en": "English",
    "as": "Assamese",
    "bn": "Bengali",
    "gu": "Gujarati",
    "hi": "Hindi",
    "kn": "Kannada",
    "ks": "Kashmiri",
    "mai": "Maithili",
    "ml": "Malayalam",
    "mni": "Manipuri",
    "mr": "Marathi",
    "ne": "Nepali",
    "or": "Odia",
    "od": "Odia",
    "pa": "Punjabi",
    "sa": "Sanskrit",
    "sat": "Santali",
    "sd": "Sindhi",
    "ta": "Tamil",
    "te": "Telugu",
    "ur": "Urdu",
}


def _format_user_error(error):
    """Return a clean user-facing error message without exposing tracebacks or secrets."""
    msg = str(error or "Unexpected error during video processing.")
    lower = msg.lower()

    if "could not copy chrome cookie database" in lower or (
        "cookie" in lower and ("permission" in lower or "locked" in lower or "dpapi" in lower)
    ):
        return (
            "YouTube requested browser verification, but Chrome's cookie database is locked "
            "while Chrome is open. Please close Chrome completely and try again, or upload the MP4 file directly."
        )

    if isinstance(error, yt_dlp.utils.DownloadError):
        if "sign in to confirm" in lower or "not a bot" in lower:
            return (
                "YouTube blocked automated download for this link. Please close Chrome so cookies "
                "can be read safely and retry, or download the video and upload the MP4 file directly."
            )
        if "private video" in lower:
            return "This YouTube video is private and cannot be downloaded."
        if "age" in lower and ("confirm" in lower or "sign in" in lower or "restricted" in lower):
            return (
                "This YouTube video is age-restricted. Please close Chrome while signed in to YouTube "
                "and retry, or upload the MP4 file directly."
            )
        if "video unavailable" in lower or "removed" in lower or "no longer available" in lower:
            return "This YouTube video is unavailable or has been removed."
        first_line = msg.splitlines()[0]
        return f"Video download failed: {first_line}"

    if isinstance(error, subprocess.CalledProcessError):
        return (
            "Audio extraction or video rendering failed. "
            "Please check the input video and FFmpeg installation."
        )
    if isinstance(error, (FileNotFoundError, ValueError)):
        return msg

    if "NoAudioReceived" in msg or "TTS failed" in msg:
        return msg
    if "no space left" in lower:
        return "Insufficient disk space to complete video processing."
    if "unsupported url" in lower or "is not a valid url" in lower:
        return "The provided link is not a supported video URL."
    return f"Video processing failed: {msg.splitlines()[0]}"


def resolve_downloaded_filepath(ydl, info):
    """Find the actual downloaded/merged video file produced by yt-dlp."""
    candidates = []

    for item in info.get("requested_downloads") or []:
        if item.get("filepath"):
            candidates.append(item["filepath"])

    if info.get("filepath"):
        candidates.append(info["filepath"])

    prepared = ydl.prepare_filename(info)
    if prepared:
        candidates.append(prepared)
        stem, _ = os.path.splitext(prepared)
        candidates.append(f"{stem}.mp4")

    for path in candidates:
        if path and os.path.isfile(path):
            return path

    raise FileNotFoundError("Downloaded video file not found.")


def _build_ydl_options(download_dir, progress_hook=None, use_chrome_cookies=False):
    opts = {
        "format": (
            "bestvideo[height<=720][vcodec^=avc1]+bestaudio[ext=m4a]/"
            "bestvideo[height<=720][ext=mp4]+bestaudio[ext=m4a]/"
            "bestvideo[height<=720]+bestaudio/"
            "best[height<=720]/best"
        ),
        "merge_output_format": "mp4",
        "restrictfilenames": True,
        "outtmpl": os.path.join(
            download_dir,
            "%(title).60s-%(id)s.%(ext)s"
        ),
        "noplaylist": True,
        "retries": 3,
        "fragment_retries": 3,
        "socket_timeout": 30,
    }

    if progress_hook:
        opts["progress_hooks"] = [progress_hook]

    node_path = shutil.which("node")
    if node_path:
        opts["js_runtimes"] = {
            "node": {"path": node_path}
        }

    if os.path.isfile(os.path.join(POT_SERVER_DIR, "build", "main.js")):
        opts["extractor_args"] = {
            "youtubepot-bgutilscript": {
                "server_home": [POT_SERVER_DIR]
            }
        }

    if use_chrome_cookies:
        opts["cookiesfrombrowser"] = ("chrome",)
        opts["quiet"] = True

    return opts


def _is_youtube_auth_or_bot_error(error):
    lower = str(error or "").lower()
    return any(
        token in lower
        for token in (
            "sign in to confirm",
            "not a bot",
            "use --cookies",
            "cookies-from-browser",
            "age-restricted",
            "confirm your age",
        )
    )


def download_video_from_url(video_url, progress_hook=None, download_dir=UPLOAD_FOLDER):
    """Download a video from YouTube or direct URL, reusing cached downloads and Chrome cookies if needed."""
    os.makedirs(download_dir, exist_ok=True)
    cached_path = find_cached_video_for_url(video_url, download_dir=download_dir)
    if cached_path:
        logger.info("Reusing cached downloaded video: %s", cached_path)
        return cached_path

    primary_opts = _build_ydl_options(
        download_dir,
        progress_hook=progress_hook,
        use_chrome_cookies=False,
    )

    try:
        with yt_dlp.YoutubeDL(primary_opts) as ydl:
            info = ydl.extract_info(video_url, download=True)
            resolved = resolve_downloaded_filepath(ydl, info)
            record_cached_url(video_url, resolved, download_dir=download_dir)
            return resolved
    except yt_dlp.utils.DownloadError as primary_error:
        if not _is_youtube_auth_or_bot_error(primary_error):
            raise

        logger.info("YouTube requested verification; retrying once with Chrome browser cookies.")
        cookie_opts = _build_ydl_options(
            download_dir,
            progress_hook=progress_hook,
            use_chrome_cookies=True,
        )
        try:
            with yt_dlp.YoutubeDL(cookie_opts) as ydl:
                info = ydl.extract_info(video_url, download=True)
                resolved = resolve_downloaded_filepath(ydl, info)
                record_cached_url(video_url, resolved, download_dir=download_dir)
                return resolved
        except PermissionError as lock_err:
            raise yt_dlp.utils.DownloadError(
                "Could not copy Chrome cookie database because Chrome is locking it."
            ) from lock_err
        except Exception as cookie_err:
            lower = str(cookie_err).lower()
            if "cookie" in lower or "permission" in lower or "dpapi" in lower or "sqlite" in lower:
                raise yt_dlp.utils.DownloadError(
                    "Could not copy Chrome cookie database because Chrome is open."
                ) from cookie_err
            raise


def _check_disk_space(min_mb=150):
    """Fail fast with a friendly message if disk free space is too low."""
    free_bytes = shutil.disk_usage(os.path.abspath(OUTPUT_FOLDER)).free
    if free_bytes < min_mb * 1024 * 1024:
        raise RuntimeError(
            f"Low disk space ({free_bytes // (1024 * 1024)} MB free). "
            f"Please free at least {min_mb} MB before processing."
        )


def _run_pipeline(
    job_id,
    filepath=None,
    video_url=None,
    source_language="auto",
    output_mode="dub_and_sub",
    voice_override=None,
):
    """Execute the full isolated KannadaAI pipeline with real cancellation and progress updates."""
    voice_override = str(voice_override or "").strip().lower()
    if voice_override not in ("male", "female"):
        raise ValueError("A valid Kannada voice preference is required before processing starts.")
    _check_disk_space()
    subtitles_only = (str(output_mode or "").strip() == "subtitles_only")
    job_dir = os.path.join(JOBS_FOLDER, job_id)
    os.makedirs(job_dir, exist_ok=True)

    job_audio_wav = os.path.join(job_dir, "extracted_audio.wav")
    job_transcript_json = os.path.join(job_dir, "transcript.json")
    job_kannada_json = os.path.join(job_dir, "kannada_transcript.json")
    job_kannada_audio_dir = os.path.join(job_dir, "kannada_audio")
    job_subtitles_srt = os.path.join(job_dir, "kannada_subtitles.srt")
    job_output_mp4 = os.path.join(job_dir, "kannada_video.mp4")

    cancel_check = lambda: _is_job_cancelled(job_id)
    proc_cb = lambda proc, register=True: _register_job_subprocess(job_id, proc, register=register)
    keep_models = os.environ.get("KANNADAAI_KEEP_MODELS", "").strip() == "1"
    lock_acquired = False

    try:
        _check_job_cancelled(job_id)
        if _get_job_state(job_id).get("status") == "queued":
            _set_job_state(
                job_id,
                stage="queued",
                stage_label="Waiting in Queue",
                progress=2,
                detail="Waiting for active video job to finish...",
            )

        while not PIPELINE_EXEC_LOCK.acquire(timeout=0.25):
            _check_job_cancelled(job_id)
        lock_acquired = True
        _check_job_cancelled(job_id)

        try:
            _set_job_state(
                job_id,
                status="running",
                stage="starting",
                stage_label="Starting",
                progress=3,
                detail="Initializing video processing...",
            )

            if video_url:
                _check_job_cancelled(job_id)
                _set_job_state(
                    job_id,
                    stage="downloading",
                    stage_label="Downloading Video",
                    progress=5,
                    detail="Fetching video from link...",
                )

                def _dl_hook(d):
                    _check_job_cancelled(job_id)
                    if d.get("status") == "downloading":
                        total = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
                        done = d.get("downloaded_bytes") or 0
                        pct = int(5 + (done / total) * 10) if total else 8
                        _set_job_state(
                            job_id,
                            progress=min(15, pct),
                            detail="Downloading video stream...",
                        )
                    elif d.get("status") == "finished":
                        _set_job_state(
                            job_id,
                            progress=15,
                            detail="Merging video and audio streams...",
                        )

                filepath = download_video_from_url(
                    video_url,
                    progress_hook=_dl_hook,
                    download_dir=UPLOAD_FOLDER,
                )

            _check_job_cancelled(job_id)
            t_pipeline_start = time.time()

            # STEP 1: Extract audio
            _set_job_state(
                job_id,
                stage="extracting_audio",
                stage_label="Extracting Audio",
                progress=18,
                detail="Validating video and extracting audio track...",
            )
            t0 = time.time()
            extract_audio(
                filepath,
                job_audio_wav,
                cancel_check=cancel_check,
                proc_callback=proc_cb,
            )
            t_extract = time.time() - t0
            _check_job_cancelled(job_id)

            # STEP 2: Transcribe and detect language
            _set_job_state(
                job_id,
                stage="transcription",
                stage_label="Transcribing Speech",
                progress=24,
                detail="Detecting language and converting speech to text...",
            )
            selected_lang_code = LANGUAGE_CODES.get(source_language)

            def _asr_progress(done, total, msg):
                _check_job_cancelled(job_id)
                pct = 24 + int((done / max(1, total)) * 18)
                _set_job_state(job_id, progress=min(42, pct), detail=msg)

            t0 = time.time()
            transcript = transcribe_audio(
                job_audio_wav,
                language=selected_lang_code,
                progress_callback=_asr_progress,
                output_path=job_transcript_json,
                cancel_check=cancel_check,
            )
            t_asr = time.time() - t0
            if not keep_models:
                unload_asr_model()
            _check_job_cancelled(job_id)

            detected_language = transcript["language"]
            if detected_language == "kn":
                raise ValueError(
                    "Detected Kannada speech in this video. Kannada-to-Kannada translation is not allowed; "
                    "please choose a video in English, Hindi, Telugu, Tamil, Malayalam, Marathi, or Bengali."
                )
            detected_language_name = LANGUAGE_NAMES.get(detected_language, detected_language)
            print("Selected language:", source_language)
            print("Detected language:", detected_language)

            # STEP 3: Translate into Kannada
            _set_job_state(
                job_id,
                stage="translation",
                stage_label="Translating to Kannada",
                progress=44,
                detected_language=detected_language_name,
                detail=f"Detected {detected_language_name}. Translating locally into Kannada...",
            )

            def _trans_progress(done, total, msg):
                _check_job_cancelled(job_id)
                pct = 44 + int((done / max(1, total)) * 16)
                _set_job_state(job_id, progress=min(60, pct), detail=msg)

            t0 = time.time()
            translate_segments(
                detected_language,
                progress_callback=_trans_progress,
                allow_script_override=(selected_lang_code is None),
                input_path=job_transcript_json,
                output_path=job_kannada_json,
                cancel_check=cancel_check,
                reject_kannada_source=True,
            )
            t_mt = time.time() - t0
            if not keep_models:
                unload_translation_model()
            _check_job_cancelled(job_id)

            if subtitles_only:
                t_tts = 0.0
                t_sync = 0.0
                final_audio = None
            else:
                # STEP 4: Generate Kannada audio
                _set_job_state(
                    job_id,
                    stage="dubbing",
                    stage_label="Generating Kannada Voice",
                    progress=62,
                    detail="Synthesizing Kannada voice segments...",
                )

                def _tts_progress(done, total, msg):
                    _check_job_cancelled(job_id)
                    pct = 62 + int((done / max(1, total)) * 16)
                    _set_job_state(job_id, progress=min(78, pct), detail=msg)

                t0 = time.time()
                generate_audio_for_segments(
                    progress_callback=_tts_progress,
                    transcript_path=job_kannada_json,
                    audio_folder=job_kannada_audio_dir,
                    voice_override=voice_override,
                    cancel_check=cancel_check,
                )
                t_tts = time.time() - t0
                _check_job_cancelled(job_id)

                # STEP 5: Synchronize Kannada audio
                def _sync_progress(done, total, msg):
                    _check_job_cancelled(job_id)
                    pct = 78 + int((done / max(1, total)) * 7)
                    _set_job_state(job_id, progress=min(85, pct), detail=msg)

                t0 = time.time()
                source_video_duration = get_media_duration(filepath)
                final_audio = combine_audio_segments(
                    progress_callback=_sync_progress,
                    transcript_path=job_kannada_json,
                    audio_folder=job_kannada_audio_dir,
                    max_duration=source_video_duration,
                    cancel_check=cancel_check,
                    proc_callback=proc_cb,
                )
                t_sync = time.time() - t0
                _check_job_cancelled(job_id)

            # STEP 6 & 7: Load translated transcript and generate subtitles
            _set_job_state(
                job_id,
                stage="subtitles",
                stage_label="Generating Kannada Subtitles",
                progress=87,
                detail="Creating synchronized Kannada SRT subtitles...",
            )
            t0 = time.time()
            with open(job_kannada_json, "r", encoding="utf-8") as file:
                updated_transcript = json.load(file)

            max_sub_duration = get_media_duration(filepath)
            if final_audio:
                max_sub_duration = max(max_sub_duration, get_media_duration(final_audio))
            subtitle_path = generate_subtitles(
                updated_transcript["segments"],
                output_path=job_subtitles_srt,
                max_duration=max_sub_duration,
            )
            t_sub = time.time() - t0
            _check_job_cancelled(job_id)

            # STEP 8: Generate final video
            _set_job_state(
                job_id,
                stage="final_video",
                stage_label="Creating Final Video",
                progress=92,
                detail=(
                    "Adding Kannada subtitles to video..."
                    if subtitles_only
                    else "Combining video, Kannada audio, and Kannada subtitles..."
                ),
            )
            t0 = time.time()
            final_video = create_final_video(
                filepath,
                final_audio,
                subtitle_path,
                output_path=job_output_mp4,
                cancel_check=cancel_check,
                proc_callback=proc_cb,
            )
            _check_job_cancelled(job_id)
            validate_output_video(final_video)
            t_mux = time.time() - t0

            total_elapsed = time.time() - t_pipeline_start
            logger.info(
                "Job %s completed in %.2fs (extract=%.2fs, asr=%.2fs, mt=%.2fs, tts=%.2fs, sync=%.2fs, sub=%.2fs, mux=%.2fs)",
                job_id, total_elapsed, t_extract, t_asr, t_mt, t_tts, t_sync, t_sub, t_mux,
            )

            # Mirror latest completed output only when job was not cancelled
            _check_job_cancelled(job_id)
            latest_shared = os.path.join(OUTPUT_FOLDER, "kannada_video.mp4")
            try:
                shutil.copy2(final_video, latest_shared)
            except OSError:
                pass

            version = int(time.time())
            asr_warnings = transcript.get("warnings") or []
            output_label = "Kannada subtitled video" if subtitles_only else "Kannada dubbed video"
            message = f"Detected source language: {detected_language_name}. {output_label.title()} generated successfully!"
            detail_msg = (
                f"Your {output_label} is ready. Note: {asr_warnings[0]}"
                if asr_warnings
                else f"Your {output_label} is ready to watch and download."
            )
            _set_job_state(
                job_id,
                status="done",
                stage="done",
                stage_label="Completed",
                progress=100,
                detail=detail_msg,
                detected_language=detected_language_name,
                voice_override=voice_override,
                warnings=asr_warnings,
                message=message,
                video_ready=True,
                video_version=version,
                output_path=os.path.abspath(final_video),
            )
            return detected_language_name, version
        finally:
            pass

    except (JobCancelledError, InterruptedError):
        logger.info("Pipeline cancelled for job %s", job_id)
        if not keep_models:
            try:
                unload_asr_model()
                unload_translation_model()
            except Exception:
                pass
        _terminate_job_subprocesses(job_id)
        _cleanup_cancelled_job_files(job_id, uploaded_filepath=filepath if not video_url else None)
        _set_job_state(
            job_id,
            status="cancelled",
            stage="cancelled",
            stage_label="Cancelled",
            progress=0,
            detail="Video processing cancelled successfully.",
            message="Video processing cancelled successfully.",
            video_ready=False,
            output_path="",
        )
        return None, 0

    except Exception as error:
        if _is_job_cancelled(job_id):
            _terminate_job_subprocesses(job_id)
            _cleanup_cancelled_job_files(job_id, uploaded_filepath=filepath if not video_url else None)
            _set_job_state(
                job_id,
                status="cancelled",
                stage="cancelled",
                stage_label="Cancelled",
                progress=0,
                detail="Video processing cancelled successfully.",
                message="Video processing cancelled successfully.",
                video_ready=False,
                output_path="",
            )
            return None, 0
        logger.exception("Pipeline error for job %s", job_id)
        traceback.print_exc()
        user_msg = _format_user_error(error)
        _set_job_state(
            job_id,
            status="error",
            stage="error",
            stage_label="Failed",
            progress=0,
            detail=user_msg,
            message=user_msg,
            video_ready=False,
        )
        raise
    finally:
        if lock_acquired:
            PIPELINE_EXEC_LOCK.release()


def _validate_and_prepare_input(req, job_id):
    """Validate uploaded file or URL input and return (filepath, video_url, source_language, output_mode, voice_override)."""
    video = req.files.get("video")
    video_url = req.form.get("video_url", "").strip()
    source_language = req.form.get("source_language", "auto").strip()
    output_mode = req.form.get("output_mode", "dub_and_sub").strip() or "dub_and_sub"
    if output_mode not in ("dub_and_sub", "subtitles_only"):
        output_mode = "dub_and_sub"
    voice_override = req.form.get("voice_override", "").strip().lower()
    if voice_override not in ("male", "female"):
        raise ValueError(
            "Please select a Kannada voice preference (Male Voice - kn-IN-GaganNeural or Female Voice - kn-IN-SapnaNeural)."
        )

    if source_language.lower() in ("kannada", "kn"):
        raise ValueError(
            "Kannada cannot be selected as a source language because Kannada is the fixed target language."
        )
    if source_language != "auto" and source_language not in LANGUAGE_CODES:
        raise ValueError(
            "Please select Auto Detect or one of the 7 supported source languages (English, Hindi, Telugu, Tamil, Malayalam, Marathi, Bengali)."
        )

    logger.info("Input validation started (URL=%s, upload=%s).", bool(video_url), bool(video and video.filename))

    if not video_url and (not video or video.filename == ""):
        raise ValueError("Please upload a video or paste a video link.")

    if video_url and video and video.filename:
        raise ValueError("Please provide either a video file or a link, not both.")

    if video_url:
        try:
            parsed_url = urlparse(video_url)
            host = (parsed_url.hostname or "").lower()
        except ValueError:
            parsed_url = None
            host = ""
        if (
            parsed_url is None
            or parsed_url.scheme not in ("http", "https")
            or not host
            or parsed_url.username is not None
            or parsed_url.password is not None
        ):
            raise ValueError("Please enter a valid video URL.")
        youtube_hosts = {
            "youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com",
            "youtube-nocookie.com", "www.youtube-nocookie.com", "youtu.be",
        }
        direct_video_exts = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
        if host not in youtube_hosts and os.path.splitext(parsed_url.path.lower())[1] not in direct_video_exts:
            raise ValueError("Unsupported video link. Use a YouTube link or a direct MP4, MOV, MKV, AVI, or WebM URL.")
        if host in youtube_hosts and not extract_youtube_video_id(video_url):
            raise ValueError("Please enter a valid YouTube video URL.")
        return None, video_url, source_language, output_mode, voice_override

    if not allowed_file(video.filename):
        raise ValueError("Unsupported video format.")

    _, original_ext = os.path.splitext(video.filename)
    clean_name = secure_filename(video.filename)
    if not clean_name or clean_name.startswith("."):
        clean_name = f"upload_{int(time.time())}{original_ext.lower()}"

    stem, ext = os.path.splitext(clean_name)
    unique_filename = f"{stem}_{job_id}{ext}"
    filepath = os.path.join(UPLOAD_FOLDER, unique_filename)
    video.save(filepath)
    try:
        validate_video_file(filepath)
    except Exception:
        if os.path.exists(filepath):
            os.remove(filepath)
        raise
    return filepath, None, source_language, output_mode, voice_override


def _resolve_output_video_path(job_id=None):
    if job_id:
        safe_id = os.path.basename(job_id)
        state = _get_job_state(safe_id)
        if state.get("status") != "done":
            return None
        candidate = state.get("output_path")
        if candidate and os.path.isfile(candidate):
            return candidate
        job_mp4 = os.path.abspath(os.path.join(JOBS_FOLDER, safe_id, "kannada_video.mp4"))
        if os.path.isfile(job_mp4):
            return job_mp4
        return None

    latest = _get_job_state()
    if latest.get("status") == "done" and latest.get("output_path") and os.path.isfile(latest["output_path"]):
        return latest["output_path"]
    return None


# Serve the generated Kannada video for playback
@app.route("/output_video")
def output_video():
    job_id = request.args.get("job_id", "").strip() or None
    path = _resolve_output_video_path(job_id)
    if not path:
        return ("Video not found", 404)
    response = make_response(
        send_from_directory(
            os.path.dirname(path),
            os.path.basename(path),
            mimetype="video/mp4",
            max_age=0,
        )
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    response.headers["Pragma"] = "no-cache"
    return response


# Download the completed Kannada dubbed MP4 video
@app.route("/download_video")
def download_video():
    job_id = request.args.get("job_id", "").strip() or None
    path = _resolve_output_video_path(job_id)
    if not path:
        flash("No generated Kannada video is available to download yet.", "error")
        return redirect(url_for("home"))
    response = make_response(
        send_from_directory(
            os.path.dirname(path),
            os.path.basename(path),
            mimetype="video/mp4",
            as_attachment=True,
            download_name="kannada_dubbed_video.mp4",
            max_age=0,
        )
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


def _resolve_job_file(filename, job_id=None):
    if job_id:
        safe_id = os.path.basename(job_id)
        if _is_job_cancelled(safe_id):
            return None
        state = _get_job_state(safe_id)
        if state.get("status") in ("error", "cancelled"):
            return None
        candidate = os.path.abspath(os.path.join(JOBS_FOLDER, safe_id, filename))
        if os.path.isfile(candidate):
            return candidate
        return None
    latest = _get_job_state()
    lid = latest.get("job_id")
    if lid and latest.get("status") == "done":
        candidate = os.path.abspath(os.path.join(JOBS_FOLDER, os.path.basename(lid), filename))
        if os.path.isfile(candidate):
            return candidate
    return None


# Serve Kannada WebVTT subtitles for the HTML5 video player
@app.route("/output_subtitles")
def output_subtitles():
    job_id = request.args.get("job_id", "").strip() or None
    srt_path = _resolve_job_file("kannada_subtitles.srt", job_id)
    if not srt_path:
        return ("Subtitles not found", 404)

    with open(srt_path, "r", encoding="utf-8") as f:
        srt_content = f.read()
    try:
        validate_kannada_srt(srt_content)
    except ValueError:
        return ("Kannada subtitles are unavailable because a cue is not translated into Kannada.", 409)
    vtt_content = srt_to_vtt(srt_content)
    response = make_response(vtt_content)
    response.headers["Content-Type"] = "text/vtt; charset=utf-8"
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# Download the generated Kannada SRT subtitle file
@app.route("/download_subtitles")
def download_subtitles():
    job_id = request.args.get("job_id", "").strip() or None
    srt_path = _resolve_job_file("kannada_subtitles.srt", job_id)
    if not srt_path:
        return ("Subtitles not found", 404)
    with open(srt_path, "r", encoding="utf-8") as f:
        try:
            validate_kannada_srt(f.read())
        except ValueError:
            return ("Kannada subtitles are unavailable because a cue is not translated into Kannada.", 409)
    response = make_response(
        send_from_directory(
            os.path.dirname(srt_path),
            os.path.basename(srt_path),
            mimetype="application/x-subrip; charset=utf-8",
            as_attachment=True,
            download_name="kannada_subtitles.srt",
            max_age=0,
        )
    )
    response.headers["Cache-Control"] = "no-store, no-cache, must-revalidate, max-age=0"
    return response


# Return timestamped source transcript & Kannada translation for user review
@app.route("/job_transcript")
def job_transcript():
    job_id = request.args.get("job_id", "").strip() or None
    job_state = _get_job_state(job_id) if job_id else _get_job_state()
    if job_state.get("status") != "done":
        return jsonify({"segments": [], "kannada_full_text": "", "warnings": []}), 404

    kjson = _resolve_job_file("kannada_transcript.json", job_id)
    if not kjson:
        return jsonify({"segments": [], "kannada_full_text": "", "warnings": []}), 404
    with open(kjson, "r", encoding="utf-8") as f:
        data = json.load(f)
    src_json = _resolve_job_file("transcript.json", job_id)
    asr_engine = ""
    if src_json:
        try:
            with open(src_json, "r", encoding="utf-8") as sf:
                asr_engine = json.load(sf).get("asr_engine", "")
        except (OSError, json.JSONDecodeError):
            pass

    validated_segments = []
    kannada_paragraphs = []
    bad_translation_segments = False
    for s in data.get("segments", []):
        orig_txt = str(s.get("original_text", s.get("text", ""))).strip()
        raw_kn = str(s.get("kannada_text", "")).strip()
        cleaned_kn = clean_kannada_text(raw_kn) if (raw_kn and is_kannada_translation(raw_kn)) else ""
        if orig_txt and not cleaned_kn:
            bad_translation_segments = True
        if cleaned_kn:
            kannada_paragraphs.append(cleaned_kn)
        validated_segments.append({
            "start": s.get("dub_start", s.get("start", 0.0)),
            "end": s.get("dub_end", s.get("end", 0.0)),
            "original_text": orig_txt,
            "kannada_text": cleaned_kn,
            "speaker_id": s.get("speaker_id", ""),
            "speaker_gender": s.get("speaker_gender", ""),
            "tts_voice": s.get("tts_voice", ""),
        })

    warnings = list(data.get("warnings") or [])
    if bad_translation_segments:
        warnings.append("ಕೆಲವು ಭಾಗಗಳಿಗೆ ಕನ್ನಡ ಅನುವಾದ ಲಭ್ಯವಿಲ್ಲ.")
    return jsonify({
        "job_id": job_state.get("job_id", job_id or ""),
        "source_language": data.get("source_language", ""),
        "source_language_name": LANGUAGE_NAMES.get(data.get("source_language", ""), data.get("source_language", "")),
        "voice_override": job_state.get("voice_override", ""),
        "asr_engine": asr_engine,
        "translation_model": data.get("translation_model", ""),
        "warnings": warnings,
        "kannada_full_text": "\n".join(kannada_paragraphs),
        "segments": validated_segments,
    })


@app.route("/health")
def health():
    return jsonify({"status": "ok"})


# Live processing status endpoint for browser progress UI
@app.route("/status")
def status():
    job_id = request.args.get("job_id", "").strip() or None
    return jsonify(_get_job_state(job_id))


# Asynchronous job starter used by the browser UI
@app.route("/start", methods=["POST"])
def start_processing():
    global LATEST_JOB_ID
    job_id = uuid.uuid4().hex[:10]

    try:
        filepath, video_url, source_language, output_mode, voice_override = _validate_and_prepare_input(request, job_id)
    except ValueError as error:
        return jsonify({"started": False, "error": str(error)}), 400
    except Exception as error:
        logger.exception("Input preparation error")
        return jsonify({"started": False, "error": _format_user_error(error)}), 500

    with JOBS_LOCK:
        LATEST_JOB_ID = job_id

    initial_status = "queued" if PIPELINE_EXEC_LOCK.locked() else "running"
    _set_job_state(
        job_id,
        status=initial_status,
        stage="starting" if initial_status == "running" else "queued",
        stage_label="Starting" if initial_status == "running" else "Queued",
        progress=2,
        detail=(
            "Preparing video processing pipeline..."
            if initial_status == "running"
            else "Waiting for previous job to finish..."
        ),
        detected_language="",
        output_mode=output_mode,
        voice_override=voice_override,
        message="",
        video_ready=False,
        output_path="",
    )

    def _worker():
        try:
            _run_pipeline(
                job_id=job_id,
                filepath=filepath,
                video_url=video_url,
                source_language=source_language,
                output_mode=output_mode,
                voice_override=voice_override,
            )
        except Exception:
            pass

    Thread(target=_worker, daemon=True).start()
    return jsonify({"started": True, "job_id": job_id}), 202


# Real backend job cancellation endpoint
@app.route("/cancel", methods=["POST"])
def cancel_processing():
    payload = request.get_json(silent=True) or {}
    job_id = (
        str(payload.get("job_id") or request.form.get("job_id") or request.args.get("job_id") or "")
        .strip()
    )
    if not job_id:
        with JOBS_LOCK:
            job_id = LATEST_JOB_ID or ""
    if not job_id:
        return jsonify({"cancelled": False, "error": "No active processing job found."}), 404

    snapshot = cancel_job(job_id)
    if not snapshot:
        return jsonify({"cancelled": False, "error": "Job not found."}), 404

    if snapshot.get("status") == "done":
        return jsonify({"cancelled": False, "error": "Video processing already completed."}), 409

    return jsonify({
        "cancelled": True,
        "job_id": job_id,
        "status": snapshot.get("status", "cancelled"),
        "message": "Video processing cancelled successfully.",
    })


# Home page and synchronous fallback handler
@app.route("/", methods=["GET", "POST"])
def home():
    global LATEST_JOB_ID

    if request.method == "POST":
        session.pop("video_ready", None)
        session.pop("video_version", None)
        session.pop("job_id", None)
        job_id = uuid.uuid4().hex[:10]

        try:
            filepath, video_url, source_language, output_mode, voice_override = _validate_and_prepare_input(request, job_id)
            with JOBS_LOCK:
                LATEST_JOB_ID = job_id
            detected_language_name, version = _run_pipeline(
                job_id=job_id,
                filepath=filepath,
                video_url=video_url,
                source_language=source_language,
                output_mode=output_mode,
                voice_override=voice_override,
            )
            if detected_language_name:
                session["video_ready"] = True
                session["video_version"] = version
                session["job_id"] = job_id
                flash(
                    f"Detected source language: {detected_language_name}. "
                    "Kannada video generated successfully!",
                    "success",
                )
            else:
                flash("Video processing cancelled successfully.", "error")
        except Exception as error:
            flash(_format_user_error(error), "error")

        return redirect(url_for("home"))

    session_job_id = session.pop("job_id", None)
    state = _get_job_state(session_job_id) if session_job_id else _default_job_state("")
    video_ready = bool(
        session_job_id
        and (session.pop("video_ready", False) or state.get("video_ready", False))
        and state.get("status") == "done"
    )
    session.pop("video_ready", None)
    video_version = session.pop("video_version", state.get("video_version") or int(time.time()))
    active_job_id = session_job_id or ""
    has_file = bool(video_ready and active_job_id and _resolve_output_video_path(active_job_id) is not None)

    return render_template(
        "index.html",
        video_ready=has_file,
        video_version=video_version,
        job_id=active_job_id if has_file else "",
        output_mode=state.get("output_mode", "dub_and_sub"),
    )


def _is_port_in_use(host, port):
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.settimeout(0.5)
        return sock.connect_ex((host, port)) == 0


if __name__ == "__main__":
    HOST = "127.0.0.1"
    PORT = 5000

    if _is_port_in_use(HOST, PORT):
        print(
            f"ERROR: Port {PORT} is already in use on {HOST}. "
            "Close the existing Flask/Python process using port 5000 and try again."
        )
        sys.exit(1)

    app.run(
        host=HOST,
        port=PORT,
        debug=False,
        use_reloader=False,
        threaded=True,
    )
