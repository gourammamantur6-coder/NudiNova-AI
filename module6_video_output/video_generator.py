"""FFmpeg-based final MP4 generation with stream-copy optimization and ffprobe validation."""

import json
import os
import subprocess

from module1_video.video_processing import run_cancellable_subprocess


def probe_media(file_path):
    """Return full ffprobe format and stream metadata for a media file."""
    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries",
            "format=duration,size:stream=index,codec_type,codec_name,width,height,pix_fmt,sample_rate,channels",
            "-of", "json",
            file_path,
        ],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        check=True,
    )
    return json.loads(result.stdout or "{}")


def get_media_info(file_path):
    """Return duration (float) and first video stream dimensions (w, h)."""
    data = probe_media(file_path)
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    width, height = 0, 0
    for stream in data.get("streams", []):
        if stream.get("codec_type") == "video":
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            break
    return duration, width, height


def get_duration(file_path):
    duration, _, _ = get_media_info(file_path)
    return duration


def validate_output_video(file_path):
    """Verify the rendered MP4 exists, is non-empty, and has valid video and audio streams."""
    if not os.path.isfile(file_path) or os.path.getsize(file_path) < 1024:
        raise RuntimeError("Final MP4 file is missing or empty.")

    data = probe_media(file_path)
    streams = data.get("streams") or []
    duration = float((data.get("format") or {}).get("duration") or 0.0)
    has_video = any(
        s.get("codec_type") == "video" and int(s.get("width") or 0) > 0 and int(s.get("height") or 0) > 0
        for s in streams
    )
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    if not has_video or not has_audio or duration <= 0.1:
        raise RuntimeError(
            f"Final MP4 validation failed (video={has_video}, audio={has_audio}, duration={duration:.2f}s)."
        )
    return duration


def _escape_ffmpeg_filter_path(path):
    """Escape a file path for FFmpeg's subtitles filter on Windows/Unix."""
    try:
        rel = os.path.relpath(path)
    except ValueError:
        rel = os.path.abspath(path)
    rel = rel.replace("\\", "/").replace(":", "\\:").replace("'", "\\'")
    return rel


def _can_stream_copy_video(video_meta, extra_video_time):
    """Check if video stream is H.264 yuv420p <= 1920px and needs no frame padding."""
    if os.environ.get("KANNADAAI_BURN_SUBTITLES", "").strip() == "1":
        return False
    if extra_video_time > 0.25:
        return False

    for stream in video_meta.get("streams") or []:
        if stream.get("codec_type") == "video":
            codec = (stream.get("codec_name") or "").lower()
            pix_fmt = (stream.get("pix_fmt") or "").lower()
            width = int(stream.get("width") or 0)
            height = int(stream.get("height") or 0)
            return (
                codec == "h264"
                and pix_fmt == "yuv420p"
                and 0 < width <= 1920
                and width % 2 == 0
                and height > 0
                and height % 2 == 0
            )
    return False


def _dub_audio_filter(duration):
    """Pad/trim the Kannada dubbing track cleanly to the video duration without original speech."""
    end = f"{max(0.1, float(duration)):.3f}"
    return f"apad,atrim=duration={end},alimiter=limit=0.95"


def create_final_video(video_path, audio_path, subtitle_path, output_path=None, cancel_check=None, proc_callback=None):
    """Combine video, optional dubbed Kannada audio (or original audio), and Kannada subtitles."""
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")
    resolved_output = output_path or os.path.join("output", "kannada_video.mp4")
    out_dir = os.path.dirname(resolved_output) or "."
    os.makedirs(out_dir, exist_ok=True)

    stem, ext = os.path.splitext(resolved_output)
    temp_output = f"{stem}_tmp{ext or '.mp4'}"

    video_meta = probe_media(video_path)
    video_duration, width, height = get_media_info(video_path)
    keep_original_audio = audio_path is None
    audio_duration = video_duration if keep_original_audio else get_duration(audio_path)

    # The source video defines the timeline. Pad short tracks and trim long tracks so
    # neither subtitles nor audio can extend the finished MP4 beyond the input video.
    extra_video_time = 0.0
    target_duration = video_duration

    use_stream_copy = _can_stream_copy_video(video_meta, extra_video_time)

    if use_stream_copy:
        if keep_original_audio:
            command = [
                "ffmpeg", "-y",
                "-i", video_path,
                "-i", subtitle_path,
                "-map", "0:v:0",
                "-map", "0:a:0",
                "-map", "1:0",
                "-c:v", "copy",
                "-c:a", "copy",
            ]
        else:
            command = [
                "ffmpeg", "-y",
                "-i", video_path,
                "-i", audio_path,
                "-i", subtitle_path,
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-map", "2:0",
                "-af", _dub_audio_filter(video_duration),
                "-c:v", "copy",
                "-c:a", "aac",
                "-b:a", "128k",
                "-metadata:s:a:0", "language=kan",
            ]
        command.extend([
            "-c:s", "mov_text",
            "-metadata:s:s:0", "language=kan",
            "-t", f"{target_duration:.3f}",
            "-movflags", "+faststart",
            "-f", "mp4",
            temp_output,
        ])
    else:
        escaped_sub = _escape_ffmpeg_filter_path(subtitle_path)
        is_portrait = height > width > 0
        font_size = 14 if is_portrait else 17
        margin_v = 26 if is_portrait else 20

        style = (
            f"FontName=Nirmala UI,"
            f"FontSize={font_size},"
            f"PrimaryColour=&H00FFFFFF,"
            f"OutlineColour=&H00000000,"
            f"BorderStyle=1,"
            f"Outline=2,"
            f"Shadow=1,"
            f"MarginV={margin_v}"
        )

        scale_filter = (
            "scale=if(gt(iw\\,1920)\\,1920\\,trunc(iw/2)*2):"
            "if(gt(iw\\,1920)\\,-2\\,trunc(ih/2)*2)"
        )
        video_filters = [scale_filter]
        if extra_video_time > 0.25:
            video_filters.append(
                f"tpad=stop_mode=clone:stop_duration={extra_video_time:.3f}"
            )
        video_filters.append(f"subtitles='{escaped_sub}':force_style='{style}'")

        if keep_original_audio:
            command = [
                "ffmpeg", "-y",
                "-i", video_path,
                "-i", subtitle_path,
                "-vf", ",".join(video_filters),
                "-map", "0:v:0",
                "-map", "0:a:0",
                "-map", "1:0",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
                "-threads", "4",
                "-c:a", "aac",
                "-b:a", "128k",
            ]
        else:
            command = [
                "ffmpeg", "-y",
                "-i", video_path,
                "-i", audio_path,
                "-i", subtitle_path,
                "-vf", ",".join(video_filters),
                "-af", _dub_audio_filter(video_duration),
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-map", "2:0",
                "-c:v", "libx264",
                "-preset", "ultrafast",
                "-crf", "23",
                "-threads", "4",
                "-c:a", "aac",
                "-b:a", "128k",
                "-metadata:s:a:0", "language=kan",
            ]

        command.extend([
            "-c:s", "mov_text",
            "-metadata:s:s:0", "language=kan",
            "-pix_fmt", "yuv420p",
            "-t", f"{target_duration:.3f}",
            "-movflags", "+faststart",
            "-f", "mp4",
            temp_output,
        ])

    try:
        run_cancellable_subprocess(
            command,
            cancel_check=cancel_check,
            proc_callback=proc_callback,
        )
    except Exception:
        if os.path.exists(temp_output):
            os.remove(temp_output)
        raise

    validated_duration = validate_output_video(temp_output)
    os.replace(temp_output, resolved_output)

    mode = "stream-copy" if use_stream_copy else "re-encoded"
    print(f"\nFinal Kannada video created ({mode})!")
    print("Duration:", round(validated_duration, 2), "seconds")
    print("Saved:", resolved_output)

    return resolved_output
