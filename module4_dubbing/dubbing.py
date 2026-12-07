"""Kannada TTS dubbing with safe concurrency, caching, timeouts, and timing sync."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import unicodedata
import wave

import edge_tts

from module1_video.video_processing import run_cancellable_subprocess

FEMALE_VOICE = "kn-IN-SapnaNeural"
MALE_VOICE = "kn-IN-GaganNeural"
VOICE = FEMALE_VOICE
FALLBACK_VOICE = MALE_VOICE
TTS_RATE = "+12%"
TTS_PITCH = "+0Hz"
TTS_VOLUME = "+0%"
TRANSCRIPT_PATH = "translations/kannada_transcript.json"
AUDIO_FOLDER = "kannada_audio"
SHARED_TTS_CACHE_DIR = os.path.join(AUDIO_FOLDER, "tts_cache")
MANIFEST_PATH = os.path.join(AUDIO_FOLDER, "tts_manifest.json")

MAX_RETRIES = 3
TTS_TIMEOUT_SECONDS = 25.0
TTS_CONCURRENCY = 3
SAMPLE_RATE = 24000

MIN_SPEED = 1.0
MAX_SPEED = 1.32
MIN_GAP = 0.06
MAX_DRIFT = 2.0
MAX_TTS_CHARS = 160


def clean_tts_text(text):
    """Normalize text for Edge TTS, stripping invisible marks and risky punctuation."""
    raw = str(text or "")
    cleaned_chars = []
    for ch in raw:
        cat = unicodedata.category(ch)
        if cat in ("Cf", "Cc") and ch not in ("\n", "\t", " "):
            continue
        cleaned_chars.append(ch)
    text = "".join(cleaned_chars)

    # Replace smart/straight quotes and stray formatting symbols that can trigger NoAudioReceived.
    text = re.sub(r"[\"'«»“”‘’`*_~|<>]+", " ", text)
    text = re.sub(r"\.{2,}", ".", text)
    text = re.sub(r"[-–—]{2,}", " ", text)
    text = re.sub(r"\s+([,.?!।॥])", r"\1", text)
    text = " ".join(text.split()).strip()
    return text


def has_speakable_text(text):
    """Return True if text contains at least one letter or digit to pronounce."""
    return any(ch.isalnum() for ch in str(text or ""))


def split_tts_chunks(text, max_chars=MAX_TTS_CHARS):
    """Split long Kannada text into meaningful chunks so Edge TTS never times out or rejects it."""
    text = clean_tts_text(text)
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    sentences = re.split(r"(?<=[.?!।॥])\s+", text)
    chunks = []
    current = ""

    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        if len(sentence) <= max_chars:
            if current and len(current) + 1 + len(sentence) <= max_chars:
                current = f"{current} {sentence}"
            else:
                if current:
                    chunks.append(current)
                current = sentence
            continue

        parts = re.split(r"(?<=[,;:])\s+", sentence)
        for part in parts:
            part = part.strip()
            if not part:
                continue
            if len(part) <= max_chars:
                if current and len(current) + 1 + len(part) <= max_chars:
                    current = f"{current} {part}"
                else:
                    if current:
                        chunks.append(current)
                    current = part
            else:
                words = part.split()
                for word in words:
                    if current and len(current) + 1 + len(word) <= max_chars:
                        current = f"{current} {word}"
                    else:
                        if current:
                            chunks.append(current)
                        current = word

    if current:
        chunks.append(current)

    return [c for c in chunks if has_speakable_text(c)]


async def _synthesize_once(text, output_file, voice=VOICE, rate=TTS_RATE, pitch=TTS_PITCH, volume=TTS_VOLUME):
    communicate = edge_tts.Communicate(text, voice, rate=rate, pitch=pitch, volume=volume)
    await asyncio.wait_for(communicate.save(output_file), timeout=TTS_TIMEOUT_SECONDS)


async def generate_kannada_audio(text, output_file):
    await _synthesize_once(text, output_file, voice=VOICE, rate=TTS_RATE)


async def _try_single_tts_async(text, output_file, voice=VOICE, rate=TTS_RATE, pitch=TTS_PITCH, volume=TTS_VOLUME):
    """Retry a selected voice with graceful fallback to default prosody without changing speaker identity."""
    voice_attempts = [(voice, rate, pitch, volume)]
    if (rate, pitch, volume) != (TTS_RATE, TTS_PITCH, TTS_VOLUME):
        voice_attempts.append((voice, TTS_RATE, TTS_PITCH, TTS_VOLUME))
    voice_attempts.append((voice, "+0%", "+0Hz", "+0%"))
    last_error = None

    for v, r, p, vol in voice_attempts:
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                if os.path.exists(output_file):
                    os.remove(output_file)

                await _synthesize_once(text, output_file, voice=v, rate=r, pitch=p, volume=vol)

                if os.path.exists(output_file) and os.path.getsize(output_file) > 100:
                    return v

                raise RuntimeError("Generated audio file is empty.")
            except Exception as error:
                last_error = error
                if os.path.exists(output_file):
                    os.remove(output_file)
                print(
                    f"TTS attempt {attempt}/{MAX_RETRIES} "
                    f"({v}, rate={r}, pitch={p}) failed: {error}"
                )
                err_name = type(error).__name__
                if "NoAudioReceived" in err_name or "NoAudioReceived" in str(error):
                    break
                if attempt < MAX_RETRIES:
                    await asyncio.sleep(min(2 * attempt, 8))

    raise RuntimeError(str(last_error) if last_error else "All TTS attempts failed.")


def _concat_mp3_chunks(chunk_files, output_file):
    """Merge multiple chunk MP3s into one MP3 cleanly."""
    temp_dir = os.path.dirname(chunk_files[0]) if chunk_files else os.path.dirname(output_file)
    list_path = os.path.join(temp_dir, "tts_chunks.txt")
    with open(list_path, "w", encoding="utf-8") as f:
        for path in chunk_files:
            safe = os.path.abspath(path).replace("\\", "/").replace("'", "'\\''")
            f.write(f"file '{safe}'\n")

    try:
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", list_path,
                    "-c:a", "copy",
                    output_file,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
        except subprocess.CalledProcessError:
            subprocess.run(
                [
                    "ffmpeg", "-y",
                    "-f", "concat",
                    "-safe", "0",
                    "-i", list_path,
                    "-c:a", "libmp3lame",
                    "-q:a", "4",
                    output_file,
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
    finally:
        if os.path.exists(list_path):
            os.remove(list_path)


async def _create_audio_async(text, output_file, segment_number=None, voice=VOICE, rate=TTS_RATE, pitch=TTS_PITCH, volume=TTS_VOLUME):
    """Async Kannada speech MP3 generator with cleaning, chunking, retries, and prosody."""
    audio_dir = os.path.dirname(output_file)
    if audio_dir:
        os.makedirs(audio_dir, exist_ok=True)

    cleaned = clean_tts_text(text)
    if not has_speakable_text(cleaned):
        words_only = " ".join(re.findall(r"[\w\u0C80-\u0CFF]+", str(text or "")))
        cleaned = words_only.strip()

    if not has_speakable_text(cleaned):
        raise ValueError(f"Segment {segment_number or ''} has no speakable text.")

    chunks = split_tts_chunks(cleaned, max_chars=MAX_TTS_CHARS)
    if len(chunks) == 1:
        try:
            await _try_single_tts_async(chunks[0], output_file, voice=voice, rate=rate, pitch=pitch, volume=volume)
            return
        except Exception as single_error:
            smaller_chunks = split_tts_chunks(chunks[0], max_chars=80)
            if len(smaller_chunks) <= 1:
                seg_label = f"segment {segment_number}" if segment_number else "segment"
                raise RuntimeError(
                    f"TTS failed for {seg_label} using {voice}: "
                    f"{single_error}"
                ) from single_error
            chunks = smaller_chunks

    chunk_dir = os.path.join(audio_dir or ".", f"tts_chunks_tmp_{segment_number or int(time.time() * 1000)}")
    os.makedirs(chunk_dir, exist_ok=True)
    chunk_files = []
    try:
        for idx, chunk in enumerate(chunks, start=1):
            chunk_path = os.path.join(chunk_dir, f"chunk_{idx:03d}.mp3")
            await _try_single_tts_async(chunk, chunk_path, voice=voice, rate=rate, pitch=pitch, volume=volume)
            chunk_files.append(chunk_path)
        await asyncio.to_thread(_concat_mp3_chunks, chunk_files, output_file)
    except Exception as error:
        seg_label = f"segment {segment_number}" if segment_number else "segment"
        raise RuntimeError(
            f"TTS failed for {seg_label} using {voice}: {error}"
        ) from error
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)


def create_audio(text, output_file, segment_number=None, voice=VOICE):
    """Synchronous wrapper for creating Kannada speech MP3 for a single segment."""
    asyncio.run(_create_audio_async(text, output_file, segment_number=segment_number, voice=voice))


def get_duration(audio_path):
    """Return duration in seconds for WAV or media files."""
    if audio_path.lower().endswith(".wav"):
        with wave.open(audio_path, "rb") as wf:
            frames = wf.getnframes()
            rate = wf.getframerate()
            return frames / float(rate) if rate else 0.0

    result = subprocess.run(
        [
            "ffprobe", "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            audio_path,
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    return float(result.stdout.strip())


def _load_manifest(manifest_path=MANIFEST_PATH):
    if os.path.isfile(manifest_path):
        try:
            with open(manifest_path, "r", encoding="utf-8") as f:
                return json.load(f)
        except (json.JSONDecodeError, OSError):
            pass
    return {}


def _save_manifest(manifest, manifest_path=MANIFEST_PATH):
    os.makedirs(os.path.dirname(manifest_path) or AUDIO_FOLDER, exist_ok=True)
    tmp = manifest_path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    os.replace(tmp, manifest_path)


def _text_hash(text, voice=VOICE, rate=TTS_RATE, pitch=TTS_PITCH, volume=TTS_VOLUME):
    return hashlib.sha256(f"{voice}|{rate}|{pitch}|{volume}|{text}".encode("utf-8")).hexdigest()


def _voice_for_segment(segment, speaker_voices, voice_override=None):
    """Apply the user's selected Kannada voice consistently to every segment."""
    override = str(voice_override or "").strip().lower()
    if override == "male":
        return MALE_VOICE, 0
    if override == "female":
        return FEMALE_VOICE, 0
    raise ValueError("A valid Kannada voice preference (male or female) is required for dubbing.")


def _prosody_for_segment(segment, base_pitch_offset=0):
    """Derive bounded speaking rate, pitch, and volume to reflect original speaker delivery."""
    emotion = str(segment.get("emotion_hint") or "neutral").strip().lower()
    if emotion == "energetic":
        rate_pct, pitch_delta, vol_pct = 16, 3, 4
    elif emotion == "expressive":
        rate_pct, pitch_delta, vol_pct = 13, 2, 2
    elif emotion == "calm":
        rate_pct, pitch_delta, vol_pct = 8, -2, 0
    else:
        rate_pct, pitch_delta, vol_pct = 12, 0, 0

    rate_ratio = float(segment.get("speech_rate_ratio") or 1.0)
    if rate_ratio >= 1.20:
        rate_pct += 2
    elif rate_ratio <= 0.80:
        rate_pct -= 2

    rate_pct = max(5, min(20, rate_pct))
    total_pitch = max(-8, min(8, int(base_pitch_offset + pitch_delta)))
    rate_str = f"+{rate_pct}%"
    pitch_str = f"{total_pitch:+d}Hz"
    vol_str = f"{vol_pct:+d}%"
    return rate_str, pitch_str, vol_str


async def _generate_segments_concurrently(
    tasks,
    resolved_manifest,
    manifest,
    new_manifest,
    total,
    progress_callback,
    cache_dir,
    cancel_check=None,
):
    semaphore = asyncio.Semaphore(TTS_CONCURRENCY)
    completed = 0
    in_flight = {}
    os.makedirs(cache_dir, exist_ok=True)

    def _abort_if_cancelled():
        if cancel_check and cancel_check():
            raise InterruptedError("Video processing cancelled successfully.")

    async def _synth_for_sig(sig, cleaned, first_output, first_num, voice, rate, pitch, volume):
        _abort_if_cancelled()
        cache_path = os.path.join(cache_dir, f"{sig}.mp3")
        if os.path.isfile(cache_path) and os.path.getsize(cache_path) > 100:
            shutil.copy2(cache_path, first_output)
            return first_output

        async with semaphore:
            _abort_if_cancelled()
            await _create_audio_async(
                cleaned,
                first_output,
                segment_number=first_num,
                voice=voice,
                rate=rate,
                pitch=pitch,
                volume=volume,
            )
            _abort_if_cancelled()
            try:
                tmp_cache = cache_path + ".tmp"
                shutil.copy2(first_output, tmp_cache)
                os.replace(tmp_cache, cache_path)
            except OSError:
                pass
            return first_output

    async def _run_one(number, cleaned, sig, output_file, voice, rate, pitch, volume):
        nonlocal completed
        _abort_if_cancelled()
        key = str(number)
        if sig not in in_flight:
            in_flight[sig] = asyncio.create_task(
                _synth_for_sig(sig, cleaned, output_file, number, voice, rate, pitch, volume)
            )
            source_path = await in_flight[sig]
        else:
            source_path = await in_flight[sig]
            if os.path.abspath(source_path) != os.path.abspath(output_file):
                shutil.copy2(source_path, output_file)

        _abort_if_cancelled()
        new_manifest[key] = sig
        completed += 1
        _save_manifest({**manifest, **new_manifest}, resolved_manifest)
        if progress_callback:
            progress_callback(completed, total, f"Generated Kannada voice {completed}/{total}")

    run_tasks = [
        asyncio.create_task(_run_one(number, cleaned, sig, output_file, voice, rate, pitch, volume))
        for number, cleaned, sig, output_file, voice, rate, pitch, volume in tasks
    ]
    gather_fut = asyncio.gather(*run_tasks)

    if not cancel_check:
        await gather_fut
        return

    while not gather_fut.done():
        if cancel_check():
            for t in list(in_flight.values()) + run_tasks:
                t.cancel()
            await asyncio.gather(*run_tasks, return_exceptions=True)
            raise InterruptedError("Video processing cancelled successfully.")
        await asyncio.sleep(0.15)
    await gather_fut


def generate_audio_for_segments(
    progress_callback=None,
    transcript_path=None,
    audio_folder=None,
    voice_override=None,
    cancel_check=None,
):
    voice_override = str(voice_override or "").strip().lower()
    if voice_override not in {"male", "female"}:
        raise ValueError("A valid Kannada voice preference (male or female) is required for dubbing.")
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")
    resolved_transcript = transcript_path or TRANSCRIPT_PATH
    resolved_audio_folder = audio_folder or AUDIO_FOLDER
    resolved_manifest = os.path.join(resolved_audio_folder, "tts_manifest.json")
    shared_cache_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "kannada_audio", "tts_cache")
    shared_cache_dir = os.path.abspath(shared_cache_dir)

    with open(resolved_transcript, "r", encoding="utf-8") as file:
        transcript = json.load(file)

    segments = transcript["segments"]
    if not segments:
        raise ValueError("No transcript segments found.")

    os.makedirs(resolved_audio_folder, exist_ok=True)
    os.makedirs(shared_cache_dir, exist_ok=True)

    # Clean up extra segment files beyond current segment count.
    for filename in os.listdir(resolved_audio_folder):
        if filename.startswith("segment_") and filename.endswith(".mp3"):
            try:
                num = int(filename[len("segment_"):-len(".mp3")])
                if num > len(segments):
                    os.remove(os.path.join(resolved_audio_folder, filename))
            except ValueError:
                pass

    manifest = _load_manifest(resolved_manifest)
    new_manifest = {}
    speakable_count = 0
    total = len(segments)
    pending_tasks = []
    speaker_voices = {}

    for number, segment in enumerate(segments, start=1):
        output_file = os.path.join(resolved_audio_folder, f"segment_{number}.mp3")
        raw_text = segment.get("kannada_text", "").strip()
        cleaned = clean_tts_text(raw_text)

        if not has_speakable_text(cleaned):
            if os.path.exists(output_file):
                os.remove(output_file)
            if has_speakable_text(raw_text):
                raise ValueError(f"Segment {number} could not be cleaned for TTS: {raw_text!r}")
            print(f"Skipping non-speech punctuation segment {number}/{total}.")
            continue

        speakable_count += 1
        key = str(number)
        voice, base_pitch = _voice_for_segment(segment, speaker_voices, voice_override=voice_override)
        rate, pitch, volume = _prosody_for_segment(segment, base_pitch_offset=base_pitch)
        segment["tts_voice"] = voice
        sig = _text_hash(cleaned, voice, rate=rate, pitch=pitch, volume=volume)
        shared_cached = os.path.join(shared_cache_dir, f"{sig}.mp3")

        if (
            manifest.get(key) == sig
            and os.path.isfile(output_file)
            and os.path.getsize(output_file) > 100
        ):
            new_manifest[key] = sig
            if progress_callback:
                progress_callback(number, total, f"Reusing cached audio {number}/{total}")
            continue

        if os.path.isfile(shared_cached) and os.path.getsize(shared_cached) > 100:
            shutil.copy2(shared_cached, output_file)
            new_manifest[key] = sig
            if progress_callback:
                progress_callback(number, total, f"Reusing cached audio {number}/{total}")
            continue

        pending_tasks.append((number, cleaned, sig, output_file, voice, rate, pitch, volume))

    if speakable_count == 0:
        raise ValueError("No speakable Kannada text was found in the translated segments.")

    if pending_tasks:
        print(f"Generating Kannada audio for {len(pending_tasks)} segment(s) with concurrency={TTS_CONCURRENCY}...")
        if progress_callback:
            progress_callback(0, len(pending_tasks), f"Synthesizing {len(pending_tasks)} Kannada voice segments...")
        asyncio.run(
            _generate_segments_concurrently(
                pending_tasks,
                resolved_manifest,
                manifest,
                new_manifest,
                len(pending_tasks),
                progress_callback,
                shared_cache_dir,
                cancel_check=cancel_check,
            )
        )

    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")

    _save_manifest(new_manifest, resolved_manifest)
    tmp_transcript = resolved_transcript + ".tmp"
    with open(tmp_transcript, "w", encoding="utf-8") as file:
        json.dump(transcript, file, ensure_ascii=False, indent=4)
    os.replace(tmp_transcript, resolved_transcript)
    print("Fresh Kannada audio ready!")


def make_atempo_filter(speed):
    filters = []

    while speed > 2.0:
        filters.append("atempo=2.0")
        speed /= 2.0

    while speed < 0.5:
        filters.append("atempo=0.5")
        speed /= 0.5

    filters.append(f"atempo={speed:.6f}")
    return ",".join(filters)


def _decode_trimmed_wav(mp3_path, wav_path, cancel_check=None, proc_callback=None):
    """Decode TTS MP3 to 24 kHz mono WAV while trimming leading/trailing silence."""
    silence_filter = (
        "silenceremove=start_periods=1:start_threshold=-42dB:"
        "stop_periods=-1:stop_duration=0.05:stop_threshold=-42dB"
    )
    run_cancellable_subprocess(
        [
            "ffmpeg", "-y",
            "-i", mp3_path,
            "-af", silence_filter,
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-c:a", "pcm_s16le",
            wav_path,
        ],
        cancel_check=cancel_check,
        proc_callback=proc_callback,
    )

    if get_duration(wav_path) < 0.08:
        run_cancellable_subprocess(
            [
                "ffmpeg", "-y",
                "-i", mp3_path,
                "-ar", str(SAMPLE_RATE),
                "-ac", "1",
                "-c:a", "pcm_s16le",
                wav_path,
            ],
            cancel_check=cancel_check,
            proc_callback=proc_callback,
        )


def _apply_speed_wav(src_wav, dst_wav, speed, cancel_check=None, proc_callback=None):
    """Apply pitch-preserving atempo to src_wav when speed > 1.01."""
    run_cancellable_subprocess(
        [
            "ffmpeg", "-y",
            "-i", src_wav,
            "-af", make_atempo_filter(speed),
            "-ar", str(SAMPLE_RATE),
            "-ac", "1",
            "-c:a", "pcm_s16le",
            dst_wav,
        ],
        cancel_check=cancel_check,
        proc_callback=proc_callback,
    )


def _write_silence_frames(out_wf, frame_count):
    """Stream zero PCM frames in small chunks so peak RAM stays minimal."""
    chunk_frames = SAMPLE_RATE
    zero_chunk = b"\x00\x00" * chunk_frames
    remaining = max(0, int(frame_count))
    while remaining >= chunk_frames:
        out_wf.writeframes(zero_chunk)
        remaining -= chunk_frames
    if remaining > 0:
        out_wf.writeframes(b"\x00\x00" * remaining)


def _stream_wav_into(out_wf, src_wav_path):
    """Stream PCM frames from src_wav_path into out_wf in small chunks."""
    chunk_frames = 65536
    written = 0
    with wave.open(src_wav_path, "rb") as src:
        while True:
            data = src.readframes(chunk_frames)
            if not data:
                break
            out_wf.writeframes(data)
            written += len(data) // 2
    return written


def combine_audio_segments(
    progress_callback=None,
    transcript_path=None,
    audio_folder=None,
    max_duration=None,
    cancel_check=None,
    proc_callback=None,
):
    """Schedule dubbed segments without overlaps and stream-write kannada_full.wav with low RAM."""
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")
    resolved_transcript = transcript_path or TRANSCRIPT_PATH
    resolved_audio_folder = audio_folder or AUDIO_FOLDER

    with open(resolved_transcript, "r", encoding="utf-8") as file:
        transcript = json.load(file)

    segments = transcript["segments"]
    if not segments:
        raise ValueError("No transcript segments found.")

    temp_folder = os.path.join(resolved_audio_folder, "combine_temp")
    shutil.rmtree(temp_folder, ignore_errors=True)
    os.makedirs(temp_folder, exist_ok=True)

    decode_jobs = []
    prepared = [None] * len(segments)

    for i, segment in enumerate(segments):
        raw_text = segment.get("kannada_text", "").strip()
        cleaned = clean_tts_text(raw_text)
        audio_path = os.path.join(resolved_audio_folder, f"segment_{i + 1}.mp3")

        if not has_speakable_text(cleaned):
            segment.pop("dub_start", None)
            segment.pop("dub_end", None)
            continue

        if not os.path.exists(audio_path):
            raise FileNotFoundError(
                f"Missing generated Kannada audio for segment {i + 1}: {audio_path}"
            )

        trim_wav = os.path.join(temp_folder, f"trim_{i + 1:04d}.wav")
        decode_jobs.append((i, audio_path, trim_wav))

    def _decode_one(job):
        if cancel_check and cancel_check():
            raise InterruptedError("Video processing cancelled successfully.")
        idx, mp3_p, wav_p = job
        _decode_trimmed_wav(mp3_p, wav_p, cancel_check=cancel_check, proc_callback=proc_callback)
        return idx, wav_p, get_duration(wav_p)

    with ThreadPoolExecutor(max_workers=2) as pool:
        for idx, trim_wav, raw_dur in pool.map(_decode_one, decode_jobs):
            prepared[idx] = {
                "index": idx,
                "trim_wav": trim_wav,
                "raw_duration": raw_dur,
            }

    active_indices = [idx for idx, item in enumerate(prepared) if item is not None]
    if not active_indices:
        raise ValueError("No spoken Kannada audio segments were generated.")

    previous_end = 0.0
    total_duration = 0.0
    output_path = os.path.join(resolved_audio_folder, "kannada_full.wav")
    temp_output = output_path + ".tmp"

    try:
        with wave.open(temp_output, "wb") as out_wf:
            out_wf.setnchannels(1)
            out_wf.setsampwidth(2)
            out_wf.setframerate(SAMPLE_RATE)
            written_frames = 0

            for pos, i in enumerate(active_indices):
                if cancel_check and cancel_check():
                    raise InterruptedError("Video processing cancelled successfully.")
                segment = segments[i]
                info = prepared[i]
                raw_duration = info["raw_duration"]

                original_start = max(0.0, float(segment["start"]))

                scheduled_start = max(
                    original_start,
                    previous_end + (MIN_GAP if pos > 0 else 0.0),
                )

                if pos < len(active_indices) - 1:
                    next_seg = segments[active_indices[pos + 1]]
                    next_orig_start = max(original_start + 0.1, float(next_seg["start"]))
                    original_slot = max(0.4, next_orig_start - original_start - MIN_GAP)
                    remaining_slot = next_orig_start - scheduled_start - MIN_GAP

                    if raw_duration <= remaining_slot:
                        speed = 1.0
                    else:
                        current_drift = max(0.0, scheduled_start - original_start)
                        remaining_budget = max(0.0, MAX_DRIFT - current_drift)
                        catchup_floor = original_slot * 0.78
                        base_window = max(catchup_floor, remaining_slot)
                        effective_window = base_window + min(remaining_budget, 0.85)
                        desired_speed = raw_duration / max(0.4, effective_window)
                        speed = max(MIN_SPEED, min(MAX_SPEED, desired_speed))
                else:
                    if max_duration and float(max_duration) > scheduled_start + 0.45:
                        remaining_video = float(max_duration) - scheduled_start - 0.08
                        if raw_duration > remaining_video > 0.4:
                            speed = max(MIN_SPEED, min(MAX_SPEED, raw_duration / remaining_video))
                        else:
                            speed = 1.0
                    else:
                        speed = 1.0

                fit_wav = info["trim_wav"]
                if speed > 1.01:
                    fit_wav = os.path.join(temp_folder, f"fit_{i + 1:04d}.wav")
                    _apply_speed_wav(
                        info["trim_wav"],
                        fit_wav,
                        speed,
                        cancel_check=cancel_check,
                        proc_callback=proc_callback,
                    )
                else:
                    speed = 1.0

                target_start_frame = int(round(scheduled_start * SAMPLE_RATE))
                if target_start_frame > written_frames:
                    _write_silence_frames(out_wf, target_start_frame - written_frames)
                    written_frames = target_start_frame

                actual_start = written_frames / float(SAMPLE_RATE)
                frames_written = _stream_wav_into(out_wf, fit_wav)
                written_frames += frames_written
                actual_end = written_frames / float(SAMPLE_RATE)

                previous_end = actual_end
                total_duration = max(total_duration, actual_end)

                segment["dub_start"] = round(actual_start, 3)
                segment["dub_end"] = round(actual_end, 3)

                if os.path.exists(info["trim_wav"]):
                    os.remove(info["trim_wav"])
                if fit_wav != info["trim_wav"] and os.path.exists(fit_wav):
                    os.remove(fit_wav)

                print(
                    f"Segment {i + 1}: "
                    f"start={actual_start:.2f}s, "
                    f"duration={actual_end - actual_start:.2f}s, "
                    f"speed={speed:.2f}x"
                )
                if progress_callback:
                    progress_callback(
                        pos + 1,
                        len(active_indices),
                        f"Synchronizing audio {pos + 1}/{len(active_indices)}"
                    )

            _write_silence_frames(out_wf, SAMPLE_RATE // 10)

        os.replace(temp_output, output_path)
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)
        shutil.rmtree(temp_folder, ignore_errors=True)

    tmp_transcript = resolved_transcript + ".tmp"
    with open(tmp_transcript, "w", encoding="utf-8") as file:
        json.dump(
            transcript,
            file,
            ensure_ascii=False,
            indent=4,
        )
    os.replace(tmp_transcript, resolved_transcript)

    print("Kannada audio created:", output_path)
    print(f"Final Kannada audio duration: {total_duration:.2f} seconds")

    return output_path


if __name__ == "__main__":
    generate_audio_for_segments()
    combine_audio_segments()
