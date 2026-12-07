"""Language-aware CPU INT8 speech recognition using Faster-Whisper + IndicConformer ONNX.

- English & auto language identification: Systran/faster-whisper-small (INT8 CTranslate2, MIT)
- Indic languages (hi, te, ta, ml, mr, bn, kn): OpenVoiceOS/ai4bharat-indicconformer-<lang>-onnx
  (INT8 ONNX + Silero VAD, MIT, ~131 MB per language, pure onnxruntime via onnx-asr)

Only one ASR model is held in RAM at a time to stay well within a 7.19 GB RAM laptop.
"""

import gc
import json
import os
import shutil
import subprocess
from threading import Lock
import unicodedata
import wave

import numpy as np

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

from faster_whisper import WhisperModel
from huggingface_hub import snapshot_download
import onnx_asr

MODEL_SIZE = os.environ.get("WHISPER_MODEL_SIZE", "small").strip() or "small"
FALLBACK_MODEL_SIZE = "base"

INDIC_CONFORMER_REPOS = {
    "hi": "OpenVoiceOS/ai4bharat-indicconformer-hi-onnx",
    "te": "OpenVoiceOS/ai4bharat-indicconformer-te-onnx",
    "ta": "OpenVoiceOS/ai4bharat-indicconformer-ta-onnx",
    "ml": "OpenVoiceOS/ai4bharat-indicconformer-ml-onnx",
    "mr": "OpenVoiceOS/ai4bharat-indicconformer-mr-onnx",
    "bn": "OpenVoiceOS/ai4bharat-indicconformer-bn-onnx",
}

_whisper_model = None
_loaded_whisper_size = None
_indic_model = None
_loaded_indic_lang = None
_vad_model = None
model_lock = Lock()

SENTENCE_END_CHARS = (".", "?", "!", "।", "॥", "؟")
CHUNK_THRESHOLD_SECONDS = 600  # 10 minutes
CHUNK_DURATION_SECONDS = 300   # 5-minute chunks for bounded RAM on long videos


# --------------------------------------------------
# MODEL LIFECYCLE (ONE MODEL IN RAM AT A TIME)
# --------------------------------------------------

def _unload_whisper_unlocked():
    global _whisper_model, _loaded_whisper_size
    if _whisper_model is not None:
        _whisper_model = None
        _loaded_whisper_size = None
        gc.collect()


def _unload_indic_unlocked():
    global _indic_model, _loaded_indic_lang
    if _indic_model is not None:
        _indic_model = None
        _loaded_indic_lang = None
        gc.collect()


def unload_model():
    """Release loaded ASR models and VAD from RAM before downstream translation/dubbing."""
    global _vad_model
    with model_lock:
        _unload_whisper_unlocked()
        _unload_indic_unlocked()
        _vad_model = None
    gc.collect()


def get_model(model_size=None):
    """Lazy-load the INT8 CPU Whisper model (offline-first), unloading any Indic model."""
    global _whisper_model, _loaded_whisper_size
    target_size = (model_size or MODEL_SIZE).strip() or "small"

    if _whisper_model is not None and _loaded_whisper_size == target_size:
        return _whisper_model

    _unload_indic_unlocked()
    if _whisper_model is not None and _loaded_whisper_size != target_size:
        _unload_whisper_unlocked()

    cpu_threads = min(4, max(2, os.cpu_count() or 4))
    candidates = [target_size]
    if target_size != FALLBACK_MODEL_SIZE:
        candidates.append(FALLBACK_MODEL_SIZE)

    last_error = None
    for size in candidates:
        for local_only in (True, False):
            try:
                _whisper_model = WhisperModel(
                    size,
                    device="cpu",
                    compute_type="int8",
                    cpu_threads=cpu_threads,
                    local_files_only=local_only,
                )
                _loaded_whisper_size = size
                return _whisper_model
            except Exception as err:
                last_error = err
                continue

    raise RuntimeError(f"Failed to load Whisper model ({target_size}): {last_error}")


def _resolve_indic_model_dir(lang_code):
    """Resolve local INT8 IndicConformer directory, downloading only the 131 MB INT8 files once."""
    repo = INDIC_CONFORMER_REPOS[lang_code]
    patterns = ["config.json", "vocab.txt", "model.int8.onnx"]

    try:
        local_dir = snapshot_download(repo, allow_patterns=patterns, local_files_only=True)
        model_bin = os.path.join(local_dir, "model.int8.onnx")
        if (
            os.path.isfile(model_bin)
            and os.path.getsize(model_bin) > 50_000_000
            and os.path.isfile(os.path.join(local_dir, "config.json"))
            and os.path.isfile(os.path.join(local_dir, "vocab.txt"))
        ):
            return local_dir
    except Exception:
        pass

    local_dir = snapshot_download(repo, allow_patterns=["config.json", "vocab.txt"])
    model_path = os.path.join(local_dir, "model.int8.onnx")
    if not os.path.isfile(model_path) or os.path.getsize(model_path) < 50_000_000:
        url = f"https://huggingface.co/{repo}/resolve/main/model.int8.onnx"
        for attempt in range(4):
            rc = subprocess.call([
                "curl.exe", "-sSL", "--connect-timeout", "30",
                "--speed-limit", "10000", "--speed-time", "20",
                "-C", "-", "-o", model_path, url,
            ])
            if rc == 0 and os.path.isfile(model_path) and os.path.getsize(model_path) > 50_000_000:
                break
        if not os.path.isfile(model_path) or os.path.getsize(model_path) < 50_000_000:
            # Fallback to huggingface_hub if curl failed
            local_dir = snapshot_download(repo, allow_patterns=patterns)
    return local_dir


def _get_vad():
    global _vad_model
    if _vad_model is None:
        _vad_model = onnx_asr.load_vad("silero")
    return _vad_model


def get_indic_model(lang_code):
    """Lazy-load INT8 ONNX IndicConformer + Silero VAD for a specific Indic language."""
    global _indic_model, _loaded_indic_lang
    if _indic_model is not None and _loaded_indic_lang == lang_code:
        return _indic_model, _get_vad()

    _unload_whisper_unlocked()
    if _indic_model is not None and _loaded_indic_lang != lang_code:
        _unload_indic_unlocked()

    local_dir = _resolve_indic_model_dir(lang_code)
    _indic_model = onnx_asr.load_model(
        "nemo-conformer-ctc",
        path=local_dir,
        quantization="int8",
    )
    _loaded_indic_lang = lang_code
    return _indic_model, _get_vad()


# --------------------------------------------------
# TEXT SANITIZATION & SCRIPT / LANGUAGE CHECKS
# --------------------------------------------------

def clean_asr_text(text):
    """Strip invisible format/control characters and normalize whitespace."""
    cleaned = []
    for ch in str(text or ""):
        if unicodedata.category(ch) in ("Cf", "Cc") and ch not in ("\n", "\t", " "):
            continue
        cleaned.append(ch)
    return " ".join("".join(cleaned).split()).strip()


def _has_speakable_chars(text):
    return any(ch.isalnum() for ch in str(text or ""))


def _script_ratios(text):
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return {}

    total = len(letters)
    counts = {
        "latin": 0,
        "devanagari": 0,
        "arabic": 0,
        "kannada": 0,
        "telugu": 0,
        "tamil": 0,
        "malayalam": 0,
        "bengali": 0,
    }
    for c in letters:
        code = ord(c)
        if 0x0900 <= code <= 0x097F:
            counts["devanagari"] += 1
        elif 0x0C80 <= code <= 0x0CFF:
            counts["kannada"] += 1
        elif 0x0C00 <= code <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0B80 <= code <= 0x0BFF:
            counts["tamil"] += 1
        elif 0x0D00 <= code <= 0x0D7F:
            counts["malayalam"] += 1
        elif 0x0980 <= code <= 0x09FF:
            counts["bengali"] += 1
        elif "LATIN" in unicodedata.name(c, ""):
            counts["latin"] += 1
        elif "ARABIC" in unicodedata.name(c, ""):
            counts["arabic"] += 1

    return {k: v / total for k, v in counts.items()}


def _resolve_detected_language(info, segments):
    """Refine Whisper spoken-language output using probabilities and native non-Devanagari scripts."""
    detected = info.language
    lang_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
    probs = dict(getattr(info, "all_language_probs", None) or [])

    all_text = " ".join(
        clean_asr_text(seg.get("text", "") if isinstance(seg, dict) else seg.text)
        for seg in segments
    )
    ratios = _script_ratios(all_text)
    if not ratios:
        return detected

    # Unambiguous unique scripts (one script -> one language) when emitted natively
    if ratios.get("kannada", 0.0) >= 0.45:
        return "kn"
    if ratios.get("telugu", 0.0) >= 0.45:
        return "te"
    if ratios.get("tamil", 0.0) >= 0.45:
        return "ta"
    if ratios.get("malayalam", 0.0) >= 0.45:
        return "ml"
    if ratios.get("bengali", 0.0) >= 0.45:
        return "bn"

    # Never blindly turn Devanagari into Hindi: distinguish Hindi vs Marathi via model probs
    if ratios.get("devanagari", 0.0) >= 0.35:
        if detected == "mr" or probs.get("mr", 0.0) > probs.get("hi", 0.0) + 0.05:
            return "mr"
        if detected in ("ur", "sa", "ne") and probs.get("hi", 0.0) >= 0.10:
            return "hi"
        if detected in ("hi", "mr"):
            return detected

    # Override low-confidence non-English detections when Whisper emits pure Latin English text,
    # EXCEPT when detected == "hi" (Romanized Hindi must not silently become English).
    if detected not in ("en", "hi") and ratios.get("latin", 0.0) >= 0.85 and lang_prob < 0.75:
        return "en"

    return detected


def _should_retry_as_hindi(info):
    """Whisper sometimes labels spoken Hindi as Urdu; check probabilities."""
    if info.language != "ur":
        return False
    probs = dict(getattr(info, "all_language_probs", None) or [])
    hi_prob = probs.get("hi", 0.0)
    ur_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
    return ur_prob < 0.92 and hi_prob >= 0.05


def _avg_logprob(segments):
    vals = [float(getattr(s, "avg_logprob", -99.0)) for s in segments]
    return sum(vals) / len(vals) if vals else -99.0


def _should_compare_english(info, segments):
    """When auto-detection is very low-confidence (<0.45) on a non-English label, check English."""
    if info.language == "en":
        return False
    top_prob = float(getattr(info, "language_probability", 1.0) or 1.0)
    if top_prob >= 0.45:
        return False
    probs = dict(getattr(info, "all_language_probs", None) or [])
    en_prob = probs.get("en", 0.0)
    return en_prob >= 0.12 or _avg_logprob(segments) < -0.95


def _collect_auto_warnings(detected, info):
    """Build helpful warnings when spoken-language auto-detection had low confidence."""
    warnings = []
    prob = float(getattr(info, "language_probability", 1.0) or 1.0)
    probs = dict(getattr(info, "all_language_probs", None) or [])
    if prob < 0.65:
        warnings.append(
            f"Auto-detection confidence for '{detected}' was moderate ({prob:.2f}). "
            "If the output language is incorrect, select the source language manually."
        )
    elif detected == "hi" and prob < 0.88:
        regional = [k for k in ("te", "ml", "bn", "mr", "kn", "ta") if probs.get(k, 0.0) >= 0.03]
        if regional:
            warnings.append(
                f"Detected Hindi ({prob:.2f}) with regional candidates {regional}; "
                "select the source language manually if the audio is not Hindi."
            )
    return warnings


# --------------------------------------------------
# SEGMENT MERGING & QUALITY VALIDATION
# --------------------------------------------------

def merge_segments(raw_segments):
    """Merge fragmented ASR segments into natural sentence-level units."""
    cleaned = []
    for seg in raw_segments:
        start = float(seg["start"] if isinstance(seg, dict) else seg.start)
        end = float(seg["end"] if isinstance(seg, dict) else seg.end)
        raw_text = seg["text"] if isinstance(seg, dict) else seg.text
        text = clean_asr_text(raw_text)
        if not text or not _has_speakable_chars(text) or end <= start:
            continue
        cleaned.append({
            "start": round(start, 3),
            "end": round(end, 3),
            "text": text,
        })

    if not cleaned:
        return []

    merged = [cleaned[0]]
    for curr in cleaned[1:]:
        prev = merged[-1]
        gap = curr["start"] - prev["end"]
        combined_dur = curr["end"] - prev["start"]
        combined_chars = len(prev["text"]) + 1 + len(curr["text"])
        prev_ended = prev["text"].endswith(SENTENCE_END_CHARS)
        is_tiny_tail = (curr["end"] - curr["start"] < 1.1) or (
            len(curr["text"].split()) <= 2
        )

        can_merge = (
            not prev_ended
            and gap <= 0.65
            and (
                (combined_dur <= 7.5 and combined_chars <= 160)
                or (is_tiny_tail and combined_dur <= 9.5)
            )
        )

        if can_merge:
            prev["end"] = max(prev["end"], curr["end"])
            prev["text"] = f"{prev['text']} {curr['text']}".strip()
        else:
            merged.append(curr)

    return merged


def _validate_transcript_quality(segments, lang_code):
    """Reject empty or heavily corrupted ASR output rather than dubbing nonsense."""
    if not segments:
        raise ValueError("No speech was detected in the video.")

    combined = " ".join(s.get("text", "") for s in segments)
    if not _has_speakable_chars(combined):
        raise ValueError("ASR produced no speakable words.")

    bad_chars = combined.count("\ufffd")
    if len(combined) > 0 and (bad_chars / len(combined)) > 0.15:
        raise ValueError(
            f"ASR output for '{lang_code}' appears corrupted ({bad_chars} invalid characters)."
        )


def _get_wav_duration(audio_path):
    try:
        with wave.open(audio_path, "rb") as wf:
            rate = wf.getframerate()
            return wf.getnframes() / float(rate) if rate else 0.0
    except wave.Error:
        return 0.0


SPEAKER_ANALYSIS_VERSION = 2


def _estimate_frame_f0(frame, rate, low_lag, high_lag):
    """Estimate voiced fundamental frequency (Hz) via unbiased normalized autocorrelation."""
    win_size = frame.size
    m = win_size - high_lag
    if m < 64 or high_lag <= low_lag:
        return None
    x0 = frame[:m]
    e0 = float(np.dot(x0, x0))
    if e0 < 1e-8:
        return None

    shifted = np.lib.stride_tricks.sliding_window_view(frame, m)[low_lag:high_lag + 1]
    dots = shifted @ x0
    norms = np.sqrt(e0 * np.sum(shifted * shifted, axis=1) + 1e-12)
    r = dots / norms

    max_r = float(np.max(r))
    if max_r < 0.45:
        return None

    # Prefer the shortest period (first peak) that achieves >= 93% of max correlation
    # so we avoid picking subharmonics (2*T0) while resisting weak 2nd harmonics (T0/2).
    threshold = max(0.45, 0.93 * max_r)
    chosen_idx = int(np.argmax(r))
    for i in range(1, len(r) - 1):
        if r[i] >= threshold and r[i] >= r[i - 1] and r[i] >= r[i + 1]:
            chosen_idx = i
            break

    lag = float(low_lag + chosen_idx)
    if 0 < chosen_idx < len(r) - 1:
        y0, y1, y2 = float(r[chosen_idx - 1]), float(r[chosen_idx]), float(r[chosen_idx + 1])
        denom = 2.0 * (y0 - 2.0 * y1 + y2)
        if abs(denom) > 1e-9:
            lag += max(-0.5, min(0.5, (y0 - y2) / denom))

    f0 = rate / max(lag, 1.0)
    return f0 if 65.0 <= f0 <= 340.0 else None


def _mel_filterbank_edges(n_fft, rate, n_bands=24):
    """Build triangular/bin edges spaced on the Mel scale between 80 Hz and 7600 Hz."""
    def hz_to_mel(hz):
        return 2595.0 * np.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel):
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    low_mel = hz_to_mel(80.0)
    high_mel = hz_to_mel(min(7600.0, rate * 0.48))
    hz_points = mel_to_hz(np.linspace(low_mel, high_mel, n_bands + 2))
    bins = np.floor((n_fft + 1) * hz_points / rate).astype(int)
    return np.clip(bins, 1, n_fft // 2)


def _extract_segment_acoustics(signal, rate, seg_text=""):
    """Extract pitch, MFCC speaker embedding, spectral centroid, energy and speech rate."""
    win_size = max(512, int(rate * 0.050))
    hop = max(160, int(rate * 0.020))
    if signal.size < win_size:
        return None

    frames = np.lib.stride_tricks.sliding_window_view(signal, win_size)[::hop].copy()
    if frames.shape[0] == 0:
        return None

    frames = frames - frames.mean(axis=1, keepdims=True)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    seg_rms = float(np.sqrt(np.mean(signal * signal) + 1e-12))
    voiced_mask = rms >= max(0.008, 0.25 * seg_rms)
    voiced_frames = frames[voiced_mask] if np.any(voiced_mask) else frames

    # Pitch estimation over evenly sampled voiced frames
    low_lag = max(1, int(rate // 340))
    high_lag = min(win_size // 2, int(rate // 65))
    sample_step = max(1, voiced_frames.shape[0] // 28)
    pitches = []
    for frame in voiced_frames[::sample_step]:
        f0 = _estimate_frame_f0(frame, rate, low_lag, high_lag)
        if f0 is not None:
            pitches.append(f0)

    median_f0 = float(np.median(pitches)) if pitches else 0.0
    pitch_iqr = float(np.percentile(pitches, 75) - np.percentile(pitches, 25)) if len(pitches) >= 4 else 0.0

    # Spectral centroid & 12 MFCCs via DCT-II over 24 Mel bands
    n_fft = 1024
    window = np.hanning(win_size).astype(np.float32)
    spectra = np.abs(np.fft.rfft(voiced_frames * window, n=n_fft, axis=1))
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / rate)
    mag_sum = np.sum(spectra, axis=1) + 1e-9
    centroids = (spectra @ freqs) / mag_sum
    median_centroid = float(np.median(centroids)) if centroids.size else 0.0

    edges = _mel_filterbank_edges(n_fft, rate, n_bands=24)
    mel_energies = np.empty((spectra.shape[0], 24), dtype=np.float32)
    for b in range(24):
        lo, hi = int(edges[b]), max(int(edges[b]) + 1, int(edges[b + 2]))
        mel_energies[:, b] = np.log(np.mean(spectra[:, lo:hi] ** 2, axis=1) + 1e-8)

    # DCT-II coefficients c1..c12 (mean-normalized vocal tract timbre, volume-invariant)
    k = np.arange(1, 13)[:, None]
    n = np.arange(24)[None, :] + 0.5
    dct_mat = np.cos(np.pi * k * n / 24.0)
    mfccs = (mel_energies @ dct_mat.T).mean(axis=0)
    mfcc_norm = mfccs / max(float(np.linalg.norm(mfccs)), 1e-6)

    pitch_feat = ((median_f0 - 155.0) / 55.0) if median_f0 > 0 else 0.0
    embedding = np.concatenate([mfcc_norm, np.array([pitch_feat * 0.65], dtype=np.float32)])
    embedding = embedding / max(float(np.linalg.norm(embedding)), 1e-6)

    dur_sec = max(0.1, float(signal.size) / float(rate))
    char_count = sum(1 for ch in str(seg_text or "") if not ch.isspace())
    cps = char_count / dur_sec if char_count else 0.0

    return {
        "embedding": embedding,
        "median_f0": median_f0,
        "pitch_iqr": pitch_iqr,
        "centroid": median_centroid,
        "rms": seg_rms,
        "cps": cps,
        "voiced_count": len(pitches),
    }


def _classify_cluster_gender(median_f0, median_centroid):
    """Classify speaker voice presentation purely from vocal pitch & timbre (language-agnostic)."""
    if not median_f0 or median_f0 <= 0:
        return "unknown"
    if median_f0 < 158.0:
        return "masculine-sounding"
    if median_f0 >= 170.0:
        return "feminine-sounding"
    # Overlap region (158-170 Hz): disambiguate using vocal-tract spectral centroid
    return "masculine-sounding" if (median_centroid and median_centroid < 1200.0) else "feminine-sounding"


def attach_lightweight_speaker_labels(audio_path, segments):
    """Cluster speakers via MFCC+pitch, pool gender consistently per speaker, and capture prosody."""
    if not segments:
        return segments
    try:
        with wave.open(audio_path, "rb") as wf:
            rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())
        audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    except (OSError, wave.Error, ValueError):
        return segments
    if rate <= 0 or not audio.size:
        return segments

    seg_features = []
    prototypes = []
    for idx, segment in enumerate(segments):
        start = max(0, int(float(segment.get("start", 0)) * rate))
        end = min(audio.size, int(float(segment.get("end", 0)) * rate))
        signal = audio[start:end]
        feat = _extract_segment_acoustics(signal, rate, segment.get("text", "")) if signal.size >= int(rate * 0.35) else None
        seg_features.append(feat)
        if feat is None:
            continue

        emb = feat["embedding"]
        f0 = feat["median_f0"]
        if not prototypes:
            speaker_idx = 0
            prototypes.append({"emb": emb.copy(), "count": 1, "f0s": [f0] if f0 else []})
        else:
            best_idx = 0
            best_dist = 999.0
            for p_idx, proto in enumerate(prototypes):
                dist = 1.0 - float(np.dot(emb, proto["emb"]))
                proto_f0 = float(np.median(proto["f0s"])) if proto["f0s"] else 0.0
                # Strongly penalize matching across distinct male vs female pitch ranges
                if f0 > 0 and proto_f0 > 0 and abs(f0 - proto_f0) > 48.0:
                    dist += 0.30
                if dist < best_dist:
                    best_dist = dist
                    best_idx = p_idx

            if best_dist > 0.24 and len(prototypes) < 6:
                speaker_idx = len(prototypes)
                prototypes.append({"emb": emb.copy(), "count": 1, "f0s": [f0] if f0 else []})
            else:
                speaker_idx = best_idx
                proto = prototypes[best_idx]
                c = proto["count"]
                updated = (proto["emb"] * c + emb)
                updated /= max(float(np.linalg.norm(updated)), 1e-6)
                proto["emb"] = updated
                proto["count"] = c + 1
                if f0:
                    proto["f0s"].append(f0)

        segment["speaker_id"] = f"speaker_{speaker_idx + 1}"

    # Assign missing short segments to nearest neighboring speaker
    last_spk = "speaker_1"
    for segment in segments:
        if segment.get("speaker_id"):
            last_spk = segment["speaker_id"]
        else:
            segment["speaker_id"] = last_spk

    # Pool acoustic baselines per speaker so gender stays 100% consistent per speaker
    speaker_stats = {}
    for segment, feat in zip(segments, seg_features):
        spk = segment["speaker_id"]
        bucket = speaker_stats.setdefault(spk, {"f0s": [], "centroids": [], "rms": [], "cps": []})
        if feat:
            if feat["median_f0"] > 0:
                bucket["f0s"].extend([feat["median_f0"]] * max(1, feat["voiced_count"]))
            if feat["centroid"] > 0:
                bucket["centroids"].append(feat["centroid"])
            bucket["rms"].append(feat["rms"])
            if feat["cps"] > 0:
                bucket["cps"].append(feat["cps"])

    speaker_profiles = {}
    for spk, bucket in speaker_stats.items():
        spk_f0 = float(np.median(bucket["f0s"])) if bucket["f0s"] else 0.0
        spk_cent = float(np.median(bucket["centroids"])) if bucket["centroids"] else 0.0
        spk_rms = float(np.median(bucket["rms"])) if bucket["rms"] else 0.05
        spk_cps = float(np.median(bucket["cps"])) if bucket["cps"] else 12.0
        speaker_profiles[spk] = {
            "f0": spk_f0,
            "gender": _classify_cluster_gender(spk_f0, spk_cent),
            "rms": spk_rms,
            "cps": spk_cps,
        }

    for segment, feat in zip(segments, seg_features):
        spk = segment["speaker_id"]
        prof = speaker_profiles[spk]
        segment["speaker_gender"] = prof["gender"]
        seg_f0 = feat["median_f0"] if feat and feat["median_f0"] > 0 else prof["f0"]
        segment["voice_pitch_hz"] = round(seg_f0, 1) if seg_f0 else None
        if feat:
            energy_ratio = feat["rms"] / max(prof["rms"], 1e-4)
            rate_ratio = (feat["cps"] / max(prof["cps"], 1.0)) if feat["cps"] > 0 else 1.0
            pitch_ratio = (seg_f0 / prof["f0"]) if (seg_f0 > 0 and prof["f0"] > 0) else 1.0
            if energy_ratio >= 1.25 and (pitch_ratio >= 1.08 or rate_ratio >= 1.15):
                emotion = "energetic"
            elif energy_ratio <= 0.78 and rate_ratio <= 0.92:
                emotion = "calm"
            elif feat["pitch_iqr"] >= 22.0 or pitch_ratio >= 1.10:
                emotion = "expressive"
            else:
                emotion = "neutral"
            segment["voice_energy_ratio"] = round(float(energy_ratio), 2)
            segment["speech_rate_ratio"] = round(float(rate_ratio), 2)
            segment["emotion_hint"] = emotion
        else:
            segment["voice_energy_ratio"] = 1.0
            segment["speech_rate_ratio"] = 1.0
            segment["emotion_hint"] = "neutral"

    return segments


# --------------------------------------------------
# WHISPER TRANSCRIPTION & LANGUAGE DETECTION
# --------------------------------------------------

def _check_cancelled(cancel_check):
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")


def _consume_segments(gen, cancel_check=None):
    out = []
    for seg in gen:
        _check_cancelled(cancel_check)
        out.append(seg)
    return out


def _transcribe_whisper_single(model, wav_path, language, offset=0.0, cancel_check=None):
    _check_cancelled(cancel_check)
    kwargs = {
        "beam_size": 2,
        "best_of": 2,
        "vad_filter": True,
        "condition_on_previous_text": False,
        "no_speech_threshold": 0.6,
    }
    if language and language != "auto":
        kwargs["language"] = language

    segments_generator, info = model.transcribe(wav_path, **kwargs)
    raw_segments = _consume_segments(segments_generator, cancel_check=cancel_check)

    if not raw_segments:
        _check_cancelled(cancel_check)
        no_vad_kwargs = dict(kwargs, vad_filter=False)
        segments_generator, info = model.transcribe(wav_path, **no_vad_kwargs)
        raw_segments = _consume_segments(segments_generator, cancel_check=cancel_check)

    if (not language or language == "auto") and _should_retry_as_hindi(info):
        _check_cancelled(cancel_check)
        hi_kwargs = dict(kwargs, language="hi")
        hi_gen, hi_info = model.transcribe(wav_path, **hi_kwargs)
        hi_segments = _consume_segments(hi_gen, cancel_check=cancel_check)
        if hi_segments:
            raw_segments = hi_segments
            info = hi_info
    elif (not language or language == "auto") and _should_compare_english(info, raw_segments):
        _check_cancelled(cancel_check)
        en_kwargs = dict(kwargs, language="en")
        en_gen, en_info = model.transcribe(wav_path, **en_kwargs)
        en_segments = _consume_segments(en_gen, cancel_check=cancel_check)
        if en_segments and _avg_logprob(en_segments) > _avg_logprob(raw_segments) + 0.15:
            raw_segments = en_segments
            info = en_info

    detected = (
        language
        if (language and language != "auto")
        else _resolve_detected_language(info, raw_segments)
    )

    items = [
        {
            "start": float(seg.start) + offset,
            "end": float(seg.end) + offset,
            "text": seg.text,
        }
        for seg in raw_segments
    ]
    return detected, items, info


def _transcribe_whisper_in_chunks(model, audio_path, language, progress_callback=None, work_dir="transcripts", cancel_check=None):
    """Stream long WAV audio in 5-minute chunks for bounded RAM."""
    os.makedirs(work_dir, exist_ok=True)
    chunk_dir = os.path.join(work_dir, "chunks_tmp")
    shutil.rmtree(chunk_dir, ignore_errors=True)
    os.makedirs(chunk_dir, exist_ok=True)

    partial_path = os.path.join(work_dir, "transcript_partial.json")
    all_items = []
    chunk_languages = []
    detected_lang = language if (language and language != "auto") else None
    first_info = None

    try:
        with wave.open(audio_path, "rb") as src:
            params = src.getparams()
            sample_rate = params.framerate
            frames_per_chunk = int(CHUNK_DURATION_SECONDS * sample_rate)
            total_chunks = max(1, (params.nframes + frames_per_chunk - 1) // frames_per_chunk)

            for idx in range(total_chunks):
                _check_cancelled(cancel_check)
                frames = src.readframes(frames_per_chunk)
                if not frames:
                    break

                chunk_path = os.path.join(chunk_dir, f"chunk_{idx + 1:04d}.wav")
                with wave.open(chunk_path, "wb") as dst:
                    dst.setparams(params)
                    dst.writeframes(frames)

                offset = idx * CHUNK_DURATION_SECONDS
                if progress_callback:
                    progress_callback(idx, total_chunks, f"Transcribing audio chunk {idx + 1}/{total_chunks}...")

                try:
                    # Probe each chunk independently when auto-detecting so language changes are noticed
                    chunk_lang, chunk_items, info = _transcribe_whisper_single(
                        model, chunk_path, language if (language and language != "auto") else None,
                        offset=offset, cancel_check=cancel_check,
                    )
                    if first_info is None:
                        first_info = info
                    if chunk_items:
                        chunk_languages.append({
                            "chunk": idx + 1,
                            "language": chunk_lang,
                            "probability": round(float(getattr(info, "language_probability", 1.0) or 1.0), 3),
                        })
                        if not detected_lang:
                            detected_lang = chunk_lang
                        all_items.extend(chunk_items)

                    with open(partial_path, "w", encoding="utf-8") as pf:
                        json.dump({"language": detected_lang or "en", "segments": all_items}, pf, ensure_ascii=False)
                finally:
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)
                    gc.collect()

                if progress_callback:
                    progress_callback(idx + 1, total_chunks, f"Transcribed audio chunk {idx + 1}/{total_chunks}")
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)
        if os.path.exists(partial_path):
            os.remove(partial_path)

    return detected_lang or "en", all_items, first_info, chunk_languages


# --------------------------------------------------
# INDICCONFORMER ONNX TRANSCRIPTION (6 NON-KN INDIC LANGS)
# --------------------------------------------------

def _transcribe_indic_single(indic_model, vad_model, wav_path, offset=0.0, cancel_check=None):
    _check_cancelled(cancel_check)
    vad_adapter = indic_model.with_vad(vad_model, max_speech_duration_s=10.0)
    vad_segs = _consume_segments(vad_adapter.recognize(wav_path), cancel_check=cancel_check)

    items = []
    for seg in vad_segs:
        _check_cancelled(cancel_check)
        txt = clean_asr_text(getattr(seg, "text", ""))
        if not txt or not _has_speakable_chars(txt):
            continue
        items.append({
            "start": float(seg.start) + offset,
            "end": float(seg.end) + offset,
            "text": txt,
        })

    if not items:
        _check_cancelled(cancel_check)
        dur = _get_wav_duration(wav_path)
        if dur > 0.1 and dur <= 45.0:
            raw_txt = clean_asr_text(indic_model.recognize(wav_path))
            if raw_txt and _has_speakable_chars(raw_txt):
                items.append({"start": offset, "end": offset + dur, "text": raw_txt})

    return items


def _transcribe_indic_in_chunks(indic_model, vad_model, audio_path, progress_callback=None, work_dir="transcripts", cancel_check=None):
    """Stream long WAV audio in 5-minute chunks for IndicConformer ONNX."""
    os.makedirs(work_dir, exist_ok=True)
    chunk_dir = os.path.join(work_dir, "chunks_tmp")
    shutil.rmtree(chunk_dir, ignore_errors=True)
    os.makedirs(chunk_dir, exist_ok=True)
    all_items = []

    try:
        with wave.open(audio_path, "rb") as src:
            params = src.getparams()
            sample_rate = params.framerate
            frames_per_chunk = int(CHUNK_DURATION_SECONDS * sample_rate)
            total_chunks = max(1, (params.nframes + frames_per_chunk - 1) // frames_per_chunk)

            for idx in range(total_chunks):
                _check_cancelled(cancel_check)
                frames = src.readframes(frames_per_chunk)
                if not frames:
                    break

                chunk_path = os.path.join(chunk_dir, f"chunk_{idx + 1:04d}.wav")
                with wave.open(chunk_path, "wb") as dst:
                    dst.setparams(params)
                    dst.writeframes(frames)

                offset = idx * CHUNK_DURATION_SECONDS
                if progress_callback:
                    progress_callback(idx, total_chunks, f"Transcribing Indic chunk {idx + 1}/{total_chunks}...")

                try:
                    chunk_items = _transcribe_indic_single(
                        indic_model, vad_model, chunk_path, offset=offset, cancel_check=cancel_check
                    )
                    all_items.extend(chunk_items)
                finally:
                    if os.path.exists(chunk_path):
                        os.remove(chunk_path)
                    gc.collect()

                if progress_callback:
                    progress_callback(idx + 1, total_chunks, f"Transcribed Indic chunk {idx + 1}/{total_chunks}")
    finally:
        shutil.rmtree(chunk_dir, ignore_errors=True)

    return all_items


# --------------------------------------------------
# PUBLIC TRANSCRIPTION ENTRYPOINT
# --------------------------------------------------

def transcribe_audio(audio_path, language=None, progress_callback=None, output_path=None, cancel_check=None):
    """Transcribe speech audio using language-aware ASR (Whisper EN / IndicConformer Indic)."""
    _check_cancelled(cancel_check)
    if not os.path.exists(audio_path):
        raise FileNotFoundError("Audio file not found!")

    resolved_output = output_path or os.path.join("transcripts", "transcript.json")
    work_dir = os.path.dirname(resolved_output) or "transcripts"
    audio_size = os.path.getsize(audio_path)
    req_lang = (language or "auto").strip().lower()
    if req_lang == "kn":
        raise ValueError(
            "Kannada is not supported as a source language because Kannada is the fixed target language."
        )

    if os.path.isfile(resolved_output):
        try:
            with open(resolved_output, "r", encoding="utf-8") as f:
                cached = json.load(f)
            if (
                cached.get("audio_size") == audio_size
                and cached.get("requested_language") == req_lang
                and cached.get("segments")
            ):
                if cached.get("speaker_analysis_version") != SPEAKER_ANALYSIS_VERSION:
                    attach_lightweight_speaker_labels(audio_path, cached["segments"])
                    cached["speaker_analysis_version"] = SPEAKER_ANALYSIS_VERSION
                    os.makedirs(work_dir, exist_ok=True)
                    tmp_cached = resolved_output + ".tmp"
                    with open(tmp_cached, "w", encoding="utf-8") as cf:
                        json.dump(cached, cf, ensure_ascii=False, indent=4)
                    os.replace(tmp_cached, resolved_output)
                if progress_callback:
                    progress_callback(1, 1, "Reusing cached transcription...")
                return cached
        except (OSError, json.JSONDecodeError, TypeError):
            pass

    duration = _get_wav_duration(audio_path)
    warnings = []
    chunk_languages = []
    lang_prob = 1.0
    asr_engine = ""

    with model_lock:
        if req_lang != "auto" and req_lang in INDIC_CONFORMER_REPOS:
            # Direct Indic language path: use native-script IndicConformer INT8 ONNX
            if progress_callback:
                progress_callback(0, 1, f"Loading IndicConformer ({req_lang}) speech model...")
            indic_model, vad_model = get_indic_model(req_lang)
            asr_engine = INDIC_CONFORMER_REPOS[req_lang]
            detected_language = req_lang
            if duration > CHUNK_THRESHOLD_SECONDS:
                raw_items = _transcribe_indic_in_chunks(
                    indic_model, vad_model, audio_path,
                    progress_callback=progress_callback, work_dir=work_dir, cancel_check=cancel_check,
                )
            else:
                if progress_callback:
                    progress_callback(0, 1, f"Transcribing {req_lang} speech...")
                raw_items = _transcribe_indic_single(
                    indic_model, vad_model, audio_path, cancel_check=cancel_check,
                )
                if progress_callback:
                    progress_callback(1, 1, "Transcription complete")
        else:
            # English or Auto-detect path via Faster-Whisper INT8
            _check_cancelled(cancel_check)
            if progress_callback:
                progress_callback(0, 1, "Loading speech recognition model...")
            whisper = get_model()
            asr_engine = f"faster-whisper-{_loaded_whisper_size or MODEL_SIZE}"

            if duration > CHUNK_THRESHOLD_SECONDS:
                detected_language, raw_items, first_info, chunk_languages = _transcribe_whisper_in_chunks(
                    whisper, audio_path, None if req_lang == "auto" else req_lang,
                    progress_callback=progress_callback, work_dir=work_dir, cancel_check=cancel_check,
                )
            else:
                if progress_callback:
                    progress_callback(0, 1, "Detecting language and transcribing speech...")
                detected_language, raw_items, first_info = _transcribe_whisper_single(
                    whisper, audio_path, None if req_lang == "auto" else req_lang,
                    cancel_check=cancel_check,
                )

            if first_info is not None:
                lang_prob = float(getattr(first_info, "language_probability", 1.0) or 1.0)
                if req_lang == "auto":
                    warnings.extend(_collect_auto_warnings(detected_language, first_info))
                if len({c["language"] for c in chunk_languages}) > 1:
                    warnings.append(f"Mixed language chunks detected: {chunk_languages}")

            _check_cancelled(cancel_check)
            if detected_language == "kn":
                raise ValueError(
                    "Detected Kannada speech in this video. Kannada-to-Kannada translation is not allowed; please upload a video in English, Hindi, Telugu, Tamil, Malayalam, Marathi, or Bengali."
                )

            # If Auto detected an Indic language supported by IndicConformer, re-transcribe
            # cleanly with IndicConformer INT8 ONNX for native script accuracy.
            if req_lang == "auto" and detected_language in INDIC_CONFORMER_REPOS:
                if progress_callback:
                    progress_callback(0, 1, f"Detected {detected_language}; switching to IndicConformer...")
                indic_model, vad_model = get_indic_model(detected_language)
                asr_engine = INDIC_CONFORMER_REPOS[detected_language]
                if duration > CHUNK_THRESHOLD_SECONDS:
                    indic_items = _transcribe_indic_in_chunks(
                        indic_model, vad_model, audio_path,
                        progress_callback=progress_callback, work_dir=work_dir, cancel_check=cancel_check,
                    )
                else:
                    indic_items = _transcribe_indic_single(
                        indic_model, vad_model, audio_path, cancel_check=cancel_check,
                    )
                if indic_items:
                    raw_items = indic_items
                else:
                    warnings.append("IndicConformer returned empty segments; kept Whisper fallback.")

            if progress_callback:
                progress_callback(1, 1, "Transcription complete")

    _check_cancelled(cancel_check)

    merged_segments = merge_segments(raw_items)
    _validate_transcript_quality(merged_segments, detected_language)
    attach_lightweight_speaker_labels(audio_path, merged_segments)

    transcript = {
        "language": detected_language,
        "language_probability": round(lang_prob, 3),
        "requested_language": req_lang,
        "asr_engine": asr_engine,
        "model_size": _loaded_whisper_size or MODEL_SIZE,
        "speaker_analysis_version": SPEAKER_ANALYSIS_VERSION,
        "audio_size": audio_size,
        "warnings": warnings,
        "chunk_languages": chunk_languages,
        "segments": merged_segments,
    }

    os.makedirs(work_dir, exist_ok=True)
    tmp_output = resolved_output + ".tmp"
    with open(tmp_output, "w", encoding="utf-8") as file:
        json.dump(
            transcript,
            file,
            ensure_ascii=False,
            indent=4,
        )
    os.replace(tmp_output, resolved_output)

    return transcript
