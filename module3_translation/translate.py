"""Local offline multilingual translation to Kannada using CTranslate2 INT8 NLLB-200.

Model: JustFrederik/nllb-200-distilled-600M-ct2-int8
       (INT8 CTranslate2 quantization of facebook/nllb-200-distilled-600M)
License: CC-BY-NC-4.0 (Non-Commercial; suitable for academic project demonstration,
         not for unrestricted commercial deployment).

Runs 100% locally on CPU with genuine batched inference, zero paid API keys,
zero Google Translate fallback, and offline cache reuse.
"""

import gc
import json
import os
from pathlib import Path
import re
from threading import Lock
import unicodedata

# Ensure huggingface_hub does not stall on Windows xet-bridge transfers
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")

import ctranslate2
from huggingface_hub import snapshot_download
from tokenizers import Tokenizer


# --------------------------------------------------
# LOCAL TRANSLATION MODEL SETTINGS
# --------------------------------------------------

MODEL_REPO = os.environ.get(
    "KANNADAAI_MT_MODEL", "JustFrederik/nllb-200-distilled-600M-ct2-int8"
).strip() or "JustFrederik/nllb-200-distilled-600M-ct2-int8"
MODEL_LICENSE = "CC-BY-NC-4.0"
TARGET_NLLB_CODE = "kan_Knda"
TRANSLATION_PROVIDER = "local_nllb_ct2_int8"
TRANSLATION_VERSION = "nllb-ct2-int8-v6"

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT_PATH = PROJECT_DIR / "transcripts" / "transcript.json"
OUTPUT_PATH = PROJECT_DIR / "translations" / "kannada_transcript.json"
TERMS_PATH = Path(__file__).with_name("terms.json")

BATCH_SIZE = 16
MAX_SOURCE_TOKENS = 200
MAX_DECODING_LENGTH = 256
BEAM_SIZE = 4
REPETITION_PENALTY = 1.05

_MODEL_LOCK = Lock()
_CACHED_TRANSLATOR = None
_CACHED_TOKENIZER = None
_CACHED_MODEL_DIR = None


# --------------------------------------------------
# LANGUAGE SETTINGS (ISO-639 -> NLLB FLORES-200)
# --------------------------------------------------

LANGUAGES = {
    "en": "eng_Latn",
    "hi": "hin_Deva",
    "te": "tel_Telu",
    "ta": "tam_Taml",
    "ml": "mal_Mlym",
    "mr": "mar_Deva",
    "bn": "ben_Beng",
    "kn": "kan_Knda",
    "ur": "urd_Arab",
    "as": "asm_Beng",
    "gu": "guj_Gujr",
    "ks": "kas_Arab",
    "mai": "mai_Deva",
    "mni": "mni_Beng",
    "ne": "npi_Deva",
    "or": "ory_Orya",
    "od": "ory_Orya",
    "pa": "pan_Guru",
    "sa": "san_Deva",
    "sat": "sat_Beng",
    "sd": "snd_Arab",
}

ALIASES = {
    "english": "en", "eng": "en", "eng_latn": "en",
    "assamese": "as", "asm": "as", "asm_beng": "as",
    "bengali": "bn", "bangla": "bn", "ben": "bn", "ben_beng": "bn",
    "gujarati": "gu", "guj": "gu", "guj_gujr": "gu",
    "hindi": "hi", "hin": "hi", "hin_deva": "hi",
    "kannada": "kn", "kan": "kn", "kan_knda": "kn",
    "kashmiri": "ks", "kas": "ks", "kas_arab": "ks",
    "maithili": "mai", "mai_deva": "mai",
    "malayalam": "ml", "mal": "ml", "mal_mlym": "ml",
    "manipuri": "mni", "mni_beng": "mni",
    "marathi": "mr", "mar": "mr", "mar_deva": "mr",
    "nepali": "ne", "npi": "ne", "npi_deva": "ne",
    "odia": "od", "oriya": "od", "ori": "od", "ory": "od", "ory_orya": "od",
    "punjabi": "pa", "pan": "pa", "pan_guru": "pa",
    "sanskrit": "sa", "san": "sa", "san_deva": "sa",
    "santali": "sat", "sat_beng": "sat",
    "sindhi": "sd", "snd": "sd", "snd_arab": "sd",
    "tamil": "ta", "tam": "ta", "tam_taml": "ta",
    "telugu": "te", "tel": "te", "tel_telu": "te",
    "urdu": "ur", "urd": "ur", "urd_arab": "ur",
}


# --------------------------------------------------
# MODEL LIFECYCLE (LOAD ONCE, CACHE, OPTIONAL UNLOAD)
# --------------------------------------------------

def _resolve_model_dir():
    """Return local cached model directory; download once only if absent."""
    try:
        local_dir = snapshot_download(MODEL_REPO, local_files_only=True)
        if os.path.isfile(os.path.join(local_dir, "model.bin")) and os.path.isfile(
            os.path.join(local_dir, "tokenizer.json")
        ):
            return local_dir
    except Exception:
        pass

    return snapshot_download(MODEL_REPO)


def get_translator():
    """Lazy-load and cache CTranslate2 INT8 NLLB translator and tokenizer."""
    global _CACHED_TRANSLATOR, _CACHED_TOKENIZER, _CACHED_MODEL_DIR
    with _MODEL_LOCK:
        if _CACHED_TRANSLATOR is not None and _CACHED_TOKENIZER is not None:
            return _CACHED_TRANSLATOR, _CACHED_TOKENIZER

        model_dir = _resolve_model_dir()
        cpu_threads = min(4, max(2, os.cpu_count() or 4))
        tokenizer = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
        translator = ctranslate2.Translator(
            model_dir,
            device="cpu",
            compute_type="int8",
            intra_threads=cpu_threads,
            inter_threads=1,
        )
        _CACHED_MODEL_DIR = model_dir
        _CACHED_TOKENIZER = tokenizer
        _CACHED_TRANSLATOR = translator
        return _CACHED_TRANSLATOR, _CACHED_TOKENIZER


def unload_model():
    """Release cached translation model from RAM when pipeline moves to next stage."""
    global _CACHED_TRANSLATOR, _CACHED_TOKENIZER, _CACHED_MODEL_DIR
    with _MODEL_LOCK:
        _CACHED_TRANSLATOR = None
        _CACHED_TOKENIZER = None
        _CACHED_MODEL_DIR = None
    gc.collect()


# --------------------------------------------------
# LANGUAGE DETECTION AND NORMALISATION
# --------------------------------------------------

def normalise_language(language):
    if not language:
        raise ValueError("Source language is missing.")

    value = str(language).strip().lower().replace("-", "_")

    if value == "auto":
        return "auto"

    value = ALIASES.get(value, value)
    value = value.split("_")[0]
    return value


def select_model(source):
    """Validate source language and return the local translation model identifier."""
    if source == "auto" or source in LANGUAGES:
        return MODEL_REPO
    raise ValueError(
        f"Unsupported source language: {source!r}. "
        "Supported languages: English, Hindi, Telugu, Tamil, Malayalam, Marathi, Bengali, Kannada."
    )


def _has_arabic_script(text):
    letters = [ch for ch in str(text or "") if ch.isalpha()]
    if not letters:
        return False
    arabic = sum(1 for ch in letters if "ARABIC" in unicodedata.name(ch, ""))
    return (arabic / len(letters)) >= 0.25


def _script_counts(text):
    counts = {
        "latin": 0,
        "devanagari": 0,
        "arabic": 0,
        "kannada": 0,
        "telugu": 0,
        "tamil": 0,
        "malayalam": 0,
        "bengali": 0,
        "total": 0,
    }
    for ch in str(text or ""):
        if not ch.isalpha():
            continue
        counts["total"] += 1
        code = ord(ch)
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
        elif "LATIN" in unicodedata.name(ch, ""):
            counts["latin"] += 1
        elif "ARABIC" in unicodedata.name(ch, ""):
            counts["arabic"] += 1
    return counts


EXPECTED_SCRIPT = {
    "en": "latin",
    "hi": "devanagari",
    "mr": "devanagari",
    "te": "telugu",
    "ta": "tamil",
    "ml": "malayalam",
    "bn": "bengali",
    "kn": "kannada",
    "ur": "arabic",
}


def _validate_source_script_match(segments, source):
    """Fail cleanly if ASR text is in an incompatible non-Latin script for the source language."""
    expected = EXPECTED_SCRIPT.get(source)
    if not expected:
        return

    combined_text = " ".join(str(seg.get("text", "")) for seg in segments)
    counts = _script_counts(combined_text)
    total = counts["total"]
    if total == 0:
        return

    # Hindi may arrive in Perso-Arabic script from fallback Whisper and routes via urd_Arab
    if source == "hi" and (counts["arabic"] / total) >= 0.25:
        return

    if expected == "latin":
        # Reject if an English-labelled transcript actually contains mostly non-Latin Indic/Arabic script
        non_latin = total - counts["latin"]
        if (non_latin / total) >= 0.60 and counts["latin"] < 10:
            raise ValueError(
                "Transcription script mismatch: expected English text, but speech recognition "
                "produced non-Latin script. Please verify the spoken language."
            )
        return

    # For Indic languages: allow embedded English technical terms (latin),
    # but reject if non-Latin characters exist in a DIFFERENT Indic script with zero expected-script chars.
    indic_scripts = ("devanagari", "telugu", "tamil", "malayalam", "bengali", "kannada", "arabic")
    non_latin_total = sum(counts[k] for k in indic_scripts)
    if non_latin_total >= 8 and counts[expected] == 0:
        dominant = max(indic_scripts, key=lambda k: counts[k])
        if (counts[dominant] / non_latin_total) >= 0.50:
            raise ValueError(
                f"Transcription script mismatch: source language '{source}' expects {expected} script, "
                f"but ASR output {dominant} script. Re-run with the matching source language."
            )


def detect_source_from_script(segments, fallback):
    """Refine auto-detected source language from unambiguous scripts without overriding Hindi/Marathi."""
    combined_text = " ".join(str(segment.get("text", "")) for segment in segments)
    counts = _script_counts(combined_text)
    total = counts["total"]
    if total == 0:
        return fallback

    fb = str(fallback or "auto").lower()

    # Only classify Perso-Arabic text as Urdu when fallback itself was auto or ur,
    # so spoken Hindi detected as "hi" is never misreported to the user as Urdu.
    if fb in ("auto", "ur") and (counts["arabic"] / total) >= 0.25:
        return "ur"

    # Strong unambiguous Indic scripts only when fallback itself was auto or ur
    if fb in ("auto", "ur"):
        if (counts["kannada"] / total) >= 0.45:
            return "kn"
        if (counts["telugu"] / total) >= 0.45:
            return "te"
        if (counts["tamil"] / total) >= 0.45:
            return "ta"
        if (counts["malayalam"] / total) >= 0.45:
            return "ml"
        if (counts["bengali"] / total) >= 0.45:
            return "bn"

    # Only override "ur" -> "en" if mostly Latin; never override explicit/confident "hi"
    if fb == "ur" and (counts["latin"] / total) > 0.75:
        return "en"

    return fallback


def contains_kannada(text):
    return any("\u0C80" <= char <= "\u0CFF" for char in str(text or ""))


def is_kannada_translation(text):
    """Accept Kannada text and exact preserved names, but reject untranslated phrases."""
    value = str(text or "")
    terms = {"KannadaAI", "AM", "PM", *_load_terms().values()}
    for term in sorted(terms, key=len, reverse=True):
        value = re.sub(r"(?<!\w)" + re.escape(term) + r"(?!\w)", " ", value, flags=re.IGNORECASE)
    value = re.sub(r"[\u0C80-\u0CFF\d\W_]+", " ", value, flags=re.UNICODE)
    return not any(ch.isalpha() for ch in value)


def requires_kannada_script(source_text):
    """Return true when a chunk contains words that must be translated into Kannada."""
    without_placeholders = re.sub(r"ZXQTERM\d+XZ", " ", str(source_text or ""), flags=re.IGNORECASE)
    without_numbers = re.sub(r"[\d\W_]+", " ", without_placeholders, flags=re.UNICODE)
    return any(ch.isalpha() for ch in without_numbers)


def is_valid_kannada_chunk(source_text, translated_text):
    """Require Kannada script for prose while allowing exact preserved names alone."""
    if requires_kannada_script(source_text):
        return contains_kannada(translated_text) and is_kannada_translation(translated_text)
    return is_kannada_translation(translated_text)


def _has_foreign_indic_script(text):
    """Detect stray non-Kannada Indic characters (e.g. Bengali/Devanagari) in Kannada output."""
    for ch in str(text or ""):
        code = ord(ch)
        if (
            (0x0900 <= code <= 0x0C7F)
            or (0x0D00 <= code <= 0x0D7F)
        ):
            return True
    return False


# --------------------------------------------------
# TEXT PREPARATION & KANNADA POST-PROCESSING
# --------------------------------------------------

def prepare_segment(text):
    raw = str(text or "").strip()
    cleaned = "".join(
        ch for ch in raw
        if not (unicodedata.category(ch) in ("Cf", "Cc") and ch not in ("\n", "\t", " "))
    )
    cleaned = cleaned.replace("\r", " ").replace("\n", " ")
    cleaned = re.sub(r"\bchat\s*gpt\b", "ChatGPT", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\bgemini\b", "Gemini", cleaned, flags=re.IGNORECASE)
    cleaned = " ".join(cleaned.split())
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


# Kannada transliterations of protected English technical names that NLLB occasionally emits
_TERM_TRANSLIT_MAP = {
    "KannadaAI": [r"\u0c95\u0ca8\u0ccd\u0ca8\u0ca1\s*AI", r"\u0c95\u0ca8\u0ccd\u0ca8\u0ca1\s*\u0c8e\u0c90"],
    "ChatGPT": [r"ಚಾಟ್\s*ಜಿಪಿಟಿ", r"ಚಾಟ್ಜಿಪಿಟಿ"],
    "Gemini": [r"ಜೆಮಿನಿ"],
    "OpenAI": [r"ಓಪನ್\s*ಎಐ", r"ಓಪನ್ಎಐ"],
    "YouTube": [r"ಯೂಟ್ಯೂಬ್"],
    "Microsoft": [r"ಮೈಕ್ರೋಸಾಫ್ಟ್"],
    "Google": [r"ಗೂಗಲ್"],
    "Python": [r"ಪೈಥಾನ್"],
    "AI": [r"(?<![\u0C80-\u0CFF])ಎಐ(?![\u0C80-\u0CFF])", r"(?<![\u0C80-\u0CFF])ಎ\.ಐ\.(?![\u0C80-\u0CFF])"],
}


def clean_kannada_text(text):
    """Polish translated Kannada so TTS reads it naturally and repair stray cross-script marks."""
    raw = str(text or "").strip()
    cleaned = "".join(
        ch for ch in raw
        if not (unicodedata.category(ch) in ("Cf", "Cc") and ch not in ("\n", "\t", " "))
    )
    # Repair rare NLLB cross-script vocalic-R leakage (e.g., Bengali '\u09c3' after Kannada consonant -> '\u0cc3')
    cleaned = re.sub(r"([\u0C80-\u0CFF])\u09c3", r"\1" + "\u0cc3", cleaned)
    cleaned = re.sub(r"([\u0C80-\u0CFF])\u0943", r"\1" + "\u0cc3", cleaned)
    cleaned = re.sub(r"([A-Za-z0-9]+)-([\u0C80-\u0CFF]+)", r"\1 \2", cleaned)
    # Natural Kannada greeting & verb completion when NLLB omits copula on short questions
    cleaned = re.sub(r"ಗುಡ್\s*ಮಾರ್ನಿಂಗ್", "ಶುಭೋದಯ", cleaned)
    cleaned = re.sub(r"(ನೀವು(?:\s+ಇಂದು)?)\s+ಹೇಗೆ\?", r"\1 ಹೇಗಿದ್ದೀರಿ?", cleaned)
    cleaned = re.sub(r"(ಇಂದು\s+ನೀವು)\s+ಹೇಗೆ\?", r"\1 ಹೇಗಿದ್ದೀರಿ?", cleaned)
    cleaned = re.sub(r"\s+([,.?!।॥])", r"\1", cleaned)
    cleaned = " ".join(cleaned.split())
    if not any(ch.isalnum() for ch in cleaned):
        return ""
    return cleaned


def _restore_known_terms_from_source(source_text, kannada_text):
    """Ensure protected technical brand names present in source keep standard Latin spelling."""
    terms = _load_terms()
    if not terms:
        return kannada_text

    out = kannada_text
    for term, canonical in terms.items():
        if re.search(r"(?<!\w)" + re.escape(term) + r"(?!\w)", source_text, flags=re.IGNORECASE):
            for pat in _TERM_TRANSLIT_MAP.get(canonical, []):
                out = re.sub(pat, canonical, out)
    return out


# --------------------------------------------------
# SAVE TRANSLATION PROGRESS
# --------------------------------------------------

def save_progress(data, output_path=OUTPUT_PATH):
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    temp_path = output_path.with_suffix(".tmp")
    with open(temp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    os.replace(temp_path, output_path)


# --------------------------------------------------
# IMPORTANT TERMS PROTECTION
# --------------------------------------------------

def _load_terms():
    if not TERMS_PATH.is_file():
        return {}
    try:
        with open(TERMS_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _to_ascii_digits(text):
    """Normalize Indic/Unicode decimal numerals (e.g. Bengali ২০২৬) into ASCII digits."""
    out = []
    for ch in str(text or ""):
        if ch.isdigit() and not ("0" <= ch <= "9"):
            try:
                out.append(str(unicodedata.digit(ch)))
                continue
            except (TypeError, ValueError):
                pass
        out.append(ch)
    return "".join(out)


def protect_terms(text):
    terms = _load_terms()
    replacements = {}
    for index, (term, preserved) in enumerate(
        sorted(terms.items(), key=lambda item: len(item[0]), reverse=True)
    ):
        token = f"ZXQTERM{index}XZ"
        pattern = re.compile(r"(?<!\w)" + re.escape(term) + r"(?!\w)", re.IGNORECASE)
        text, count = pattern.subn(lambda _match: token, text)
        if count:
            replacements[token] = preserved

    # Keep numeric facts verbatim through NLLB tokenization/decoding without collisions
    # or foreign Indic numeral characters leaking into Kannada output.
    numeric_pattern = re.compile(
        r"(?<!\w)(?:"
        r"\d{4}[-/.]\d{1,2}[-/.]\d{1,2}|"
        r"\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}|"
        r"\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AaPp][Mm])?|"
        r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|"
        r"\d+(?:\.\d+)?"
        r")(?!\w)"
    )
    next_id = len(terms)
    for match in list(numeric_pattern.finditer(text))[::-1]:
        token = f"ZXQTERM{next_id}XZ"
        next_id += 1
        replacements[token] = _to_ascii_digits(match.group(0))
        text = text[:match.start()] + token + text[match.end():]

    return text, replacements


def restore_terms(text, replacements):
    for token, original in replacements.items():
        text = re.sub(
            re.escape(token),
            lambda _match, orig=original: orig,
            text,
            flags=re.IGNORECASE,
        )
    return text


# --------------------------------------------------
# LOCAL BATCHED TRANSLATION (CTRANSLATE2 INT8)
# --------------------------------------------------

def _resolve_segment_nllb_source(text, source):
    """Pick exact NLLB FLORES-200 source code for a segment."""
    if source == "auto":
        counts = _script_counts(text)
        total = max(1, counts["total"])
        if (counts["arabic"] / total) >= 0.25:
            return "urd_Arab"
        if (counts["kannada"] / total) >= 0.40:
            return "kan_Knda"
        if (counts["telugu"] / total) >= 0.40:
            return "tel_Telu"
        if (counts["tamil"] / total) >= 0.40:
            return "tam_Taml"
        if (counts["malayalam"] / total) >= 0.40:
            return "mal_Mlym"
        if (counts["bengali"] / total) >= 0.40:
            return "ben_Beng"
        if (counts["devanagari"] / total) >= 0.40:
            return "hin_Deva"
        return "eng_Latn"

    # Hindi speech decoded in Perso-Arabic script by Whisper is routed via urd_Arab internally
    # while preserving "hi" as the transcript's detected source language.
    if source == "hi" and _has_arabic_script(text):
        return "urd_Arab"

    if source not in LANGUAGES:
        raise ValueError(f"Unsupported source language for local NLLB translation: {source!r}")
    return LANGUAGES[source]


def _split_long_text(text, tokenizer, max_tokens=MAX_SOURCE_TOKENS):
    """Split multi-sentence or extra-long segments at sentence boundaries for accurate MT."""
    sentences = [s.strip() for s in re.split(r"(?<=[.?!।॥])\s+", text.strip()) if s.strip()]
    if not sentences:
        return [text]

    chunks = []
    for sent in sentences:
        if len(tokenizer.encode(sent, add_special_tokens=False).tokens) <= max_tokens:
            chunks.append(sent)
            continue

        parts = re.split(r"(?<=[,;:])\s+", sent)
        current = ""
        for part in parts:
            part = part.strip()
            if not part:
                continue
            candidate = f"{current} {part}".strip() if current else part
            if len(tokenizer.encode(candidate, add_special_tokens=False).tokens) <= max_tokens:
                current = candidate
            else:
                if current:
                    chunks.append(current)
                if len(tokenizer.encode(part, add_special_tokens=False).tokens) <= max_tokens:
                    current = part
                else:
                    words = part.split()
                    sub = ""
                    for w in words:
                        cand_w = f"{sub} {w}".strip() if sub else w
                        if len(tokenizer.encode(cand_w, add_special_tokens=False).tokens) <= max_tokens:
                            sub = cand_w
                        else:
                            if sub:
                                chunks.append(sub)
                            sub = w
                    current = sub
        if current:
            chunks.append(current)
    return chunks or [text]


def _decode_nllb_tokens(tokenizer, out_tokens):
    if out_tokens and out_tokens[0] == TARGET_NLLB_CODE:
        out_tokens = out_tokens[1:]
    out_ids = []
    for tok in out_tokens:
        tid = tokenizer.token_to_id(tok)
        if tid is not None:
            out_ids.append(tid)
    return tokenizer.decode(out_ids, skip_special_tokens=True).strip()


def _check_cancelled(cancel_check):
    if cancel_check and cancel_check():
        raise InterruptedError("Video processing cancelled successfully.")


def _run_ct2_batch(translator, tokenizer, items, beam_size=BEAM_SIZE, cancel_check=None):
    """Run true batched CTranslate2 INT8 inference on (nllb_src, text) items."""
    _check_cancelled(cancel_check)
    if not items:
        return []

    batch_tokens = []
    for nllb_src, text in items:
        _check_cancelled(cancel_check)
        enc = tokenizer.encode(text, add_special_tokens=False)
        toks = enc.tokens[:MAX_SOURCE_TOKENS]
        batch_tokens.append([nllb_src] + toks + ["</s>"])

    results = translator.translate_batch(
        batch_tokens,
        target_prefix=[[TARGET_NLLB_CODE]] * len(batch_tokens),
        beam_size=beam_size,
        max_decoding_length=MAX_DECODING_LENGTH,
        repetition_penalty=REPETITION_PENALTY,
        batch_type="examples",
    )
    _check_cancelled(cancel_check)
    return [_decode_nllb_tokens(tokenizer, res.hypotheses[0]) for res in results]


def translate_batch(texts, source, model=None, cancel_check=None):
    """Translate a list of texts to Kannada using true batched local NLLB inference."""
    _check_cancelled(cancel_check)
    if not texts:
        return []

    translator, tokenizer = get_translator()
    _check_cancelled(cancel_check)

    # Split multi-sentence segments cleanly at sentence boundaries without fragile BPE placeholders
    chunk_records = []
    per_text_chunks = []

    chunk_term_maps = []
    for text in texts:
        nllb_src = _resolve_segment_nllb_source(text, source)
        if nllb_src == TARGET_NLLB_CODE and is_kannada_translation(text):
            per_text_chunks.append([(None, clean_kannada_text(text), text)])
            continue
        if nllb_src == TARGET_NLLB_CODE and not contains_kannada(text):
            nllb_src = "eng_Latn"

        protected_text, replacements = protect_terms(text)
        sub_parts = _split_long_text(protected_text, tokenizer)
        refs = []
        for part in sub_parts:
            chunk_records.append((nllb_src, part))
            chunk_term_maps.append(replacements)
            refs.append((len(chunk_records) - 1, None, text))
        per_text_chunks.append(refs)

    # Deduplicate identical (nllb_src, text) requests in one batch
    unique_keys = {}
    unique_items = []
    for nllb_src, part in chunk_records:
        key = (nllb_src, part)
        if key not in unique_keys:
            unique_keys[key] = len(unique_items)
            unique_items.append(key)

    translated_unique = _run_ct2_batch(
        translator, tokenizer, unique_items, beam_size=BEAM_SIZE, cancel_check=cancel_check
    )

    # Check for missing Kannada or off-script glyphs and retry if needed
    restored_chunks = []
    retry_indices = []
    retry_items = []
    for rec_idx, (nllb_src, part) in enumerate(chunk_records):
        uid = unique_keys[(nllb_src, part)]
        replacements = chunk_term_maps[rec_idx]
        translated = translated_unique[uid]
        # Some model versions may translate or split an opaque placeholder. Retry
        # that chunk from its original text so no placeholder can leak to the UI.
        expected_tokens = [token for token in replacements if token in part]
        placeholder_residue = re.sub(r"ZXQTERM\d+XZ", "", translated, flags=re.IGNORECASE)
        if "ZXQTERM" in placeholder_residue.upper() or any(
            token.upper() not in translated.upper() for token in expected_tokens
        ):
            original_part = restore_terms(part, replacements)
            translated = _run_ct2_batch(
                translator, tokenizer, [(nllb_src, original_part)],
                beam_size=BEAM_SIZE, cancel_check=cancel_check,
            )[0]
        raw_kn = restore_terms(clean_kannada_text(translated), replacements)
        raw_kn = _restore_known_terms_from_source(restore_terms(part, replacements), raw_kn)
        needs_retry = (
            _has_foreign_indic_script(raw_kn)
            or not is_valid_kannada_chunk(part, raw_kn)
        )
        if needs_retry:
            retry_indices.append(rec_idx)
            retry_items.append((nllb_src, restore_terms(part, replacements)))
        restored_chunks.append(raw_kn)

    if retry_items:
        retried = _run_ct2_batch(
            translator, tokenizer, retry_items, beam_size=5, cancel_check=cancel_check
        )
        for rec_idx, raw_kn in zip(retry_indices, retried):
            nllb_src, part = chunk_records[rec_idx]
            replacements = chunk_term_maps[rec_idx]
            expected_tokens = [token for token in replacements if token in part]
            placeholder_residue = re.sub(r"ZXQTERM\d+XZ", "", raw_kn, flags=re.IGNORECASE)
            if "ZXQTERM" in placeholder_residue.upper() or any(
                token.upper() not in raw_kn.upper() for token in expected_tokens
            ):
                original_part = restore_terms(part, replacements)
                raw_kn = _run_ct2_batch(
                    translator, tokenizer, [(nllb_src, original_part)],
                    beam_size=5, cancel_check=cancel_check,
                )[0]
            cleaned_retry = restore_terms(clean_kannada_text(raw_kn), replacements)
            cleaned_retry = _restore_known_terms_from_source(
                restore_terms(part, replacements), cleaned_retry
            )
            if cleaned_retry and is_valid_kannada_chunk(part, cleaned_retry) and not _has_foreign_indic_script(cleaned_retry):
                restored_chunks[rec_idx] = cleaned_retry
            elif requires_kannada_script(part):
                raise RuntimeError(
                    f"Translation chunk {rec_idx + 1} did not produce Kannada script. "
                    "The source transcript was kept separate and was not used as a translation."
                )

    # Reassemble segments
    outputs = []
    for refs in per_text_chunks:
        if refs and refs[0][0] is None:
            outputs.append(refs[0][1])
            continue
        combined = " ".join(restored_chunks[r[0]] for r in refs if restored_chunks[r[0]])
        cleaned = clean_kannada_text(combined)
        if not cleaned:
            raise RuntimeError("Local translation returned an empty Kannada result.")
        if any(requires_kannada_script(chunk_records[r[0]][1]) for r in refs if r[0] is not None) and not is_valid_kannada_chunk(
            " ".join(chunk_records[r[0]][1] for r in refs if r[0] is not None), cleaned
        ):
            raise RuntimeError(
                "Local translation did not produce Kannada script. "
                "Refusing to display or dub source text as a Kannada translation."
            )
        if source == "ur" and not contains_kannada(cleaned):
            raise RuntimeError(
                "Urdu translation did not produce Kannada text. Stopping before dubbing."
            )
        outputs.append(cleaned)

    return outputs


# --------------------------------------------------
# MAIN TRANSLATION FUNCTION
# --------------------------------------------------

def translate_segments(
    source_language=None,
    progress_callback=None,
    allow_script_override=True,
    input_path=None,
    output_path=None,
    cancel_check=None,
    reject_kannada_source=False,
):
    _check_cancelled(cancel_check)
    resolved_input = Path(input_path) if input_path else INPUT_PATH
    resolved_output = Path(output_path) if output_path else OUTPUT_PATH

    if not resolved_input.exists():
        raise FileNotFoundError(f"Transcript not found: {resolved_input}")

    with open(resolved_input, "r", encoding="utf-8") as f:
        transcript = json.load(f)

    original_segments = transcript.get("segments", [])
    if not original_segments:
        raise ValueError("Transcript contains no segments.")

    detected = (
        source_language
        or transcript.get("language")
        or transcript.get("source_language")
    )

    if allow_script_override:
        detected = detect_source_from_script(original_segments, detected)

    source = normalise_language(detected)
    if reject_kannada_source and source == "kn":
        raise ValueError(
            "Kannada is not supported as a source language because Kannada is the fixed target output language."
        )
    _validate_source_script_match(original_segments, source)
    model = select_model(source)

    print("Source language:", source)
    print("Translation provider:", TRANSLATION_PROVIDER)
    print("Translation model:", model, f"({MODEL_LICENSE})")
    print("Target language: Kannada")
    print("Total segments:", len(original_segments))

    output = {
        "source_language": source,
        "target_language": "kn",
        "translation_provider": TRANSLATION_PROVIDER,
        "translation_model": model,
        "translation_license": MODEL_LICENSE,
        "translation_version": TRANSLATION_VERSION,
        "warnings": list(transcript.get("warnings") or []),
        "segments": [],
    }

    # Check cached matching translations
    if resolved_output.exists():
        try:
            with open(resolved_output, "r", encoding="utf-8") as f:
                previous = json.load(f)

            old_segments = previous.get("segments", [])
            same_transcript = (
                len(old_segments) == len(original_segments)
                and all(
                    old.get("original_text", "") == current.get("text", "")
                    and float(old.get("start", -1)) == float(current.get("start", -2))
                    and float(old.get("end", -1)) == float(current.get("end", -2))
                    and "ZXQTERM" not in old.get("kannada_text", "").upper()
                    and is_kannada_translation(old.get("kannada_text", ""))
                    for old, current in zip(old_segments, original_segments)
                )
            )

            if (
                previous.get("translation_version") == TRANSLATION_VERSION
                and previous.get("source_language") == source
                and previous.get("translation_model") == model
                and same_transcript
            ):
                output["segments"] = [dict(old) for old in old_segments]
                if source == "ur":
                    for item in output["segments"]:
                        if not contains_kannada(item.get("kannada_text", "")):
                            item["kannada_text"] = ""
                print("Previous matching translations checked.")
        except (json.JSONDecodeError, OSError, TypeError, ValueError):
            print("Previous output could not be reused.")

    if not output["segments"]:
        for segment in original_segments:
            item = dict(segment)
            item["original_text"] = segment.get("text", "")
            item["source_language"] = source
            item["kannada_text"] = ""
            output["segments"].append(item)

    if source == "kn":
        non_kn_indexes = []
        non_kn_texts = []
        for i, segment in enumerate(original_segments):
            raw_txt = prepare_segment(segment.get("text", ""))
            if not raw_txt:
                continue
            if is_kannada_translation(raw_txt):
                output["segments"][i]["kannada_text"] = clean_kannada_text(raw_txt)
            else:
                non_kn_indexes.append(i)
                non_kn_texts.append(raw_txt)
        if non_kn_texts:
            translated = translate_batch(non_kn_texts, "auto", model)
            for idx, kn_txt in zip(non_kn_indexes, translated):
                output["segments"][idx]["kannada_text"] = kn_txt
        save_progress(output, resolved_output)
        if progress_callback:
            progress_callback(1, 1, "Source is already Kannada.")
        print("Source is already Kannada.")
        return output

    pending = [
        i for i, item in enumerate(output["segments"])
        if not item.get("kannada_text", "").strip()
        and prepare_segment(original_segments[i].get("text", ""))
    ]

    print("Already translated:", len(original_segments) - len(pending))
    print("Remaining:", len(pending))

    if not pending:
        save_progress(output, resolved_output)
        if progress_callback:
            progress_callback(1, 1, "Reused cached Kannada translations.")
        return output

    # Pre-warm local model once before batch loop
    if progress_callback:
        progress_callback(0, max(1, len(pending)), "Loading local Kannada translation model...")
    get_translator()

    for start in range(0, len(pending), BATCH_SIZE):
        _check_cancelled(cancel_check)
        indexes = pending[start:start + BATCH_SIZE]
        texts = [
            prepare_segment(original_segments[i].get("text", ""))
            for i in indexes
        ]
        valid = [(i, text) for i, text in zip(indexes, texts) if text]
        if not valid:
            continue

        valid_indexes, valid_texts = zip(*valid)
        results = translate_batch(list(valid_texts), source, model, cancel_check=cancel_check)
        _check_cancelled(cancel_check)

        for i, result in zip(valid_indexes, results):
            output["segments"][i]["kannada_text"] = result

        save_progress(output, resolved_output)

        done_count = min(start + BATCH_SIZE, len(pending))
        print(f"Translation progress: {done_count}/{len(pending)}")
        if progress_callback:
            progress_callback(
                done_count,
                max(1, len(pending)),
                f"Translating batch {done_count}/{len(pending)} locally...",
            )

    print("Kannada translation completed!")
    print("Saved to:", resolved_output)
    return output
