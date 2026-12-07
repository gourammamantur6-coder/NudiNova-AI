"""Kannada UTF-8 SRT and WebVTT subtitle generation synchronized with dubbed audio."""

import os
import re
import textwrap
import unicodedata


_KANNADA_CHARS = re.compile(r"[\u0C80-\u0CFF]")
_PRESERVED_LATIN_NAMES = re.compile(
    r"\b(?:KannadaAI|ChatGPT|Gemini|OpenAI|Google|YouTube|Microsoft|Python|GPT|GMI|AI|AM|PM)\b",
    re.IGNORECASE,
)


def _validate_kannada_subtitle(text, segment_number):
    """Refuse source-language text in a file labelled as Kannada subtitles."""
    remainder = _PRESERVED_LATIN_NAMES.sub("", text)
    remainder = re.sub(r"[\u0C80-\u0CFF\d\W_]+", "", remainder, flags=re.UNICODE)
    if any(ch.isalpha() for ch in remainder):
        raise ValueError(
            f"Subtitle segment {segment_number} has no Kannada script. "
            "The source transcript cannot be used as a Kannada subtitle."
        )


def validate_kannada_srt(srt_text):
    """Check that every SRT cue is Kannada, apart from explicitly preserved names."""
    for cue_number, block in enumerate(re.split(r"\r?\n\s*\r?\n", str(srt_text or "").strip()), start=1):
        lines = block.splitlines()
        cue_text = [
            line.strip() for line in lines
            if line.strip()
            and not line.strip().isdigit()
            and "-->" not in line
        ]
        if cue_text:
            _validate_kannada_subtitle(" ".join(cue_text), cue_number)
    return True


def format_time(seconds):
    """Format seconds as SRT timestamp HH:MM:SS,mmm using integer milliseconds."""
    total_ms = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02}:{minutes:02}:{secs:02},{millis:03}"


def _clean_subtitle_text(text):
    raw = str(text or "")
    cleaned = "".join(
        ch for ch in raw
        if not (unicodedata.category(ch) in ("Cf", "Cc") and ch not in ("\n", "\t", " "))
    )
    cleaned = re.sub(r"\s+([,.?!।॥])", r"\1", cleaned)
    return " ".join(cleaned.split()).strip()


def _split_into_cues(text, start, end, max_chars=36, max_lines=2):
    """Wrap text and split very long segments into balanced timed sub-cues."""
    lines = textwrap.wrap(
        " ".join(str(text).split()),
        width=max_chars,
        break_long_words=False,
        break_on_hyphens=False,
    )
    if not lines:
        return []

    groups = [
        "\n".join(lines[i:i + max_lines])
        for i in range(0, len(lines), max_lines)
    ]
    if len(groups) == 1:
        return [(start, end, groups[0])]

    total_chars = sum(len(g) for g in groups) or 1
    duration = max(0.2, end - start)
    cues = []
    cursor = start
    for idx, group in enumerate(groups):
        if idx == len(groups) - 1:
            cue_end = end
        else:
            portion = duration * (len(group) / total_chars)
            cue_end = min(end, cursor + max(0.4, portion))
        cues.append((cursor, max(cursor + 0.1, cue_end), group))
        cursor = cue_end
    return cues


def generate_subtitles(segments, output_path=None, max_duration=None):
    """Generate UTF-8 SRT subtitles aligned to dubbed Kannada audio timestamps."""
    resolved_output = output_path or os.path.join("subtitles", "kannada_subtitles.srt")
    os.makedirs(os.path.dirname(resolved_output) or ".", exist_ok=True)

    cue_number = 1
    previous_end = 0.0
    temp_output = resolved_output + ".tmp"

    try:
        with open(temp_output, "w", encoding="utf-8") as file:
            for segment_number, segment in enumerate(segments, start=1):
                text = _clean_subtitle_text(segment.get("kannada_text", ""))
                if not text or not any(ch.isalnum() for ch in text):
                    continue
                _validate_kannada_subtitle(text, segment_number)

                raw_start = float(segment.get("dub_start", segment["start"]))
                raw_end = float(segment.get("dub_end", segment["end"]))

                start = max(previous_end, raw_start)
                end = max(start + 0.2, raw_end)

                if max_duration is not None:
                    limit = float(max_duration)
                    if start >= limit - 0.05:
                        continue
                    end = min(end, limit)
                    if end <= start + 0.05:
                        continue

                for cue_start, cue_end, cue_text in _split_into_cues(text, start, end):
                    if max_duration is not None:
                        cue_end = min(cue_end, float(max_duration))
                    if cue_end <= cue_start + 0.02 or not cue_text.strip():
                        continue
                    file.write(f"{cue_number}\n")
                    file.write(f"{format_time(cue_start)} --> {format_time(cue_end)}\n")
                    file.write(f"{cue_text}\n\n")
                    cue_number += 1
                    previous_end = cue_end

        if cue_number == 1:
            raise ValueError("No translated Kannada subtitles were generated.")

        with open(temp_output, "r", encoding="utf-8") as file:
            validate_kannada_srt(file.read())

        os.replace(temp_output, resolved_output)
    finally:
        if os.path.exists(temp_output):
            os.remove(temp_output)

    print("Kannada subtitles generated with natural audio timing!")
    return resolved_output


def srt_to_vtt(srt_text):
    """Convert UTF-8 SRT subtitle content into WebVTT for HTML5 video track display."""
    lines = ["WEBVTT", ""]
    for line in str(srt_text or "").splitlines():
        if "-->" in line:
            lines.append(line.replace(",", "."))
        else:
            lines.append(line)
    return "\n".join(lines) + "\n"
