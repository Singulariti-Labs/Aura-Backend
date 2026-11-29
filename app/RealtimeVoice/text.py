"""Voice-safe normalization and bounded text chunking utilities."""

from __future__ import annotations

import re


_CODE_BLOCK = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)")
_RAW_URL = re.compile(r"https?://\S+")
_MARKDOWN_PREFIX = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)")
_WHITESPACE = re.compile(r"\s+")
_VOICE_OPEN = "<aura_voice_response>"
_VOICE_CLOSE = "</aura_voice_response>"


def extract_speech_text(text: str, *, max_chars: int) -> str:
    """Return bounded TTS input from the first voice block."""

    text = _CODE_BLOCK.sub(" ", text)
    before, opening, after_open = text.partition(_VOICE_OPEN)
    if not opening or _VOICE_CLOSE in before:
        return ""
    value, closing, _ = after_open.partition(_VOICE_CLOSE)
    if not closing or _VOICE_OPEN in value:
        return ""
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = _RAW_URL.sub("", value)
    value = value.replace("`", "")
    value = _MARKDOWN_PREFIX.sub("", value)
    value = _WHITESPACE.sub(" ", value).strip()
    if len(value) <= max_chars:
        return value
    return value[:max_chars + 1].rsplit(" ", 1)[0][:max_chars].rstrip()


def chunk_speech_text(text: str, *, target_chars: int) -> list[str]:
    """Split complete text at sentence/word boundaries for responsive TTS."""

    value = text.strip()
    if not value:
        return []

    sentences = re.split(r"(?<=[.!?])\s+", value)
    chunks: list[str] = []
    current = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        candidate = f"{current} {sentence}".strip()
        if current and len(candidate) > target_chars:
            chunks.append(current)
            current = sentence
        else:
            current = candidate

        while len(current) > target_chars * 2:
            split_at = current.rfind(" ", 0, target_chars)
            if split_at < 20:
                split_at = target_chars
            chunks.append(current[:split_at].strip())
            current = current[split_at:].strip()

    if current:
        chunks.append(current)
    return chunks
