"""Voice-safe normalization and bounded text chunking utilities."""

from __future__ import annotations

import re


_CODE_BLOCK = re.compile(r"```[\s\S]*?```", re.MULTILINE)
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)")
_RAW_URL = re.compile(r"https?://\S+")
_MARKDOWN_PREFIX = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)")
_WHITESPACE = re.compile(r"\s+")


def normalize_speech_text(text: str, *, max_chars: int) -> str:
    """Convert rendered Markdown into bounded, natural TTS input.

    Code blocks and raw URLs stay visible in the normal Aura response but are
    omitted from speech, preventing extremely long or unsafe character-by-
    character audio. No model is called and the source text is never modified.
    """

    value = str(text or "").strip()
    if not value:
        return ""
    value = _CODE_BLOCK.sub(" Code is available in the chat. ", value)
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = _RAW_URL.sub("a link", value)
    value = value.replace("`", "")
    value = _MARKDOWN_PREFIX.sub("", value)
    value = _WHITESPACE.sub(" ", value).strip()
    if len(value) <= max_chars:
        return value
    shortened = value[:max_chars].rsplit(" ", 1)[0].rstrip(" ,;:")
    return f"{shortened}. The remaining details are available in the chat."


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
