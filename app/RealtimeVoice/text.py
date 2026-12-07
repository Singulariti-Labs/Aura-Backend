"""Voice-safe normalization and bounded text chunking utilities."""

from __future__ import annotations

import re


_CODE_BLOCK = re.compile(r"(?P<fence>`{3,})[\s\S]*?(?:(?P=fence)`*|\Z)")
_INLINE_CODE = re.compile(r"``(?:[^`\n]|`(?!`))*``|`[^`\n]*`")
_MARKDOWN_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:)[^)]+\)", re.IGNORECASE)
_RAW_URL = re.compile(r"https?://\S+", re.IGNORECASE)
_MARKDOWN_PREFIX = re.compile(r"(?m)^\s{0,3}(?:#{1,6}\s+|[-*+]\s+|\d+[.)]\s+|>\s?)")
_WHITESPACE = re.compile(r"\s+")
_VOICE_OPEN = "<aura_voice_response>"
_VOICE_CLOSE = "</aura_voice_response>"
_TAGS = (_VOICE_OPEN, _VOICE_CLOSE)
_TAG = re.compile("|".join(map(re.escape, _TAGS)))
_MARKER = re.compile(_TAG.pattern + r"|`+")
_MARKER_PREFIXES = {
    tag[:length] for tag in _TAGS for length in range(1, len(tag))
}
_SENTENCE_TOKEN = re.compile(
    _INLINE_CODE.pattern + r"|\[[^\]\n]*\](?:\([^)\n]*\)|(?!\())|(?:https?://|mailto:)\S+"
    r"|(?P<stop>[.!?…]+[\"'”’»)\]]*(?=\s)|[。！？]+[\"'”’»)\]]*)"
    r"|(?P<unfinished>[\[`])",
    re.IGNORECASE,
)
_ABBREVIATION = re.compile(
    r"(?:\b(?:mr|mrs|ms|dr|prof|sr|jr|st|vs|etc|e\.g|i\.e)\.|(?:\b[A-Za-z]\.)+)$",
    re.IGNORECASE,
)
_LIST_NUMBER = re.compile(r"(?:^|\n)[ \t]{0,3}[0-9]+\.$")


def extract_speech_text(text: str, *, max_chars: int) -> str:
    """Return bounded TTS input from the first voice block."""

    text = _CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(lambda match: _TAG.sub(" ", match.group()), text)
    before, opening, after_open = text.partition(_VOICE_OPEN)
    if not opening or _VOICE_CLOSE in before:
        return ""
    value, closing, _ = after_open.partition(_VOICE_CLOSE)
    if not closing or _VOICE_OPEN in value:
        return ""
    return _limit_speech_text(_normalize_speech_text(value), max_chars)


def normalize_tool_speech(text: str, *, max_chars: int) -> str:
    """Clean explicit tool speech without interpreting assistant voice tags."""
    text = _TAG.sub(" ", _CODE_BLOCK.sub(" ", text))
    return _limit_speech_text(_normalize_speech_text(text), max_chars)


def _normalize_speech_text(value: str) -> str:
    value = _MARKDOWN_LINK.sub(r"\1", value)
    value = _RAW_URL.sub("", value)
    value = value.replace("`", "")
    value = _MARKDOWN_PREFIX.sub("", value)
    return _WHITESPACE.sub(" ", value).strip()


def _limit_speech_text(value: str, max_chars: int) -> str:
    if len(value) <= max_chars:
        return value
    return value[:max_chars + 1].rsplit(" ", 1)[0][:max_chars].rstrip()


class StreamingSpeechText:
    """Extract complete sentences from the first voice block of a text stream."""

    def __init__(self, *, max_chars: int) -> None:
        self.closed = False
        self.invalid = False
        self._open = False
        self._code_width = 0
        self._marker_tail = ""
        self._pending = ""
        self._remaining = max_chars
        self._raw_limit = max(max_chars * 2, 4096)
        self._raw_limit_hit = False

    def feed(self, delta: str) -> list[str]:
        if self.closed or self.invalid or not delta:
            return []

        combined = self._marker_tail + delta
        text = combined.rstrip("`")
        # A delimiter may be split into single, double, or fenced backticks.
        self._marker_tail = combined[len(text):][:64]
        start = 0
        for match in _MARKER.finditer(text):
            self._append(text[start:match.start()])
            marker = match.group()
            if marker.startswith("`"):
                self._handle_backticks(marker)
            elif self._code_width:
                self._append(" ")
            else:
                if marker == _VOICE_OPEN and not self._open:
                    self._open = True
                elif marker == _VOICE_CLOSE and self._open:
                    self.closed = True
                    break
                else:
                    self.invalid = True
                    self._pending = ""
                    return []
            start = match.end()

        if not self.closed:
            tail = text[start:]
            for length in range(min(len(tail), len(_VOICE_CLOSE) - 1), 0, -1):
                if tail[-length:] in _MARKER_PREFIXES:
                    self._marker_tail = tail[-length:] + self._marker_tail
                    tail = tail[:-length]
                    break
            self._append(tail)

        return self._take_sentences()

    def _handle_backticks(self, marker: str) -> None:
        width = len(marker)
        if not self._code_width:
            self._append(marker if width < 3 else " ")
            self._code_width = width
        elif width == self._code_width or width > self._code_width >= 3:
            inline = self._code_width < 3
            self._code_width = 0
            self._append(marker if inline else " ")
        else:
            self._append(marker)

    def _append(self, text: str) -> None:
        if self._open and self._code_width < 3 and self._remaining and not self._raw_limit_hit:
            available = self._raw_limit - len(self._pending)
            self._pending += text[:available]
            self._raw_limit_hit = len(text) > available

    def _take_sentences(self) -> list[str]:
        sentences = []
        start = 0
        # Treat the end of a closed block as a delimiter. Otherwise a
        # trailing period could still become part of a number or abbreviation.
        flush_tail = self.closed and not self._raw_limit_hit
        text = self._pending + (" " if flush_tail else "")
        for token in _SENTENCE_TOKEN.finditer(text):
            if token.lastgroup == "unfinished":
                break
            if token.lastgroup != "stop":
                continue
            if token.group() == ".":
                prefix = text[start:token.end()]
                if _ABBREVIATION.search(prefix) or _LIST_NUMBER.search(prefix):
                    continue
            sentences.append(text[start:token.end()])
            start = token.end()
        if flush_tail and start < len(self._pending):
            sentences.append(self._pending[start:])
            start = len(self._pending)
        self._pending = self._pending[start:]

        approved = []
        for sentence in sentences:
            value = _normalize_speech_text(sentence)
            if not value or not self._remaining:
                continue
            bounded = _limit_speech_text(value, self._remaining)
            if bounded:
                approved.append(bounded)
            # Include the space needed when joining segments in the transcript.
            self._remaining = (
                max(self._remaining - len(bounded) - 1, 0) if bounded == value else 0
            )
        return approved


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
