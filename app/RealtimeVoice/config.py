"""Validated environment configuration for Aura realtime voice output."""

from __future__ import annotations

from dataclasses import dataclass
import os
import re
from urllib.parse import urlparse


_PCM_SAMPLE_RATES = {
    "pcm_16000": 16000,
    "pcm_22050": 22050,
    "pcm_24000": 24000,
    "pcm_44100": 44100,
}
_IDENTIFIER_PATTERN = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_SUPPORTED_DIALOGUE_MODELS = {"eleven_v4", "eleven_v4_turbo"}


class RealtimeVoiceConfigurationError(ValueError):
    """Raised when realtime voice is enabled with unsafe or invalid settings."""


def _env_bool(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().casefold() in {"1", "true", "yes", "on"}


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw = os.getenv(name)
    try:
        value = default if raw is None else int(raw)
    except ValueError as exc:
        raise RealtimeVoiceConfigurationError(f"{name} must be an integer") from exc
    if not minimum <= value <= maximum:
        raise RealtimeVoiceConfigurationError(
            f"{name} must be between {minimum} and {maximum}"
        )
    return value


def _env_float(name: str, default: float, minimum: float, maximum: float) -> float:
    raw = os.getenv(name)
    try:
        value = default if raw is None else float(raw)
    except ValueError as exc:
        raise RealtimeVoiceConfigurationError(f"{name} must be numeric") from exc
    if not minimum <= value <= maximum:
        raise RealtimeVoiceConfigurationError(
            f"{name} must be between {minimum} and {maximum}"
        )
    return value


def _validate_endpoint(
    value: str,
    *,
    expected_scheme: str,
    allow_custom: bool,
) -> str:
    candidate = value.strip().rstrip("/")
    parsed = urlparse(candidate)
    if parsed.scheme != expected_scheme or not parsed.hostname:
        raise RealtimeVoiceConfigurationError(
            f"Realtime voice endpoint must use {expected_scheme}"
        )
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise RealtimeVoiceConfigurationError(
            "Realtime voice endpoints cannot contain credentials, query, or fragment"
        )
    if not allow_custom and parsed.hostname.casefold() != "api.elevenlabs.io":
        raise RealtimeVoiceConfigurationError(
            "Custom realtime voice endpoints require "
            "REALTIME_VOICE_ALLOW_CUSTOM_ENDPOINTS=true"
        )
    if not allow_custom and parsed.path not in {"", "/"}:
        raise RealtimeVoiceConfigurationError(
            "Official realtime voice endpoints cannot contain a custom path"
        )
    return candidate


@dataclass(frozen=True, slots=True)
class RealtimeVoiceSettings:
    """Runtime settings for the server-side ElevenLabs audio stream."""

    enabled: bool
    elevenlabs_api_key: str
    voice_name: str
    voice_id: str | None
    tts_model: str
    output_format: str
    sample_rate_hz: int
    channels: int
    api_base: str
    websocket_base: str
    queue_size: int
    max_text_chars: int
    text_chunk_chars: int
    open_timeout_seconds: float
    generation_timeout_seconds: float
    max_websocket_message_bytes: int
    opening_fallback: str

    @classmethod
    def from_env(cls) -> "RealtimeVoiceSettings":
        """Load and validate settings without exposing credentials to clients."""

        enabled = _env_bool("REALTIME_VOICE_ENABLED", False)
        api_key = os.getenv("ELEVENLABS_API_KEY", "").strip()
        if enabled and not api_key:
            raise RealtimeVoiceConfigurationError(
                "ELEVENLABS_API_KEY is required when realtime voice is enabled"
            )

        voice_name = os.getenv("REALTIME_VOICE_NAME", "Zara").strip() or "Zara"
        if len(voice_name) > 100:
            raise RealtimeVoiceConfigurationError(
                "REALTIME_VOICE_NAME cannot exceed 100 characters"
            )

        voice_id = os.getenv("REALTIME_VOICE_ID", "").strip() or None
        model = os.getenv(
            "REALTIME_VOICE_MODEL",
            "eleven_v4_turbo",
        ).strip()
        for name, value in (("REALTIME_VOICE_ID", voice_id), ("REALTIME_VOICE_MODEL", model)):
            if value is not None and not _IDENTIFIER_PATTERN.fullmatch(value):
                raise RealtimeVoiceConfigurationError(
                    f"{name} contains unsupported characters"
                )
        if model not in _SUPPORTED_DIALOGUE_MODELS:
            raise RealtimeVoiceConfigurationError(
                "REALTIME_VOICE_MODEL must be eleven_v4 or eleven_v4_turbo"
            )

        output_format = os.getenv(
            "REALTIME_VOICE_OUTPUT_FORMAT",
            "pcm_24000",
        ).strip()
        sample_rate_hz = _PCM_SAMPLE_RATES.get(output_format)
        if sample_rate_hz is None:
            raise RealtimeVoiceConfigurationError(
                "REALTIME_VOICE_OUTPUT_FORMAT must be one of "
                + ", ".join(sorted(_PCM_SAMPLE_RATES))
            )

        allow_custom = _env_bool(
            "REALTIME_VOICE_ALLOW_CUSTOM_ENDPOINTS",
            False,
        )
        api_base = _validate_endpoint(
            os.getenv(
                "REALTIME_VOICE_API_BASE",
                "https://api.elevenlabs.io",
            ),
            expected_scheme="https",
            allow_custom=allow_custom,
        )
        websocket_base = _validate_endpoint(
            os.getenv(
                "REALTIME_VOICE_WEBSOCKET_BASE",
                "wss://api.elevenlabs.io",
            ),
            expected_scheme="wss",
            allow_custom=allow_custom,
        )

        opening_fallback = os.getenv(
            "REALTIME_VOICE_OPENING_FALLBACK",
            "I’ll start working on that now.",
        ).strip()
        if not opening_fallback or len(opening_fallback) > 240:
            raise RealtimeVoiceConfigurationError(
                "REALTIME_VOICE_OPENING_FALLBACK must contain 1 to 240 characters"
            )

        return cls(
            enabled=enabled,
            elevenlabs_api_key=api_key,
            voice_name=voice_name,
            voice_id=voice_id,
            tts_model=model,
            output_format=output_format,
            sample_rate_hz=sample_rate_hz,
            channels=1,
            api_base=api_base,
            websocket_base=websocket_base,
            queue_size=_env_int("REALTIME_VOICE_QUEUE_SIZE", 4, 2, 32),
            max_text_chars=_env_int(
                "REALTIME_VOICE_MAX_TEXT_CHARS",
                12000,
                200,
                50000,
            ),
            text_chunk_chars=_env_int(
                "REALTIME_VOICE_TEXT_CHUNK_CHARS",
                160,
                40,
                500,
            ),
            open_timeout_seconds=_env_float(
                "REALTIME_VOICE_OPEN_TIMEOUT_SECONDS",
                10.0,
                1.0,
                30.0,
            ),
            generation_timeout_seconds=_env_float(
                "REALTIME_VOICE_GENERATION_TIMEOUT_SECONDS",
                120.0,
                5.0,
                300.0,
            ),
            max_websocket_message_bytes=_env_int(
                "REALTIME_VOICE_MAX_WEBSOCKET_MESSAGE_BYTES",
                4 * 1024 * 1024,
                64 * 1024,
                8 * 1024 * 1024,
            ),
            opening_fallback=opening_fallback,
        )
