"""Task-scoped policy, queue, and lifecycle for Aura realtime voice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional
import asyncio
import logging
import time

from fastapi import WebSocket

from app.RealtimeVoice.config import (
    RealtimeVoiceConfigurationError,
    RealtimeVoiceSettings,
)
from app.RealtimeVoice.elevenlabs_tts import ElevenLabsRealtimeTTS
from app.RealtimeVoice.protocol import RealtimeVoiceProtocol, SpeechPhase
from app.RealtimeVoice.text import normalize_speech_text


logger = logging.getLogger(__name__)
_STOP = object()


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    """One complete, explicitly approved conversational Aura utterance."""

    phase: SpeechPhase
    text: str


class RealtimeVoicePipeline:
    """Queue approved Aura text and stream only synthesized audio to the client.

    The policy is structural: the first tool-using iteration becomes an opening,
    later tool iterations are ignored, and the first tool-free response becomes
    final. The Worker Agent never receives this pipeline callback.
    """

    def __init__(
        self,
        *,
        websocket: WebSocket,
        task_id: str,
        chat_id: str,
        settings: RealtimeVoiceSettings,
        tts: Optional[ElevenLabsRealtimeTTS] = None,
    ) -> None:
        self.websocket = websocket
        self.task_id = task_id
        self.chat_id = chat_id
        self.settings = settings
        self.tts = tts or ElevenLabsRealtimeTTS(settings)
        self._queue: asyncio.Queue[SpeechRequest | object] = asyncio.Queue(
            maxsize=settings.queue_size
        )
        self._consumer: Optional[asyncio.Task] = None
        self._closed = False
        self._opening_submitted = False
        self._final_submitted = False

    async def start(self) -> None:
        """Start the single sequential audio consumer for this Aura task."""

        if self._consumer is None:
            self._consumer = asyncio.create_task(
                self._consume(),
                name=f"aura-voice:{self.task_id}",
            )

    async def handle_iteration(self, event: dict[str, Any]) -> None:
        """Classify one completed LLM iteration and queue approved speech.

        Expected event fields are ``iteration`` (zero-based), ``text``, and
        ``has_tool_calls``. No text inspection is used to decide whether it may
        be spoken.
        """

        if self._closed:
            return
        iteration = int(event.get("iteration") or 0)
        has_tool_calls = bool(event.get("has_tool_calls"))
        raw_text = str(event.get("text") or "").strip()

        if iteration == 0 and has_tool_calls:
            if self._opening_submitted:
                return
            text = raw_text or self.settings.opening_fallback
            self._opening_submitted = True
            await self._submit(phase="opening", text=text)
            return

        if has_tool_calls:
            # Every later tool-calling iteration is deliberately silent, even
            # when the model includes assistant text.
            return

        if self._final_submitted or not raw_text:
            return
        self._final_submitted = True
        await self._submit(phase="final", text=raw_text)

    async def _submit(self, *, phase: SpeechPhase, text: str) -> None:
        normalized = normalize_speech_text(
            text,
            max_chars=self.settings.max_text_chars,
        )
        if normalized:
            await self._queue.put(SpeechRequest(phase=phase, text=normalized))

    async def close(self) -> None:
        """Drain queued opening/final speech and stop the consumer cleanly."""

        if self._closed:
            return
        self._closed = True
        if self._consumer is None:
            return
        await self._queue.put(_STOP)
        await self._consumer

    async def abort(self) -> None:
        """Stop audio immediately when the parent Aura task is cancelled."""

        if self._closed:
            return
        self._closed = True
        if self._consumer is not None and not self._consumer.done():
            self._consumer.cancel()
            await asyncio.gather(self._consumer, return_exceptions=True)

    async def _consume(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                if item is _STOP:
                    return
                if not isinstance(item, SpeechRequest):
                    continue
                await self._speak(item)
            finally:
                self._queue.task_done()

    async def _speak(self, request: SpeechRequest) -> None:
        protocol = RealtimeVoiceProtocol.create(
            websocket=self.websocket,
            task_id=self.task_id,
            chat_id=self.chat_id,
            phase=request.phase,
        )
        started = time.perf_counter()
        first_audio_at: Optional[float] = None
        sequence = 0

        try:
            await protocol.response_start(
                voice_name=self.settings.voice_name,
                audio_encoding="pcm_s16le",
                sample_rate_hz=self.settings.sample_rate_hz,
                channels=self.settings.channels,
            )

            async def on_audio(audio_base64: str) -> None:
                nonlocal first_audio_at, sequence
                if first_audio_at is None:
                    first_audio_at = time.perf_counter()
                await protocol.audio_delta(
                    sequence=sequence,
                    audio_base64=audio_base64,
                )
                sequence += 1

            voice = await self.tts.stream(request.text, on_audio)
            await protocol.audio_done(
                last_sequence=max(sequence - 1, -1),
                voice_id=voice.voice_id,
                voice_name=voice.name,
            )
            ended = time.perf_counter()
            await protocol.response_done(
                transcript=request.text,
                latency_ms={
                    "first_audio": round(
                        ((first_audio_at or ended) - started) * 1000,
                        2,
                    ),
                    "total": round((ended - started) * 1000, 2),
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception:
            # Voice is non-critical: provider or client audio failures must not
            # fail, retry, or duplicate the underlying Aura task.
            logger.exception(
                "Realtime voice generation failed task_id=%s phase=%s",
                self.task_id,
                request.phase,
            )
            try:
                await protocol.error(
                    code="AURA_REALTIME_VOICE_FAILED",
                    message="Aura voice generation failed",
                )
            except Exception:
                logger.debug(
                    "Client disconnected before voice error delivery",
                    exc_info=True,
                )


async def create_realtime_voice_pipeline(
    *,
    websocket: WebSocket,
    task_id: str,
    chat_id: str,
    request_enabled: bool = True,
) -> Optional[RealtimeVoicePipeline]:
    """Create an enabled pipeline or degrade safely on configuration errors."""

    if not request_enabled:
        return None
    try:
        settings = RealtimeVoiceSettings.from_env()
    except RealtimeVoiceConfigurationError:
        logger.exception("Realtime voice configuration is invalid")
        protocol = RealtimeVoiceProtocol.create(
            websocket=websocket,
            task_id=task_id,
            chat_id=chat_id,
            phase="blocking_error",
        )
        try:
            await protocol.error(
                code="AURA_REALTIME_VOICE_CONFIG_INVALID",
                message="Aura voice is unavailable because its server configuration is invalid",
            )
        except Exception:
            logger.debug("Unable to deliver voice configuration error", exc_info=True)
        return None

    if not settings.enabled:
        return None
    pipeline = RealtimeVoicePipeline(
        websocket=websocket,
        task_id=task_id,
        chat_id=chat_id,
        settings=settings,
    )
    await pipeline.start()
    return pipeline
