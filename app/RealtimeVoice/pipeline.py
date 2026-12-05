"""Task-scoped policy, queue, and lifecycle for Aura realtime voice."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional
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
from app.RealtimeVoice.text import StreamingSpeechText, extract_speech_text, normalize_tool_speech


logger = logging.getLogger(__name__)
_STOP = object()

# A tool opts in by using the shared ToolVoiceInput schema and appearing here.
VOICE_ENABLED_TOOLS = frozenset({"guide_me"})


@dataclass(frozen=True, slots=True)
class SpeechRequest:
    """One complete, eligible utterance from Aura or a voice-enabled tool."""

    phase: SpeechPhase
    text: str
    tool_name: str | None = None
    tool_call_id: str | None = None


class StreamingSpeechRequest:
    """Bridge synchronous text deltas to the asynchronously consumed TTS input."""

    def __init__(self, *, phase: SpeechPhase, max_chars: int) -> None:
        self.phase = phase
        self.parser = StreamingSpeechText(max_chars=max_chars)
        self.segments: list[str] = []
        self._inputs: asyncio.Queue[tuple[str, bool] | None] = asyncio.Queue()
        self.task: asyncio.Task[None] | None = None
        self.cancelled = False
        self.received_text = False
        self.prewarm_failed = False

    def feed(self, delta: str) -> None:
        self.received_text |= bool(delta)
        if self.cancelled or self.prewarm_failed or self.parser.closed:
            return
        for sentence in self.parser.feed(delta):
            self._inputs.put_nowait((sentence, not self.segments))
            self.segments.append(sentence)
        if self.parser.closed:
            if self.segments:
                self._inputs.put_nowait(None)
            else:
                self.cancel()
        elif self.parser.invalid:
            self.cancel()

    async def inputs(self) -> AsyncIterator[tuple[str, bool]]:
        while (item := await self._inputs.get()) is not None:
            yield item

    def cancel(self) -> None:
        if self.cancelled:
            return
        self.cancelled = True
        if self.task is not None:
            self.task.cancel()


class RealtimeVoicePipeline:
    """Queue approved Aura text and stream only synthesized audio to the client.

    Stream the first turn and any later text the provider identifies as final.
    Other turns are classified using their completed provider response.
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
        self._queue: asyncio.Queue[SpeechRequest | StreamingSpeechRequest | object]
        self._queue = asyncio.Queue(maxsize=settings.queue_size)
        self._consumer: Optional[asyncio.Task] = None
        self._streaming: StreamingSpeechRequest | None = None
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

    def start_iteration(
        self, *, iteration: int, can_call_tools: bool, supports_final_phase: bool = False
    ) -> Callable[[str], None] | None:
        if self._closed or self._final_submitted or self._streaming or self._queue.full():
            return None
        final_phase_required = iteration > 0 and can_call_tools
        if final_phase_required and not supports_final_phase:
            return None
        request = StreamingSpeechRequest(
            phase="opening" if iteration == 0 and can_call_tools else "final",
            max_chars=self.settings.max_text_chars,
        )
        self._streaming = request
        queued = not final_phase_required
        if queued:
            self._queue.put_nowait(request)

        def on_text(delta: str) -> None:
            nonlocal queued
            try:
                if not queued:
                    # Open a connection only after the provider delivers final
                    # text. Intermediate tool turns do not use a TTS session.
                    self._queue.put_nowait(request)
                    queued = True
                request.feed(delta)
            except Exception:
                request.cancel()
                logger.exception(
                    "Aura voice delta failed task_id=%s iteration=%s",
                    self.task_id, iteration,
                )

        return on_text

    def discard_iteration(self) -> None:
        if self._streaming is not None:
            self._streaming.cancel()
            self._streaming = None

    async def handle_iteration(self, event: dict[str, Any]) -> None:
        """Classify one completed LLM iteration and queue approved speech.

        Expected event fields are ``iteration`` (zero-based), ``text``, and
        ``has_tool_calls``. Only tagged speech in an eligible iteration is queued.
        """

        if self._closed:
            return
        iteration = int(event.get("iteration") or 0)
        has_tool_calls = bool(event.get("has_tool_calls"))
        raw_text = str(event.get("text") or "").strip()

        live = self._streaming
        self._streaming = None
        if iteration == 0 and has_tool_calls:
            if self._opening_submitted:
                if live is not None:
                    live.cancel()
                return
            self._opening_submitted = True
            phase: SpeechPhase = "opening"
        elif not has_tool_calls and not self._final_submitted and raw_text:
            self._final_submitted = True
            phase = "final"
        else:
            if live is not None:
                live.cancel()
            return

        if live is not None:
            live.phase = phase
            if live.segments:
                # An unclosed or malformed stream must never release its
                # buffered tail or be replayed using the complete reply.
                if not live.parser.closed:
                    live.cancel()
                return
            live.cancel()
            if live.received_text and not live.prewarm_failed:
                return
        await self._submit(phase=phase, text=raw_text)

    async def _report_error(
        self, protocol: RealtimeVoiceProtocol, *, code: str, message: str
    ) -> None:
        try:
            await protocol.error(code=code, message=message)
        except Exception:
            logger.debug("Client disconnected before voice error delivery", exc_info=True)

    async def _submit(self, *, phase: SpeechPhase, text: str) -> None:
        normalized = extract_speech_text(
            text,
            max_chars=self.settings.max_text_chars,
        )
        if normalized:
            await self._queue.put(SpeechRequest(phase=phase, text=normalized))

    async def submit_tool_speech(self, tool_call: dict[str, Any]) -> None:
        """Queue an allowlisted tool's explicit voice text after successful execution."""
        tool_name = tool_call.get("name")
        if self._closed or not isinstance(tool_name, str) or tool_name not in VOICE_ENABLED_TOOLS:
            return
        tool_input = tool_call.get("input")
        voice = tool_input.get("voice") if isinstance(tool_input, dict) else None
        text = voice.get("text") if isinstance(voice, dict) else None
        if not isinstance(text, str):
            return
        normalized = normalize_tool_speech(text, max_chars=self.settings.max_text_chars)
        if normalized:
            await self._queue.put(SpeechRequest(
                phase="tool", text=normalized, tool_name=tool_name,
                tool_call_id=tool_call.get("tool_call_id"),
            ))

    async def close(self) -> None:
        """Drain queued conversation and tool speech, then stop the consumer."""

        if self._closed:
            return
        self._closed = True
        self.discard_iteration()
        if self._consumer is None:
            return
        await self._queue.put(_STOP)
        await self._consumer

    async def abort(self) -> None:
        """Stop audio immediately when the parent Aura task is cancelled."""

        self._closed = True
        self._streaming = None
        if self._consumer is not None and not self._consumer.done():
            self._consumer.cancel()
            await asyncio.gather(self._consumer, return_exceptions=True)

    async def _consume(self) -> None:
        while True:
            item = await self._queue.get()
            try:
                if item is _STOP:
                    return
                if isinstance(item, StreamingSpeechRequest) and not item.cancelled:
                    item.task = asyncio.create_task(self._speak(item))
                    await asyncio.gather(item.task, return_exceptions=True)
                elif isinstance(item, SpeechRequest):
                    await self._speak(item)
            finally:
                self._queue.task_done()

    async def _speak(self, request: SpeechRequest | StreamingSpeechRequest) -> None:
        protocol: RealtimeVoiceProtocol | None = None
        live = isinstance(request, StreamingSpeechRequest)
        started = time.perf_counter()
        first_audio_at: Optional[float] = None
        sequence = 0

        def make_protocol() -> RealtimeVoiceProtocol:
            return RealtimeVoiceProtocol.create(
                websocket=self.websocket, task_id=self.task_id,
                chat_id=self.chat_id, phase=request.phase,
                tool_name=request.tool_name if isinstance(request, SpeechRequest) else None,
                tool_call_id=request.tool_call_id if isinstance(request, SpeechRequest) else None,
            )

        async def announce() -> RealtimeVoiceProtocol:
            nonlocal protocol
            protocol = make_protocol()
            await protocol.response_start(
                voice_name=self.settings.voice_name,
                audio_encoding="pcm_s16le",
                sample_rate_hz=self.settings.sample_rate_hz,
                channels=self.settings.channels,
            )
            return protocol

        async def on_audio(audio_base64: str) -> None:
            nonlocal first_audio_at, sequence
            if first_audio_at is None:
                first_audio_at = time.perf_counter()
            active_protocol = protocol if protocol is not None else await announce()
            await active_protocol.audio_delta(
                sequence=sequence,
                audio_base64=audio_base64,
            )
            sequence += 1

        try:
            if isinstance(request, StreamingSpeechRequest):
                voice = await self.tts.stream_incremental(request.inputs(), on_audio)
                transcript = " ".join(request.segments)
            else:
                await announce()
                voice = await self.tts.stream(request.text, on_audio)
                transcript = request.text
            if protocol is None:
                raise RuntimeError("Speech ended without starting playback")
            await protocol.audio_done(
                last_sequence=max(sequence - 1, -1),
                voice_id=voice.voice_id,
                voice_name=voice.name,
            )
            ended = time.perf_counter()
            await protocol.response_done(
                transcript=transcript,
                latency_ms={
                    "first_audio": round(
                        ((first_audio_at or ended) - started) * 1000,
                        2,
                    ),
                    "total": round((ended - started) * 1000, 2),
                },
            )
        except asyncio.CancelledError:
            if live and protocol is not None:
                await self._report_error(
                    protocol,
                    code="AURA_REALTIME_VOICE_INTERRUPTED",
                    message="Aura voice was interrupted",
                )
            raise
        except Exception:
            # Voice is non-critical: provider or client audio failures must not
            # fail, retry, or duplicate the underlying Aura task.
            logger.exception(
                "Realtime voice generation failed task_id=%s phase=%s",
                self.task_id,
                request.phase,
            )
            if isinstance(request, StreamingSpeechRequest) and not request.segments:
                request.prewarm_failed = True
                return
            await self._report_error(
                protocol or make_protocol(),
                code="AURA_REALTIME_VOICE_FAILED",
                message="Aura voice generation failed",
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
