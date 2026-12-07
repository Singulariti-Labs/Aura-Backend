"""Structured WebSocket protocol for Aura realtime voice audio streams."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import uuid

from fastapi import WebSocket

from app.api.websocket_utils import send_ws_message


SpeechPhase = Literal[
    "opening",
    "final",
    "tool",
    "input_required",
    "blocking_error",
    "cancelled",
]


@dataclass(slots=True)
class RealtimeVoiceProtocol:
    """Send one ordered, task-routable Aura speech response to the client."""

    websocket: WebSocket
    task_id: str
    chat_id: str
    phase: SpeechPhase
    response_id: str
    tool_name: str | None = None
    tool_call_id: str | None = None

    @classmethod
    def create(
        cls,
        *,
        websocket: WebSocket,
        task_id: str,
        chat_id: str,
        phase: SpeechPhase,
        tool_name: str | None = None,
        tool_call_id: str | None = None,
    ) -> "RealtimeVoiceProtocol":
        return cls(
            websocket=websocket,
            task_id=task_id,
            chat_id=chat_id,
            phase=phase,
            response_id=f"aura-voice-{uuid.uuid4()}",
            tool_name=tool_name,
            tool_call_id=tool_call_id,
        )

    async def _send(self, event: str, **payload: Any) -> None:
        source = {"source": "aura_conversation"}
        if self.tool_name is not None:
            source = {
                "source": "aura_tool", "tool": self.tool_name, "tool_call_id": self.tool_call_id,
            }
        await send_ws_message(
            self.websocket,
            type="aura_voice_response_stream",
            task_id=self.task_id,
            chat_id=self.chat_id,
            payload={
                "event": event,
                "response_id": self.response_id,
                "phase": self.phase,
                **source,
                **payload,
            },
        )

    async def response_start(
        self,
        *,
        voice_name: str,
        audio_encoding: str,
        sample_rate_hz: int,
        channels: int,
    ) -> None:
        """Announce a new speech response before sending audio chunks."""

        await self._send(
            "response.start",
            output_mode="voice",
            voice={"requested_name": voice_name},
            audio={
                "encoding": audio_encoding,
                "sample_rate_hz": sample_rate_hz,
                "channels": channels,
            },
        )

    async def audio_delta(self, *, sequence: int, audio_base64: str) -> None:
        """Send one base64-encoded PCM chunk in playback order."""

        await self._send(
            "audio.delta",
            sequence=sequence,
            audio_base64=audio_base64,
        )

    async def audio_done(
        self,
        *,
        last_sequence: int,
        voice_id: str,
        voice_name: str,
    ) -> None:
        """Mark the end of audio bytes for this response."""

        await self._send(
            "audio.done",
            last_sequence=last_sequence,
            voice={"id": voice_id, "name": voice_name},
        )

    async def response_done(
        self,
        *,
        transcript: str,
        latency_ms: dict[str, float],
    ) -> None:
        """Send terminal metadata after all audio has reached the client."""

        await self._send(
            "response.done",
            status="completed",
            transcript=transcript,
            latency_ms=latency_ms,
        )

    async def error(self, *, code: str, message: str) -> None:
        """Send a sanitized terminal error without provider credentials/details."""

        await self._send(
            "response.error",
            status="failed",
            error={"code": code, "message": message},
        )
