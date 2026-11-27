"""ElevenLabs v4 Text-to-Dialogue transport for complete Aura text."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from typing import Awaitable, Callable, Optional
from urllib.parse import urlencode
import asyncio
import base64
import json

import aiohttp
import websockets

from app.RealtimeVoice.config import RealtimeVoiceSettings
from app.RealtimeVoice.text import chunk_speech_text


AudioCallback = Callable[[str], Awaitable[None]]
_VOICE_CACHE: dict[tuple[str, str, str], "VoiceSelection"] = {}


@dataclass(frozen=True, slots=True)
class VoiceSelection:
    """Resolved ElevenLabs voice metadata safe to return to the client."""

    voice_id: str
    name: str


def select_voice(
    voices: list[dict],
    preferred_name: str,
) -> Optional[VoiceSelection]:
    """Prefer an exact case-insensitive voice name, then a usable fallback."""

    usable = [
        voice
        for voice in voices
        if isinstance(voice, dict) and voice.get("voice_id")
    ]
    preferred = preferred_name.casefold()
    for voice in usable:
        if str(voice.get("name") or "").casefold() == preferred:
            return VoiceSelection(
                voice_id=str(voice["voice_id"]),
                name=str(voice.get("name") or preferred_name),
            )
    if not usable:
        return None
    voice = usable[0]
    return VoiceSelection(
        voice_id=str(voice["voice_id"]),
        name=str(voice.get("name") or "Available voice"),
    )


class ElevenLabsRealtimeTTS:
    """Resolve one voice and stream v4 dialogue as PCM audio chunks."""

    def __init__(self, settings: RealtimeVoiceSettings) -> None:
        self.settings = settings
        self._voice: Optional[VoiceSelection] = None
        self._voice_lock = asyncio.Lock()

    async def resolve_voice(self) -> VoiceSelection:
        """Resolve and cache the configured voice without exposing the API key."""

        if self._voice is not None:
            return self._voice
        if self.settings.voice_id:
            self._voice = VoiceSelection(
                voice_id=self.settings.voice_id,
                name=self.settings.voice_name,
            )
            return self._voice

        account_fingerprint = sha256(
            self.settings.elevenlabs_api_key.encode("utf-8")
        ).hexdigest()[:16]
        cache_key = (
            self.settings.api_base,
            account_fingerprint,
            self.settings.voice_name.casefold(),
        )
        cached = _VOICE_CACHE.get(cache_key)
        if cached is not None:
            self._voice = cached
            return cached

        async with self._voice_lock:
            if self._voice is not None:
                return self._voice
            headers = {"xi-api-key": self.settings.elevenlabs_api_key}
            timeout = aiohttp.ClientTimeout(
                total=self.settings.open_timeout_seconds
            )
            search_url = f"{self.settings.api_base}/v2/voices"
            async with aiohttp.ClientSession(
                headers=headers,
                timeout=timeout,
            ) as session:
                async with session.get(
                    search_url,
                    params={
                        "search": self.settings.voice_name,
                        "page_size": 100,
                    },
                ) as response:
                    response.raise_for_status()
                    search_data = await response.json()

                selected = select_voice(
                    search_data.get("voices", []),
                    self.settings.voice_name,
                )
                if (
                    selected is None
                    or selected.name.casefold()
                    != self.settings.voice_name.casefold()
                ):
                    async with session.get(
                        search_url,
                        params={"page_size": 100},
                    ) as response:
                        response.raise_for_status()
                        available_data = await response.json()
                    selected = select_voice(
                        available_data.get("voices", []),
                        self.settings.voice_name,
                    )

            if selected is None:
                raise RuntimeError(
                    "No ElevenLabs voice is available for this account"
                )
            self._voice = selected
            _VOICE_CACHE[cache_key] = selected
            return selected

    async def stream(
        self,
        text: str,
        on_audio: AudioCallback,
    ) -> VoiceSelection:
        """Generate v4 dialogue and forward each validated PCM chunk.

        Aura provides complete text, but sends it to ElevenLabs in natural
        segments within one dialogue turn. The final input is explicitly
        flushed so short acknowledgements start generating without waiting for
        the provider's normal text-buffer threshold.
        """

        chunks = chunk_speech_text(
            text,
            target_chars=self.settings.text_chunk_chars,
        )
        if not chunks:
            raise ValueError("Cannot synthesize empty speech text")

        voice = await self.resolve_voice()
        query = urlencode(
            {
                "model_id": self.settings.tts_model,
                "output_format": self.settings.output_format,
            }
        )
        url = (
            f"{self.settings.websocket_base}/v1/text-to-dialogue/"
            f"stream-input?{query}"
        )

        async with asyncio.timeout(self.settings.generation_timeout_seconds):
            async with websockets.connect(
                url,
                max_size=self.settings.max_websocket_message_bytes,
                ping_interval=20,
                open_timeout=self.settings.open_timeout_seconds,
            ) as socket:
                await socket.send(
                    json.dumps(
                        {
                            "voices": [voice.voice_id],
                            "xi_api_key": self.settings.elevenlabs_api_key,
                        }
                    )
                )

                for index, chunk in enumerate(chunks):
                    await socket.send(
                        json.dumps(
                            {
                                "inputs": [
                                    {
                                        "text": chunk + " ",
                                        "voice_id": voice.voice_id,
                                        "new_turn": False,
                                    }
                                ],
                                "flush": index == len(chunks) - 1,
                            }
                        )
                    )
                await socket.send(json.dumps({"close_socket": True}))

                received_audio = False
                received_final = False
                async for raw_message in socket:
                    message = json.loads(raw_message)
                    if not isinstance(message, dict):
                        raise ValueError("ElevenLabs returned an invalid dialogue message")
                    if message.get("error"):
                        raise RuntimeError("ElevenLabs dialogue generation failed")
                    audio = message.get("audio")
                    if isinstance(audio, str) and audio:
                        decoded = base64.b64decode(audio, validate=True)
                        if len(decoded) > self.settings.max_websocket_message_bytes:
                            raise ValueError("Audio chunk exceeds configured limit")
                        received_audio = True
                        await on_audio(audio)
                    if message.get("is_final") is True:
                        received_final = True
                        break

                if not received_final:
                    raise RuntimeError("ElevenLabs dialogue stream ended before finalization")
                if not received_audio:
                    raise RuntimeError("ElevenLabs dialogue stream returned no audio")

        return voice
