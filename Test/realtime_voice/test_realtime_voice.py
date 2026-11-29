from types import SimpleNamespace
import unittest
import json
from unittest.mock import Mock, patch

from app.RealtimeVoice.config import (
    RealtimeVoiceConfigurationError,
    RealtimeVoiceSettings,
)
from app.RealtimeVoice.elevenlabs_tts import ElevenLabsRealtimeTTS, VoiceSelection
from app.RealtimeVoice.pipeline import (
    RealtimeVoicePipeline,
    create_realtime_voice_pipeline,
)
from app.RealtimeVoice.protocol import RealtimeVoiceProtocol
from app.RealtimeVoice.text import chunk_speech_text, extract_speech_text


class FakeWebSocket:
    def __init__(self):
        self.state = SimpleNamespace()
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)


def voice_settings(**overrides):
    values = {
        "enabled": True,
        "elevenlabs_api_key": "secret",
        "voice_name": "Zara",
        "voice_id": "voice-1",
        "tts_model": "eleven_v4_turbo",
        "output_format": "pcm_24000",
        "sample_rate_hz": 24000,
        "channels": 1,
        "api_base": "https://api.elevenlabs.io",
        "websocket_base": "wss://api.elevenlabs.io",
        "queue_size": 4,
        "max_text_chars": 12000,
        "text_chunk_chars": 160,
        "open_timeout_seconds": 10.0,
        "generation_timeout_seconds": 120.0,
        "max_websocket_message_bytes": 4 * 1024 * 1024,
    }
    values.update(overrides)
    return RealtimeVoiceSettings(**values)


class RealtimeVoiceConfigurationTests(unittest.TestCase):
    def test_disabled_by_default_without_credentials(self):
        with patch.dict("os.environ", {}, clear=True):
            settings = RealtimeVoiceSettings.from_env()
        self.assertFalse(settings.enabled)

    def test_enabled_requires_elevenlabs_key(self):
        with patch.dict(
            "os.environ",
            {"REALTIME_VOICE_ENABLED": "true"},
            clear=True,
        ):
            with self.assertRaises(RealtimeVoiceConfigurationError):
                RealtimeVoiceSettings.from_env()

    def test_v4_turbo_is_the_default_realtime_model(self):
        with patch.dict(
            "os.environ",
            {
                "REALTIME_VOICE_ENABLED": "true",
                "ELEVENLABS_API_KEY": "secret",
            },
            clear=True,
        ):
            settings = RealtimeVoiceSettings.from_env()

        self.assertEqual(settings.tts_model, "eleven_v4_turbo")

    def test_non_v4_realtime_model_is_rejected(self):
        with patch.dict(
            "os.environ",
            {
                "REALTIME_VOICE_ENABLED": "true",
                "ELEVENLABS_API_KEY": "secret",
                "REALTIME_VOICE_MODEL": "eleven_flash_v2_5",
            },
            clear=True,
        ):
            with self.assertRaises(RealtimeVoiceConfigurationError):
                RealtimeVoiceSettings.from_env()

    def test_custom_endpoint_requires_explicit_opt_in(self):
        with patch.dict(
            "os.environ",
            {
                "REALTIME_VOICE_ENABLED": "true",
                "ELEVENLABS_API_KEY": "secret",
                "REALTIME_VOICE_API_BASE": "https://voice.example.com",
            },
            clear=True,
        ):
            with self.assertRaises(RealtimeVoiceConfigurationError):
                RealtimeVoiceSettings.from_env()


class RealtimeVoiceTextTests(unittest.TestCase):
    def test_normalization_keeps_chat_only_content_out_of_speech(self):
        text = extract_speech_text(
            "<aura_voice_response>See [the guide](https://example.com). "
            "```python\nsecret = 1\n```</aura_voice_response>",
            max_chars=500,
        )
        self.assertEqual(text, "See the guide.")

    def test_missing_empty_or_malformed_first_block_is_silent(self):
        opening = "<aura_voice_response>"
        closing = "</aura_voice_response>"
        for text in (
            "Display only", opening + "unfinished", "missing opening" + closing,
            closing + "reversed" + opening, opening + "\n " + closing,
            opening * 2 + "nested" + closing * 2,
            opening + closing + opening + "later speech" + closing,
            "```xml\n" + opening + "example" + closing + "\n```",
        ):
            with self.subTest(text=text):
                self.assertEqual(extract_speech_text(text, max_chars=500), "")

    def test_length_cap_adds_no_untagged_words(self):
        self.assertEqual(extract_speech_text(
            "<aura_voice_response>One two three</aura_voice_response>", max_chars=7
        ), "One two")

    def test_complete_text_is_chunked_at_natural_boundaries(self):
        chunks = chunk_speech_text(
            "First sentence. Second sentence. Third sentence.",
            target_chars=30,
        )
        self.assertGreaterEqual(len(chunks), 2)
        self.assertEqual(" ".join(chunks), "First sentence. Second sentence. Third sentence.")


class RealtimeVoiceProtocolTests(unittest.IsolatedAsyncioTestCase):
    async def test_audio_event_uses_task_scoped_aura_voice_type(self):
        websocket = FakeWebSocket()
        protocol = RealtimeVoiceProtocol.create(
            websocket=websocket,
            task_id="task-1",
            chat_id="chat-1",
            phase="opening",
        )

        await protocol.audio_delta(sequence=2, audio_base64="YWJj")

        message = websocket.messages[0]
        self.assertEqual(message["type"], "aura_voice_response_stream")
        self.assertEqual(message["task_id"], "task-1")
        self.assertEqual(message["chat_id"], "chat-1")
        self.assertEqual(message["payload"]["phase"], "opening")
        self.assertEqual(message["payload"]["source"], "aura_conversation")
        self.assertEqual(message["payload"]["sequence"], 2)


class FakeElevenLabsSocket:
    def __init__(self, incoming_messages):
        self.incoming_messages = list(incoming_messages)
        self.sent_messages = []

    async def send(self, message):
        self.sent_messages.append(json.loads(message))

    def __aiter__(self):
        return self

    async def __anext__(self):
        if not self.incoming_messages:
            raise StopAsyncIteration
        return json.dumps(self.incoming_messages.pop(0))


class FakeElevenLabsConnection:
    def __init__(self, socket):
        self.socket = socket

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class ElevenLabsDialogueTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_uses_v4_text_to_dialogue_protocol(self):
        socket = FakeElevenLabsSocket(
            [
                {"audio": "YWJj"},
                {"is_final_audio_for_turn": True},
                {"is_final": True},
            ]
        )
        connect = Mock(return_value=FakeElevenLabsConnection(socket))
        received_audio = []

        async def on_audio(audio):
            received_audio.append(audio)

        with patch(
            "app.RealtimeVoice.elevenlabs_tts.websockets.connect",
            connect,
        ):
            voice = await ElevenLabsRealtimeTTS(voice_settings()).stream(
                "Aura is ready to help with your request.",
                on_audio,
            )

        self.assertEqual(voice.voice_id, "voice-1")
        self.assertEqual(received_audio, ["YWJj"])
        url = connect.call_args.args[0]
        self.assertIn("/v1/text-to-dialogue/stream-input?", url)
        self.assertIn("model_id=eleven_v4_turbo", url)
        self.assertIn("output_format=pcm_24000", url)
        self.assertEqual(
            socket.sent_messages[0],
            {"voices": ["voice-1"], "xi_api_key": "secret"},
        )
        self.assertEqual(
            socket.sent_messages[1],
            {
                "inputs": [
                    {
                        "text": "Aura is ready to help with your request. ",
                        "voice_id": "voice-1",
                        "new_turn": False,
                    }
                ],
                "flush": True,
            },
        )
        self.assertEqual(socket.sent_messages[-1], {"close_socket": True})


class FakeTTS:
    def __init__(self):
        self.spoken = []

    async def stream(self, text, on_audio):
        self.spoken.append(text)
        await on_audio("YWJj")
        await on_audio("ZGVm")
        return VoiceSelection(voice_id="voice-1", name="Zara")


class RealtimeVoicePipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_request_can_explicitly_disable_voice(self):
        websocket = FakeWebSocket()
        with patch.dict(
            "os.environ",
            {"REALTIME_VOICE_ENABLED": "true"},
            clear=True,
        ):
            pipeline = await create_realtime_voice_pipeline(
                websocket=websocket,
                task_id="task-1",
                chat_id="chat-1",
                request_enabled=False,
            )

        self.assertIsNone(pipeline)
        self.assertEqual(websocket.messages, [])

    async def test_only_opening_and_tool_free_final_are_spoken(self):
        websocket = FakeWebSocket()
        tts = FakeTTS()
        pipeline = RealtimeVoicePipeline(
            websocket=websocket,
            task_id="task-1",
            chat_id="chat-1",
            settings=voice_settings(),
            tts=tts,
        )
        await pipeline.start()

        await pipeline.handle_iteration(
            {
                "iteration": 0,
                "text": "Display only. <aura_voice_response>\nI will check that now.\n</aura_voice_response>",
                "has_tool_calls": True,
            }
        )
        await pipeline.handle_iteration(
            {
                "iteration": 1,
                "text": "<aura_voice_response>This intermediate text must remain silent.</aura_voice_response>",
                "has_tool_calls": True,
            }
        )
        await pipeline.handle_iteration(
            {
                "iteration": 2,
                "text": (
                    "<aura_voice_response>Here is the complete answer.</aura_voice_response>"
                    " Display only. "
                    "<aura_voice_response>A second summary.</aura_voice_response>"
                ),
                "has_tool_calls": False,
            }
        )
        await pipeline.close()

        self.assertEqual(
            tts.spoken,
            ["I will check that now.", "Here is the complete answer."],
        )
        starts = [
            message
            for message in websocket.messages
            if message["payload"]["event"] == "response.start"
        ]
        self.assertEqual(
            [message["payload"]["phase"] for message in starts],
            ["opening", "final"],
        )
        deltas = [
            message
            for message in websocket.messages
            if message["payload"]["event"] == "audio.delta"
        ]
        self.assertEqual(
            [message["payload"]["sequence"] for message in deltas],
            [0, 1, 0, 1],
        )

    async def test_untagged_opening_and_final_are_silent(self):
        websocket = FakeWebSocket()
        tts = FakeTTS()
        pipeline = RealtimeVoicePipeline(
            websocket=websocket,
            task_id="task-1",
            chat_id="chat-1",
            settings=voice_settings(),
            tts=tts,
        )
        await pipeline.start()

        await pipeline.handle_iteration(
            {"iteration": 0, "text": "", "has_tool_calls": True}
        )
        await pipeline.handle_iteration(
            {"iteration": 1, "text": "Written answer only.", "has_tool_calls": False}
        )
        await pipeline.close()

        self.assertEqual(tts.spoken, [])
        self.assertEqual(websocket.messages, [])


if __name__ == "__main__":
    unittest.main()
