from types import SimpleNamespace
import asyncio
import unittest
import json
from unittest.mock import AsyncMock, Mock, patch

from langchain_core.tools import StructuredTool
from openai.types.chat import ChatCompletionChunk

from app.LLM.llm_factory import LLMFactory
from app.LLM.memory import Memory
from app.Tools.guide_me import GuideMeTool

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
from app.RealtimeVoice.text import StreamingSpeechText, chunk_speech_text, extract_speech_text


class FakeWebSocket:
    def __init__(self):
        self.state = SimpleNamespace()
        self.messages = []
        self.first_audio = asyncio.Event()

    async def send_json(self, message):
        self.messages.append(message)
        if message["payload"]["event"] == "audio.delta":
            self.first_audio.set()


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

    def test_streaming_parser_handles_arbitrary_tag_and_markdown_splits(self):
        text = (
            "Example ``<aura_voice_response>Inline only.</aura_voice_response>``. "
            "```xml\n<aura_voice_response>Example only.</aura_voice_response>\n```"
            " Unspoken <aura_voice_response>Ask Dr. Ali about 1.5 volts. "
            "See [the guide](https://example.com). ```py\nprivate_code()\n``` "
            "Keep the `CPU` cool. Last words</aura_voice_response> Written answer."
            "<aura_voice_response>Ignore the second block.</aura_voice_response>"
        )
        expected = ["Ask Dr. Ali about 1.5 volts.", "See the guide.", "Keep the CPU cool.", "Last words"]
        for size in (1, 2, 7, 29, len(text)):
            with self.subTest(size=size):
                parser = StreamingSpeechText(max_chars=500)
                sentences = [
                    sentence
                    for start in range(0, len(text), size)
                    for sentence in parser.feed(text[start:start + size])
                ]
                self.assertEqual(sentences, expected)
                self.assertTrue(parser.closed)

    def test_streaming_parser_holds_partial_sentences_and_bounds_transcript(self):
        parser = StreamingSpeechText(max_chars=26)
        self.assertEqual(parser.feed("<aura_voice_response>Fan speed is "), [])
        self.assertEqual(parser.feed("normal. Check the "), ["Fan speed is normal."])
        self.assertEqual(parser.feed("temperature</aura_voice_response>"), ["Check"])

    def test_streaming_parser_disallows_nested_and_reversed_tags(self):
        for text in (
            "</aura_voice_response><aura_voice_response>Too late.",
            "<aura_voice_response><aura_voice_response>Nested.</aura_voice_response>",
        ):
            with self.subTest(text=text):
                parser = StreamingSpeechText(max_chars=500)
                self.assertEqual(parser.feed(text), [])
                self.assertTrue(parser.invalid)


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
        self.incoming_messages = asyncio.Queue()
        self.after_close = list(incoming_messages)
        self.sent_messages = []
        self.initialized = asyncio.Event()

    async def send(self, message):
        payload = json.loads(message)
        self.sent_messages.append(payload)
        if "voices" in payload:
            self.initialized.set()
        elif payload.get("flush"):
            self.incoming_messages.put_nowait({"audio": "YWJj"})
        elif payload.get("close_socket"):
            for response in self.after_close:
                self.incoming_messages.put_nowait(response)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return json.dumps(await self.incoming_messages.get())


class FakeElevenLabsConnection:
    def __init__(self, socket):
        self.socket = socket

    async def __aenter__(self):
        return self.socket

    async def __aexit__(self, exc_type, exc, traceback):
        return False


class FakeModelStream:
    def __init__(self, chunks):
        self.chunks = chunks

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc, traceback):
        await self.chunks.aclose()

    def __aiter__(self):
        return self.chunks


class ElevenLabsDialogueTransportTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_uses_v4_text_to_dialogue_protocol(self):
        socket = FakeElevenLabsSocket(
            [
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

    async def stream_incremental(self, inputs, on_audio):
        text = " ".join([segment async for segment, _ in inputs])
        return await self.stream(text, on_audio)


class RealtimeVoicePipelineTests(unittest.IsolatedAsyncioTestCase):
    async def test_displayed_guide_speaks_after_ack_without_requesting_a_final_reply(self):
        websocket = FakeWebSocket()
        tts = FakeTTS()
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-guide", chat_id="chat-guide",
            settings=voice_settings(), tts=tts,
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)

        def call(call_id, text):
            return {
                "type": "function_call", "name": "guide_me", "id": f"fc_{call_id}",
                "call_id": call_id,
                "arguments": json.dumps({"caption": "Open File", "voice": {"text": text}}),
            }

        async def model_turn():
            yield SimpleNamespace(type="response.completed", response=SimpleNamespace(
                output=[call("call-guide", "Open the File menu."),
                        call("call-duplicate", "This duplicate must stay silent.")],
                status="completed", model="gpt-5.6-terra",
            ))

        rendering = asyncio.Event()
        acknowledged = asyncio.Event()

        async def render(**_kwargs):
            rendering.set()
            await acknowledged.wait()
            return {"success": True, "status": "displayed"}

        create = AsyncMock(return_value=FakeModelStream(model_turn()))
        llm = SimpleNamespace(
            model_name="gpt-5.6-terra", max_tokens=1024,
            root_async_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        )
        guide = GuideMeTool("task-guide", "chat-guide")
        guide.executor.execute = AsyncMock(side_effect=render)
        invocation = asyncio.create_task(LLMFactory(memory=Memory()).aura_invoker(
            system_prompt="Give one guide step.", llm=llm, query="Show me where File is.",
            llm_provider="openai", agent_type="aura", tools=[guide.to_tool()], history=[],
            voice_pipeline=pipeline,
        ))
        try:
            await asyncio.wait_for(rendering.wait(), timeout=2)
            self.assertEqual(tts.spoken, [])
            acknowledged.set()
            result = await asyncio.wait_for(invocation, timeout=2)
        finally:
            if not invocation.done():
                invocation.cancel()
            await asyncio.gather(invocation, return_exceptions=True)
        await asyncio.wait_for(pipeline.close(), timeout=2)

        create.assert_awaited_once()
        guide.executor.execute.assert_awaited_once()
        self.assertTrue(result["guide_step_displayed"])
        self.assertEqual(result["output"], "")
        self.assertEqual(tts.spoken, ["Open the File menu."])
        self.assertTrue(result["intermediate_steps"][1]["tool_result"]["is_error"])
        for frame in websocket.messages:
            self.assertEqual(frame["payload"]["phase"], "tool")
            self.assertEqual(frame["payload"]["source"], "aura_tool")
            self.assertEqual(frame["payload"]["tool"], "guide_me")
            self.assertEqual(frame["payload"]["tool_call_id"], "call-guide")

    async def test_failed_or_unlisted_tool_is_silent_and_regular_reply_still_speaks(self):
        websocket = FakeWebSocket()
        tts = FakeTTS()
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-1", chat_id="chat-1",
            settings=voice_settings(), tts=tts,
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)

        guide = GuideMeTool("task-1", "chat-1")
        guide.executor.execute = AsyncMock(return_value={"success": False, "status": "stale_capture"})
        result = await LLMFactory._execute_native_tool_call({
            "name": "guide_me", "tool_call_id": "failed",
            "input": {"caption": "Open File", "voice": {"text": "Stale instruction."}},
        }, {"guide_me": guide.to_tool()}, voice_pipeline=pipeline)
        self.assertTrue(result["is_error"])

        await pipeline.submit_tool_speech({
            "name": "temperature", "tool_call_id": "unlisted",
            "input": {"voice": {"text": "Unlisted instruction."}},
        })
        await pipeline.submit_tool_speech({"name": "guide_me", "input": {"caption": "Visual only"}})
        await pipeline.handle_iteration({
            "iteration": 1, "text": "<aura_voice_response>Open File to continue.</aura_voice_response>",
            "has_tool_calls": False,
        })
        await asyncio.wait_for(pipeline.close(), timeout=2)

        self.assertEqual(tts.spoken, ["Open File to continue."])
        self.assertEqual(websocket.messages[0]["payload"]["source"], "aura_conversation")
        self.assertEqual(websocket.messages[0]["payload"]["phase"], "final")
        self.assertNotIn("tool_call_id", websocket.messages[0]["payload"])

    async def test_aura_streams_the_final_answer_after_tools_and_skips_intermediate_text(self):
        websocket = FakeWebSocket()
        socket = FakeElevenLabsSocket([{"is_final": True}])
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-1", chat_id="chat-1",
            settings=voice_settings(),
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)

        def event(event_type, **data):
            return SimpleNamespace(type=event_type, **data)

        def message(text, phase):
            return {"type": "message", "role": "assistant", "phase": phase,
                    "content": [{"type": "output_text", "text": text}]}

        def completed(*output):
            return event("response.completed", response=SimpleNamespace(
                output=list(output), status="completed", model="gpt-5.6-luna",
            ))

        async def tool_turn(index, commentary=""):
            call = {"type": "function_call", "name": "temperature", "arguments": "{}",
                    "id": f"fc_{index}", "call_id": f"call_{index}"}
            if commentary:
                yield event("response.output_item.added", output_index=0,
                            item=SimpleNamespace(type="message", phase="commentary"))
                yield event("response.output_text.delta", output_index=0, delta=commentary)
            yield event("response.output_item.added", output_index=1,
                        item=SimpleNamespace(type="function_call"))
            yield completed(message(commentary, "commentary"), call)

        async def final_turn():
            opening = "<aura_voice_response>Paris is mild today. "
            tail = "It is twenty-three degrees.</aura_voice_response> Written answer."
            yield event("response.output_item.added", output_index=0,
                        item=SimpleNamespace(type="message", phase="final_answer"))
            yield event("response.output_text.delta", output_index=0, delta=opening)
            await asyncio.wait_for(websocket.first_audio.wait(), timeout=2)
            yield event("response.output_text.delta", output_index=0, delta=tail)
            yield completed(message(opening + tail, "final_answer"))

        create = AsyncMock(side_effect=[
            FakeModelStream(tool_turn(0)),
            FakeModelStream(tool_turn(
                1, "<aura_voice_response>This tool update must stay silent.</aura_voice_response>"
            )),
            FakeModelStream(final_turn()),
        ])
        llm = SimpleNamespace(
            model_name="gpt-5.6-luna", max_tokens=1024,
            root_async_client=SimpleNamespace(responses=SimpleNamespace(create=create)),
        )
        tool = StructuredTool.from_function(
            name="temperature", description="Look up the temperature.",
            func=lambda: {"temperature_c": 23},
        )
        with patch(
            "app.RealtimeVoice.elevenlabs_tts.websockets.connect",
            return_value=FakeElevenLabsConnection(socket),
        ):
            result = await LLMFactory(memory=Memory()).aura_invoker(
                system_prompt="Use the voice block.", llm=llm, query="Temperature in Paris?",
                llm_provider="openai", agent_type="aura", tools=[tool], history=[],
                voice_pipeline=pipeline,
            )
            await asyncio.wait_for(pipeline.close(), timeout=2)

        self.assertEqual(result["iterations"], 3)
        self.assertTrue(all(call.kwargs.get("stream") for call in create.await_args_list))
        voice_payloads = [frame["payload"] for frame in websocket.messages
                          if frame["type"] == "aura_voice_response_stream"]
        self.assertEqual(
            [payload["phase"] for payload in voice_payloads if payload["event"] == "response.start"],
            ["final"],
        )
        self.assertEqual(
            voice_payloads[-1]["transcript"],
            "Paris is mild today. It is twenty-three degrees.",
        )

    async def test_aura_streams_the_first_sentence_and_keeps_the_full_model_reply(self):
        websocket = FakeWebSocket()
        socket = FakeElevenLabsSocket([{"is_final": True}])
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-1", chat_id="chat-1",
            settings=voice_settings(),
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)
        opening = "<aura_voice_response>Your fan cools the CPU. "
        tail = "Keep the vents clear.</aura_voice_response> Written answer."

        def chunk(delta, finish_reason=None):
            return ChatCompletionChunk.model_validate({
                "id": "chunk-1", "model": "gpt-4.1", "created": 1,
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": delta},
                             "finish_reason": finish_reason}],
                "usage": {"prompt_tokens": 4, "completion_tokens": 6, "total_tokens": 10}
                         if finish_reason else None,
            })

        async def chunks():
            yield chunk(opening)
            await asyncio.wait_for(websocket.first_audio.wait(), timeout=2)
            yield chunk(tail)
            yield chunk(None, finish_reason="stop")

        create = AsyncMock(return_value=FakeModelStream(chunks()))
        llm = SimpleNamespace(
            model_name="gpt-4.1", max_tokens=1024,
            root_async_client=SimpleNamespace(chat=SimpleNamespace(
                completions=SimpleNamespace(create=create),
            )),
        )
        with patch(
            "app.RealtimeVoice.elevenlabs_tts.websockets.connect",
            return_value=FakeElevenLabsConnection(socket),
        ):
            result = await LLMFactory(memory=Memory()).aura_invoker(
                system_prompt="Use the voice block.", llm=llm, query="Why is the fan running?",
                llm_provider="openai", agent_type="aura", tools=[], history=[],
                voice_pipeline=pipeline,
            )
            await asyncio.wait_for(pipeline.close(), timeout=2)

        self.assertTrue(create.await_args.kwargs["stream"])
        self.assertEqual(result["output"], opening + tail)
        self.assertEqual(result["usage"]["total_tokens"], 10)
        self.assertEqual(
            websocket.messages[-1]["payload"]["transcript"],
            "Your fan cools the CPU. Keep the vents clear.",
        )

    async def test_audio_arrives_before_voice_close_tag_or_model_completion(self):
        websocket = FakeWebSocket()
        socket = FakeElevenLabsSocket([{"is_final": True}])
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-1", chat_id="chat-1",
            settings=voice_settings(),
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)
        with patch(
            "app.RealtimeVoice.elevenlabs_tts.websockets.connect",
            return_value=FakeElevenLabsConnection(socket),
        ):
            on_text = pipeline.start_iteration(iteration=0, can_call_tools=True)
            self.assertIsNotNone(on_text)
            await asyncio.wait_for(socket.initialized.wait(), timeout=2)
            self.assertEqual(websocket.messages, [])
            on_text("<aura_voi")
            on_text("ce_response>Your fan speeds up")
            self.assertEqual(len(socket.sent_messages), 1)
            on_text(" when it gets hot. Check")
            await asyncio.wait_for(websocket.first_audio.wait(), timeout=2)
            self.assertEqual(socket.sent_messages[1]["inputs"][0]["text"],
                             "Your fan speeds up when it gets hot. ")
            self.assertTrue(socket.sent_messages[1]["flush"])
            self.assertFalse(any(message.get("close_socket") for message in socket.sent_messages))
            on_text(" the vents</aura_voice_")
            on_text("response> Written answer only.")
            await pipeline.handle_iteration({
                "iteration": 0, "has_tool_calls": False,
                "text": "<aura_voice_response>Your fan speeds up when it gets hot. "
                        "Check the vents</aura_voice_response> Written answer only.",
            })
            await asyncio.wait_for(pipeline.close(), timeout=2)

        self.assertEqual(socket.sent_messages[2]["inputs"][0]["text"], "Check the vents ")
        self.assertEqual(socket.sent_messages[-1], {"close_socket": True})
        payloads = [message["payload"] for message in websocket.messages]
        self.assertEqual(
            [payload["event"] for payload in payloads],
            ["response.start", "audio.delta", "audio.done", "response.done"],
        )
        self.assertEqual(payloads[-1]["transcript"], "Your fan speeds up when it gets hot. Check the vents")
        self.assertEqual(len({payload["response_id"] for payload in payloads}), 1)

    async def test_missing_closing_tag_drops_tail_and_terminates_started_audio(self):
        websocket = FakeWebSocket()
        socket = FakeElevenLabsSocket([{"is_final": True}])
        pipeline = RealtimeVoicePipeline(
            websocket=websocket, task_id="task-1", chat_id="chat-1",
            settings=voice_settings(),
        )
        await pipeline.start()
        self.addAsyncCleanup(pipeline.abort)
        with patch(
            "app.RealtimeVoice.elevenlabs_tts.websockets.connect",
            return_value=FakeElevenLabsConnection(socket),
        ):
            on_text = pipeline.start_iteration(iteration=0, can_call_tools=False)
            self.assertIsNotNone(on_text)
            text = "<aura_voice_response>The fan is running. Unfinished"
            on_text(text)
            await asyncio.wait_for(websocket.first_audio.wait(), timeout=2)
            await pipeline.handle_iteration({"iteration": 0, "text": text, "has_tool_calls": False})
            await asyncio.wait_for(pipeline.close(), timeout=2)

        self.assertEqual(len(socket.sent_messages), 2)
        self.assertEqual(websocket.messages[-1]["payload"]["event"], "response.error")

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
        self.assertIsNone(pipeline.start_iteration(iteration=1, can_call_tools=True))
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
