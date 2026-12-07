import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from google.genai import types as gemini_types
from openai.types.chat import ChatCompletionChunk

from langchain_core.tools import StructuredTool
from pydantic import BaseModel

from app.Context.Store.memory import InMemoryContextStore
from app.LLM.llm_factory import LLMFactory
from app.LLM.memory import Memory
from app.LLM.model_bridge.anthropic import anthropic_message_formater, invoke_anthropic_messages
from app.LLM.model_bridge.gemini import (
    DUMMY_THOUGHT_SIGNATURE,
    gemini_message_formater,
    gemini_response_formater,
    gemini_tool_formater,
    invoke_gemini_generate_content,
)
from app.LLM.model_bridge.openai import (
    invoke_openai_chat_completions,
    invoke_openai_responses,
    openai_message_formater,
    openai_response_formater,
)
from app.Types.agent_types import LLMConfig, RecentInteraction


HISTORY = [
    {
        "role": "user",
        "content": [{"type": "text", "text": "Take a screenshot."}],
    },
    {
        "role": "assistant",
        "content": [
            {"type": "text", "text": "I will capture it."},
            {
                "type": "tool_call",
                "tool_call_id": "call_1",
                "name": "screenshot",
                "input": {},
            },
        ],
    },
    {
        "role": "tool",
        "tool_call_id": "call_1",
        "tool_name": "screenshot",
        "is_error": False,
        "content": [
            {
                "type": "image",
                "media_type": "image/png",
                "image_url": "data:image/png;base64,abc",
            },
            {"type": "text", "text": "{\"success\": true}"},
        ],
    },
]


class WeatherInput(BaseModel):
    location: str


class Dumpable:
    def __init__(self, value):
        self.value = value

    def model_dump(self, exclude_none=True):
        if not exclude_none:
            return dict(self.value)
        return {key: value for key, value in self.value.items() if value is not None}


class ProviderMessageFormatterTests(unittest.TestCase):
    def test_openai_models_derive_their_agent_task_api_mode(self):
        self.assertEqual(
            LLMConfig(provider="openai", model_name="gpt-4.1").openai_api_mode,
            "chat_completions",
        )
        self.assertEqual(
            LLMConfig(
                provider="openai", model_name="gpt-5.6-terra"
            ).openai_api_mode,
            "responses",
        )

    def test_anthropic_converts_tool_call_and_rich_result(self):
        messages = anthropic_message_formater(HISTORY)

        self.assertEqual(messages[1]["content"][1]["type"], "tool_use")
        self.assertEqual(messages[1]["content"][1]["id"], "call_1")
        self.assertEqual(messages[2]["role"], "user")
        tool_result = messages[2]["content"][0]
        self.assertEqual(tool_result["type"], "tool_result")
        self.assertEqual(tool_result["content"][0]["type"], "image")
        self.assertEqual(tool_result["content"][0]["source"]["data"], "abc")

    def test_openai_uses_chat_completion_tool_messages(self):
        messages = openai_message_formater(HISTORY, system_prompt="Be helpful.")

        self.assertEqual(messages[0], {"role": "system", "content": "Be helpful."})
        assistant = messages[2]
        self.assertEqual(assistant["tool_calls"][0]["id"], "call_1")
        self.assertEqual(
            json.loads(assistant["tool_calls"][0]["function"]["arguments"]),
            {},
        )
        self.assertEqual(messages[3]["role"], "tool")
        self.assertEqual(messages[3]["tool_call_id"], "call_1")
        self.assertEqual(messages[4]["role"], "user")
        self.assertEqual(messages[4]["content"][1]["type"], "image_url")

    def test_openai_file_data_uses_complete_data_url(self):
        messages = openai_message_formater(
            [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "media_type": "application/pdf",
                            "document_url": "data:application/pdf;base64,PDF_DATA",
                        }
                    ],
                }
            ]
        )

        self.assertEqual(
            messages[0]["content"][0]["file"]["file_data"],
            "data:application/pdf;base64,PDF_DATA",
        )

    def test_gemini_uses_function_parts_and_import_signature(self):
        contents = gemini_message_formater(HISTORY)

        function_part = contents[1]["parts"][1]
        self.assertEqual(function_part["function_call"]["name"], "screenshot")
        self.assertEqual(
            function_part["thought_signature"],
            DUMMY_THOUGHT_SIGNATURE,
        )
        response = contents[2]["parts"][0]["function_response"]
        self.assertEqual(response["id"], "call_1")
        self.assertEqual(response["parts"][0]["inline_data"]["data"], "abc")

    def test_gemini_tool_schema_uses_json_schema(self):
        tool = StructuredTool.from_function(
            name="weather",
            description="Get weather for a location.",
            func=lambda location: location,
            args_schema=WeatherInput,
        )
        formatted = gemini_tool_formater([tool])
        declaration = formatted[0]["function_declarations"][0]

        self.assertEqual(declaration["name"], "weather")
        self.assertEqual(
            declaration["parameters_json_schema"]["properties"]["location"]["type"],
            "string",
        )


class AuraInvokerTests(unittest.IsolatedAsyncioTestCase):
    def test_preflight_normalization_does_not_append_a_query_message(self):
        history = [
            {
                "role": "user",
                "content": [{"type": "text", "text": "Latest query from the client"}],
            }
        ]

        canonical, _native = LLMFactory._normalize_aura_conversation(
            history=history,
            user_message=None,
            provider="openai",
            system_prompt="Compress older context.",
        )

        self.assertEqual(canonical, history)

    async def test_openai_native_tool_loop_returns_final_output(self):
        first_response = SimpleNamespace(
            model="gpt-4.1",
            usage=Dumpable(
                {
                    "prompt_tokens": 10,
                    "completion_tokens": 5,
                    "total_tokens": 15,
                }
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="tool_calls",
                    message=Dumpable(
                        {
                            "role": "assistant",
                            "content": "I will check.",
                            "tool_calls": [
                                {
                                    "id": "call_weather",
                                    "type": "function",
                                    "function": {
                                        "name": "weather",
                                        "arguments": "{\"location\":\"Paris\"}",
                                    },
                                }
                            ],
                        }
                    ),
                )
            ],
        )
        final_response = SimpleNamespace(
            model="gpt-4.1",
            usage=Dumpable(
                {
                    "prompt_tokens": 20,
                    "completion_tokens": 7,
                    "total_tokens": 27,
                }
            ),
            choices=[
                SimpleNamespace(
                    finish_reason="stop",
                    message=Dumpable(
                        {
                            "role": "assistant",
                            "content": "Paris is 18C.",
                        }
                    ),
                )
            ],
        )
        create = AsyncMock(side_effect=[first_response, final_response])
        fake_llm = SimpleNamespace(
            model_name="gpt-4.1",
            max_tokens=1024,
            root_async_client=SimpleNamespace(
                chat=SimpleNamespace(
                    completions=SimpleNamespace(create=create),
                )
            ),
        )

        async def weather(location: str):
            return {"success": True, "temperature": 18, "location": location}

        tool = StructuredTool.from_function(
            name="weather",
            description="Get weather for a location.",
            coroutine=weather,
            func=lambda location: None,
            args_schema=WeatherInput,
        )
        factory = LLMFactory(memory=Memory())
        iteration_callback = AsyncMock()

        result = await factory.aura_invoker(
            system_prompt="Use tools when needed.",
            llm=fake_llm,
            query="Weather in Paris?",
            llm_provider="openai",
            agent_type="aura",
            tools=[tool],
            history=[],
            iteration_callback=iteration_callback,
            recent_interactions=[],
        )

        self.assertEqual(result["output"], "Paris is 18C.")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(len(result["intermediate_steps"]), 1)
        self.assertEqual(result["usage"]["total_tokens"], 42)
        first_user = next(
            message for message in create.await_args_list[0].kwargs["messages"]
            if message["role"] == "user"
        )
        self.assertTrue(first_user["content"][0]["text"].startswith("query: "))
        second_request = create.await_args_list[1].kwargs
        self.assertEqual(second_request["messages"][-1]["role"], "tool")
        self.assertEqual(
            second_request["messages"][-1]["tool_call_id"],
            "call_weather",
        )
        self.assertTrue(
            any(message.tool_calls for message in factory.memory.messages)
        )
        self.assertEqual(iteration_callback.await_count, 2)
        first_iteration = iteration_callback.await_args_list[0].args[0]
        final_iteration = iteration_callback.await_args_list[1].args[0]
        self.assertEqual(first_iteration["iteration"], 0)
        self.assertEqual(first_iteration["text"], "I will check.")
        self.assertTrue(first_iteration["has_tool_calls"])
        self.assertEqual(first_iteration["tool_names"], ["weather"])
        self.assertEqual(final_iteration["iteration"], 1)
        self.assertEqual(final_iteration["text"], "Paris is 18C.")
        self.assertFalse(final_iteration["has_tool_calls"])

    async def test_openai_responses_tool_loop_preserves_reasoning_items(self):
        first_response = SimpleNamespace(
            model="gpt-5.6-terra",
            status="completed",
            incomplete_details=None,
            usage=Dumpable(
                {"input_tokens": 12, "output_tokens": 6, "total_tokens": 18}
            ),
            output=[
                Dumpable(
                    {
                        "id": "rs_1",
                        "type": "reasoning",
                        "encrypted_content": "encrypted-reasoning",
                        "summary": [],
                    }
                ),
                Dumpable(
                    {
                        "id": "fc_1",
                        "type": "function_call",
                        "call_id": "call_weather",
                        "name": "weather",
                        "arguments": '{"location":"Paris"}',
                        "status": "completed",
                    }
                ),
            ],
        )
        final_response = SimpleNamespace(
            model="gpt-5.6-terra",
            status="completed",
            incomplete_details=None,
            usage=Dumpable(
                {"input_tokens": 22, "output_tokens": 8, "total_tokens": 30}
            ),
            output=[
                Dumpable(
                    {
                        "id": "msg_1",
                        "type": "message",
                        "role": "assistant",
                        "status": "completed",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "Paris is 18C.",
                                "annotations": [],
                            }
                        ],
                    }
                )
            ],
        )
        create = AsyncMock(side_effect=[first_response, final_response])
        fake_llm = SimpleNamespace(
            model_name="gpt-5.6-terra",
            max_tokens=1024,
            root_async_client=SimpleNamespace(
                responses=SimpleNamespace(create=create),
            ),
        )

        async def weather(location: str):
            return {"success": True, "temperature": 18, "location": location}

        tool = StructuredTool.from_function(
            name="weather",
            description="Get weather for a location.",
            coroutine=weather,
            func=lambda location: None,
            args_schema=WeatherInput,
        )
        factory = LLMFactory(memory=Memory())

        recent = [
            RecentInteraction(user_message='Open "Display"', assistant_message="Open Settings.\nSelect Display."),
            RecentInteraction(user_message="Earlier question", assistant_message="First … last."),
        ]
        history = [{"role": "user", "content": "Earlier message in this chat."}]
        store = InMemoryContextStore()
        with patch("app.LLM.llm_factory.context_store", store):
            result = await factory.aura_invoker(
                system_prompt="Use tools when needed.",
                llm=fake_llm,
                query="Weather in Paris?",
                llm_provider="openai",
                agent_type="aura",
                tools=[tool],
                history=history,
                screenshot={"data": "abc", "capture_id": "capture-1"},
                reasoning_effort="low",
                task_id="recent-interactions-test",
                recent_interactions=recent,
            )

        self.assertEqual(result["output"], "Paris is 18C.")
        self.assertEqual(result["iterations"], 2)
        self.assertEqual(result["usage"]["total_tokens"], 48)
        first_request = create.await_args_list[0].kwargs
        self.assertEqual(first_request["instructions"], "Use tools when needed.")
        self.assertEqual(first_request["reasoning"], {"effort": "low"})
        user_input = next(
            item
            for item in reversed(first_request["input"])
            if item.get("type") == "message" and item.get("role") == "user"
        )
        self.assertEqual(first_request["input"][0]["content"], [
            {"type": "input_text", "text": "Earlier message in this chat."}
        ])
        block, screenshot_metadata, screenshot, _, query = user_input["content"]
        header, entries = block["text"].split("\n\n", 1)
        self.assertEqual(block["type"], "input_text")
        self.assertEqual(header, "This are the past 10 **recent interactions across chats (oldest first)**")
        self.assertIn("First … last.", entries)
        self.assertEqual(json.loads(entries), [interaction.model_dump() for interaction in recent])
        self.assertIn('"capture_id": "capture-1"', screenshot_metadata["text"])
        self.assertEqual(screenshot["type"], "input_image")
        self.assertTrue(query["text"].startswith("query: Weather in Paris?"))
        snapshot = await store.get("recent-interactions-test:aura")
        self.assertIsNotNone(snapshot)
        self.assertNotIn(header, json.dumps(snapshot.canonical_messages))
        self.assertEqual(first_request["tools"][0]["name"], "weather")
        self.assertNotIn("function", first_request["tools"][0])

        second_input = create.await_args_list[1].kwargs["input"]
        self.assertEqual(sum(
            part.get("text", "").startswith(header)
            for item in second_input if item.get("role") == "user"
            for part in item["content"]
        ), 1)
        self.assertTrue(
            any(item.get("type") == "reasoning" for item in second_input)
        )
        self.assertTrue(
            any(item.get("type") == "function_call" for item in second_input)
        )
        tool_output = next(
            item for item in second_input if item.get("type") == "function_call_output"
        )
        self.assertEqual(tool_output["call_id"], "call_weather")

    async def test_context_limit_retries_with_current_chat_and_query_only(self):
        final_response = SimpleNamespace(
            model="gpt-4.1",
            usage=None,
            choices=[SimpleNamespace(
                finish_reason="stop",
                message=Dumpable({"role": "assistant", "content": "Open Settings."}),
            )],
        )
        create = AsyncMock(side_effect=[ValueError("context_length_exceeded"), final_response])
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        llm = SimpleNamespace(model_name="gpt-4.1", max_tokens=1024, root_async_client=client)

        result = await LLMFactory(memory=Memory()).aura_invoker(
            system_prompt="Keep continuity.",
            llm=llm,
            query="Where should I go next?",
            llm_provider="openai",
            agent_type="aura",
            history=[{"role": "user", "content": "Help me find Display settings."}],
            recent_interactions=[RecentInteraction(user_message="Another chat", assistant_message="Background")],
            compression_enabled=False,
        )

        self.assertEqual(result["output"], "Open Settings.")
        first, second = (call.kwargs["messages"] for call in create.await_args_list)
        self.assertEqual(first[:-1], second[:-1])
        self.assertIn(
            "This are the past 10 **recent interactions across chats (oldest first)**",
            first[-1]["content"][0]["text"],
        )
        self.assertEqual(first[-1]["content"][1:], second[-1]["content"])


class NativeSpeechStreamTests(unittest.IsolatedAsyncioTestCase):
    async def test_openai_chat_reassembles_tool_deltas_and_usage(self):
        def chunk(choices, **metadata):
            return ChatCompletionChunk.model_validate({
                "id": "chunk-1", "model": "gpt-4.1", "created": 1,
                "object": "chat.completion.chunk", "choices": choices, **metadata,
            })

        stream = MagicMock()
        stream.__aenter__.return_value = stream
        stream.__aiter__.return_value = [
            chunk([{"index": 0, "delta": {"content": "I will check."}}]),
            chunk([{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "type": "function", "id": "call_1",
                "function": {"name": "weather", "arguments": '{"city":"'},
            }]}}]),
            chunk([{"index": 0, "finish_reason": "tool_calls", "delta": {"tool_calls": [{
                "index": 0, "function": {"arguments": 'Paris"}'},
            }]}}]),
            chunk([], usage={"prompt_tokens": 3, "completion_tokens": 9, "total_tokens": 12}),
        ]
        llm = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            create=AsyncMock(return_value=stream),
        )))
        deltas = []
        response = await invoke_openai_chat_completions(
            llm=llm, model="gpt-4.1", messages=[], tools=[], max_tokens=100,
            on_text=deltas.append,
        )
        parsed = openai_response_formater(response)

        self.assertEqual(deltas, ["I will check."])
        self.assertEqual(parsed["tool_calls"], [{
            "type": "tool_call", "tool_call_id": "call_1", "name": "weather",
            "input": {"city": "Paris"},
        }])
        self.assertEqual(parsed["usage"]["total_tokens"], 12)

    async def test_openai_responses_forwards_only_visible_text_deltas(self):
        final = SimpleNamespace(status="completed", output=["native output"])
        stream = MagicMock()
        stream.__aenter__.return_value = stream
        stream.__aiter__.return_value = [
            SimpleNamespace(type="response.output_text.delta", delta="Hello."),
            SimpleNamespace(type="response.function_call_arguments.delta", delta="Tool input"),
            SimpleNamespace(type="response.reasoning_summary_text.delta", delta="Reasoning"),
            SimpleNamespace(type="response.completed", response=final),
        ]
        create = AsyncMock(return_value=stream)
        llm = SimpleNamespace(responses=SimpleNamespace(create=create))
        deltas = []

        response = await invoke_openai_responses(
            llm=llm, model="gpt-5.6-terra", instructions="", input_items=[],
            tools=[], max_tokens=100, on_text=deltas.append,
        )

        self.assertEqual(deltas, ["Hello."])
        self.assertIs(response, final)
        self.assertTrue(create.await_args.kwargs["stream"])

    async def test_anthropic_stream_preserves_the_final_native_message(self):
        async def text_stream():
            yield "Hello"
            yield " there."

        final = SimpleNamespace(content=["native tool call"])
        stream = SimpleNamespace(
            text_stream=text_stream(), get_final_message=AsyncMock(return_value=final),
        )
        context = MagicMock()
        context.__aenter__.return_value = stream
        llm = SimpleNamespace(messages=SimpleNamespace(stream=lambda **kwargs: context))
        deltas = []

        response = await invoke_anthropic_messages(
            llm=llm, model="claude", system_prompt="", messages=[],
            tools=[], max_tokens=100, on_text=deltas.append,
        )

        self.assertEqual(deltas, ["Hello", " there."])
        self.assertIs(response, final)

    async def test_gemini_stream_keeps_tool_signatures_and_excludes_thought_text(self):
        def chunk(*parts, **metadata):
            return gemini_types.GenerateContentResponse(
                candidates=[gemini_types.Candidate(
                    content=gemini_types.Content(role="model", parts=list(parts)), **metadata,
                )],
            )

        async def chunks():
            yield chunk(gemini_types.Part(text="Private reasoning", thought=True))
            yield chunk(gemini_types.Part(text="Hello"))
            yield chunk(gemini_types.Part(text=" there."))
            yield chunk(gemini_types.Part(
                function_call=gemini_types.FunctionCall(name="weather", args={"city": "Paris"}),
                thought_signature=b"signature",
            ), finish_reason="STOP")
            yield gemini_types.GenerateContentResponse(
                usage_metadata=gemini_types.GenerateContentResponseUsageMetadata(
                    prompt_token_count=3, candidates_token_count=9, total_token_count=12,
                ),
            )

        create_stream = AsyncMock(return_value=chunks())
        llm = SimpleNamespace(aio=SimpleNamespace(models=SimpleNamespace(
            generate_content_stream=create_stream,
        )))
        deltas = []

        response = await invoke_gemini_generate_content(
            llm=llm, model="gemini", system_prompt="", contents=[],
            tools=[], max_tokens=100, on_text=deltas.append,
        )
        parsed = gemini_response_formater(response)

        self.assertEqual(deltas, ["Hello", " there."])
        self.assertEqual(parsed["text"], "Hello there.")
        self.assertEqual(parsed["tool_calls"][0]["input"], {"city": "Paris"})
        self.assertEqual(parsed["native_message"].parts[-1].thought_signature, b"signature")
        self.assertEqual(parsed["usage"]["total_tokens"], 12)


if __name__ == "__main__":
    unittest.main()
