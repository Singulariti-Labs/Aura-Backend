import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from pydantic import ValidationError

from app.Agentic_Tools.screenshot_tool import ScreenshotToolExecutor
from app.Agents.agent import Agent
from app.LLM.memory import Memory
from app.LLM.model_bridge.common import build_user_message
from app.Task.task_manager import task_manager
from app.Tools.guide_me import GuideMeTool
from app.Types.agent_types import GuideMeToolInput, LLMConfig, SystemInfo


class GuideInputTests(unittest.TestCase):
    def test_accepts_caption_only_and_preserves_shape_aliases(self):
        self.assertEqual(GuideMeToolInput(caption="Open the menu").annotations, [])
        shapes = [
            {"shape": "circle", "center": [25, 30], "radius": 12},
            {"shape": "box", "bounds": [10, 20, 40, 50]},
            {"shape": "arrow", "from": [25, 30], "to": [50, 75]},
        ]
        step = GuideMeToolInput(capture_id="cap-1", annotations=shapes)
        self.assertEqual(step.model_dump(mode="json", by_alias=True)["annotations"], shapes)

    def test_rejects_invalid_or_unanchored_steps(self):
        cases = [
            {"voice": {"text": "Click Save."}},
            {"caption": "  "},
            {"caption": "Click Save", "voice": {"text": "  "}},
            {"caption": "Click Save", "voice": {"text": "Say this", "audio": "unexpected"}},
            {"annotations": [{"shape": "circle", "center": [2, 3], "radius": 5}]},
        ]
        for shape in (
            {"shape": "circle", "center": [2, -3], "radius": 5},
            {"shape": "circle", "center": [2, 3], "radius": 0},
            {"shape": "circle", "center": [2, 3.5], "radius": 5},
            {"shape": "box", "bounds": [20, 30, 20, 40]},
            {"shape": "arrow", "from": [0, 2], "to": [0, 2]},
            {"shape": "arrow", "from": [True, 2], "to": [0, 3]},
            {"shape": "polygon", "points": []},
        ):
            cases.append({"capture_id": "cap-1", "annotations": [shape]})
        for case in cases:
            with self.subTest(case=case), self.assertRaises(ValidationError):
                GuideMeToolInput.model_validate(case)

    def test_capture_metadata_labels_only_the_corresponding_image(self):
        message = build_user_message(query="Where do I click?", screenshot=[
            "old-client-image",
            {"data": "new-client-image", "mime_type": "image/jpeg", "capture_id": "cap-2",
             "resolution": {"width": 800, "height": 600}},
        ])
        old_image, metadata, image = message["content"][:3]
        self.assertEqual(old_image["type"], "image")
        self.assertEqual(json.loads(metadata["text"].split(": ", 1)[1]), {
            "capture_id": "cap-2", "width": 800, "height": 600,
        })
        self.assertEqual(image["image_url"], "data:image/jpeg;base64,new-client-image")


class ClientToolSocket:
    """Respond synchronously to verify requests are registered before send."""

    def __init__(self, result):
        self.state = SimpleNamespace()
        self.result = result
        self.messages = []

    async def send_json(self, message):
        self.messages.append(message)
        request = message["payload"]
        task_manager.provide_input(message["task_id"], {
            "type": "client_tool_response",
            "payload": {"tool": request["tool"], "tool_call_id": request["tool_call_id"],
                        "result": self.result},
        })


class GuideClientToolTests(unittest.IsolatedAsyncioTestCase):
    def connect(self, result):
        task_id = "test-guide-client-tool"
        socket = ClientToolSocket(result)
        task_manager.create_task(task_id, websocket=socket, pool=None)
        self.addCleanup(task_manager.remove_task, task_id)
        return task_id, socket

    @patch("app.Agentic_Tools.guide_me_tool.create_agent_event", new_callable=AsyncMock)
    async def test_tool_delivers_overlay_and_voice_using_registered_request(self, create_event):
        task_id, socket = self.connect({"success": True, "status": "displayed"})
        tool = GuideMeTool(task_id, "chat-1").to_tool()
        step = {
            "capture_id": "capture-1",
            "annotations": [{"shape": "arrow", "from": [12, 20], "to": [400, 500]}],
            "caption": "Drag here",
            "voice": {"text": "Drag the loop here."},
        }
        acknowledgment = await tool.ainvoke({
            "type": "tool_call", "name": "guide_me", "id": "call-1", "args": step,
        })
        message, = socket.messages
        self.assertEqual(message["type"], "client_tool_request")
        self.assertEqual(message["chat_id"], "chat-1")
        self.assertEqual(message["payload"]["tool"], "guide_me")
        self.assertEqual(message["payload"]["tool_call_id"], "call-1")
        self.assertEqual(message["payload"]["input"], step)
        self.assertEqual(json.loads(acknowledgment.content)["status"], "displayed")
        create_event.assert_awaited_once()

    @patch("app.Agentic_Tools.guide_me_tool.create_agent_event", new_callable=AsyncMock)
    async def test_stale_acknowledgment_is_a_structured_failure(self, _create_event):
        task_id, _ = self.connect({"success": False, "status": "stale_capture"})
        result = await GuideMeTool(task_id, "chat-1").to_tool().ainvoke({"caption": "Try this"})
        self.assertFalse(result["success"])
        self.assertEqual(result["status"], "stale_capture")

    @patch("app.Agentic_Tools.screenshot_tool.create_agent_event", new_callable=AsyncMock)
    async def test_screenshot_falls_back_to_request_id_for_overlay_mapping(self, _create_event):
        task_id, socket = self.connect({"image_base64": "screenshot-bytes"})
        executor = ScreenshotToolExecutor(None, task_id, "chat-1", Memory())
        result = await executor.capture_screenshot()
        self.assertTrue(result["success"])
        self.assertEqual(result["capture_id"], socket.messages[0]["payload"]["tool_call_id"])
        self.assertEqual(result["image_base64"], "screenshot-bytes")

    async def test_aura_omits_chat_message_when_step_is_displayed(self):
        task_id, _ = self.connect({"success": True, "status": "displayed"})
        tools = MagicMock()
        capture = {"capture_id": "capture-1", "data": "base64-image"}
        with (
            patch("app.Agents.agent.Tools", return_value=tools),
            patch("app.Agents.agent.LLMFactory.create_llm", return_value=object()),
            patch("app.Agents.agent.buildAuraSystemPrompt", return_value="Prompt"),
            patch("app.Agents.agent.create_realtime_voice_pipeline", new_callable=AsyncMock, return_value=None),
            patch("app.Agents.agent.send_ws_message", new_callable=AsyncMock) as send,
        ):
            agent = Agent(
                query="Next walkthrough step",
                payload={"client_capabilities": ["guide_me"], "option": "smart"},
                task_id=task_id, chat_id="chat-1", screenshot=[capture],
                system_info=SystemInfo(os="windows", version="11", workspace="app", cwd="app"),
                llm=LLMConfig(provider="openai", model_name="gpt-4.1"),
            )
            agent.llm_factory.aura_invoker = AsyncMock(return_value={
                "output": "", "messages": [], "guide_step_displayed": True,
            })
            await agent.invoke()

        tools.get_conversation_tools.assert_called_once_with(guide_me_supported=True)
        self.assertEqual(agent.screenshot, ["base64-image"])
        self.assertEqual(agent.llm_factory.aura_invoker.await_args.kwargs["screenshot"], [capture])
        self.assertNotIn("aura_message", [message.kwargs["type"] for message in send.await_args_list])
        self.assertEqual(send.await_args.kwargs["payload"]["status"], "completed")
