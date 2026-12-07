from types import SimpleNamespace
import unittest
from unittest.mock import AsyncMock, patch

from app.Agentic_Tools.worker_agent import WorkerAgent
from app.LLM.memory import Memory
from app.Tools.tool_calling import Tools
from app.Types.agent_types import AuraConfig, SystemInfo


class _ToolWrapper:
    def __init__(self, name: str):
        self.name = name

    def to_tool(self):
        return SimpleNamespace(name=self.name)


class WorkerToolRegistryTests(unittest.TestCase):
    def test_conversation_registry_is_read_only_and_can_delegate(self):
        tools = object.__new__(Tools)
        expected = {
            "web_search",
            "grep",
            "ls",
            "glob",
            "get_app_context",
            "read_file",
            "screenshot",
            "browser_navigate",
            "browser_snapshot",
            "browser_get_images",
            "browser_vision",
            "read_memory",
            "worker_agent",
        }
        attributes = {
            "web_search_tool": "web_search",
            "grep_tool": "grep",
            "ls_tool": "ls",
            "glob_tool": "glob",
            "get_app_context_tool": "get_app_context",
            "read_file_tool": "read_file",
            "screenshot_tool": "screenshot",
            "guide_me_tool": "guide_me",
            "browser_navigate_tool": "browser_navigate",
            "browser_snapshot_tool": "browser_snapshot",
            "browser_get_images_tool": "browser_get_images",
            "browser_vision_tool": "browser_vision",
            "read_memory_tool": "read_memory",
            "worker_agent_tool": "worker_agent",
        }
        for attribute, name in attributes.items():
            setattr(tools, attribute, _ToolWrapper(name))

        names = {tool.name for tool in tools.get_conversation_tools()}

        self.assertEqual(names, expected)
        self.assertEqual(
            {tool.name for tool in tools.get_conversation_tools(guide_me_supported=True)},
            expected | {"guide_me"},
        )
        self.assertTrue(
            names.isdisjoint(
                {
                    "create_file",
                    "delete_file",
                    "execute_command",
                    "browser_click",
                    "browser_type",
                    "computer_use",
                    "memory_update",
                }
            )
        )

    def test_worker_registry_does_not_include_worker_agent(self):
        tools = object.__new__(Tools)
        tools.get_supervisor_tools = lambda: [
            SimpleNamespace(name="create_file"),
            SimpleNamespace(name="execute_command"),
        ]

        names = {tool.name for tool in tools.get_worker_tools()}

        self.assertEqual(names, {"create_file", "execute_command"})
        self.assertNotIn("worker_agent", names)


class WorkerAgentTests(unittest.IsolatedAsyncioTestCase):
    async def test_worker_reuses_parent_model_and_separate_agent_context(self):
        llm = object()
        worker_tools = [SimpleNamespace(name="create_file")]
        tools = SimpleNamespace(get_worker_tools=lambda: worker_tools)
        worker = WorkerAgent(
            llm=llm,
            tools=tools,
            memory=Memory(),
            task_id="task-1",
            chat_id="chat-1",
            system_info=SystemInfo(
                os="windows",
                version="11",
                workspace="C:/workspace",
                cwd="C:/workspace",
            ),
            aura_config=AuraConfig(),
            history=[],
            llm_provider="openai",
            dbpool=None,
            user_id="user-1",
            rate_limit_loop=None,
            credential_source="platform",
            attached_files=[{"name": "requirements.md"}],
            attached_images=[{"name": "reference.png"}],
            screenshot=["base64-image"],
            max_tokens=4096,
        )
        worker.llm_factory = SimpleNamespace(
            aura_invoker=AsyncMock(
                return_value={
                    "output": "completed",
                    "provider": "openai",
                    "model": "test-model",
                    "iterations": 3,
                    "usage": {},
                }
            ),
            detect_provider_from_llm=lambda _llm: "openai",
        )
        worker._notify_started = AsyncMock()
        worker._notify_finished = AsyncMock()
        task_state = SimpleNamespace(cancelled=False)

        with (
            patch(
                "app.Agentic_Tools.worker_agent.task_manager.get_state",
                return_value=task_state,
            ),
            patch(
                "app.Agentic_Tools.worker_agent.task_manager.wait_if_paused",
                new=AsyncMock(),
            ),
            patch(
                "app.Agentic_Tools.worker_agent.buildAuraSystemPrompt",
                return_value="worker prompt",
            ),
        ):
            result = await worker.run(
                query="Build the project",
                tool_call_id="call-1",
            )

        self.assertTrue(result["success"])
        invocation = worker.llm_factory.aura_invoker.await_args.kwargs
        self.assertIs(invocation["llm"], llm)
        self.assertIs(invocation["tools"], worker_tools)
        self.assertEqual(invocation["agent_type"], "worker_agent")
        self.assertEqual(invocation["runtime_task_id"], "task-1")
        self.assertEqual(invocation["attached_files"], [{"name": "requirements.md"}])
        self.assertEqual(invocation["attached_images"], [{"name": "reference.png"}])
        self.assertEqual(invocation["screenshot"], ["base64-image"])
        self.assertEqual(invocation["max_tokens"], 4096)
        self.assertNotIn("iteration_callback", invocation)


if __name__ == "__main__":
    unittest.main()

