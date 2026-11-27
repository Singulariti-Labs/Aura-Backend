"""LangChain-compatible wrapper for the internal worker agent."""

from __future__ import annotations

from typing import Any, Optional, TYPE_CHECKING

from asyncpg import Pool
from langchain_core.language_models.chat_models import BaseChatModel

from app.Agentic_Tools.worker_agent import WorkerAgent
from app.LLM.memory import Memory
from app.Tools.base_tool import BaseTool
from app.Types.agent_types import (
    AuraConfig,
    OpenAIApiMode,
    SystemInfo,
    WorkerAgentToolInput,
)
from app.helper import send_last_assistant_message

if TYPE_CHECKING:
    from app.Tools.tool_calling import Tools


class WorkerAgentTool(BaseTool):
    def __init__(
        self,
        *,
        llm: BaseChatModel,
        tools: "Tools",
        task_id: str,
        chat_id: str,
        memory: Memory,
        system_info: Optional[SystemInfo] = None,
        aura_config: Optional[AuraConfig] = None,
        history: Optional[list[dict]] = None,
        llm_provider: Optional[str] = None,
        dbpool: Optional[Pool] = None,
        user_id: Optional[str] = None,
        rate_limit_loop: Optional[Any] = None,
        credential_source: str = "platform",
        openai_api_mode: Optional[OpenAIApiMode] = None,
        reasoning_effort: Optional[str] = None,
        attached_files: Optional[list[dict]] = None,
        attached_images: Optional[list[dict]] = None,
        screenshot: Optional[Any] = None,
        max_tokens: int = 128000,
    ) -> None:
        super().__init__(
            name="worker_agent",
            description=(
                "Delegate a complex, multi-step task to the full worker agent. "
                "Use it for work requiring multiple dependent tool calls, writes, "
                "commands, browser actions, computer control, or verification. "
                "Pass a complete task brief. The worker runs its tool loop and "
                "returns a final structured result."
            ),
            memory=memory,
            args_schema=WorkerAgentToolInput,
        )
        self.task_id = task_id
        self.chat_id = chat_id
        self.worker = WorkerAgent(
            llm=llm,
            tools=tools,
            memory=memory,
            task_id=task_id,
            chat_id=chat_id,
            system_info=system_info,
            aura_config=aura_config,
            history=history,
            llm_provider=llm_provider,
            dbpool=dbpool,
            user_id=user_id,
            rate_limit_loop=rate_limit_loop,
            credential_source=credential_source,
            openai_api_mode=openai_api_mode,
            reasoning_effort=reasoning_effort,
            attached_files=attached_files,
            attached_images=attached_images,
            screenshot=screenshot,
            max_tokens=max_tokens,
        )

    async def run(self, inputs: WorkerAgentToolInput) -> dict:
        tool_call_id = await send_last_assistant_message(
            memory=self.memory,
            task_id=self.task_id,
            chat_id=self.chat_id,
            tool_name="worker_agent",
        )
        return await self.worker.run(
            query=inputs.query,
            tool_call_id=tool_call_id,
        )
