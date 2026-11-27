"""Full-tool worker agent delegated to by the conversational Aura layer."""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any, Optional

from asyncpg import Pool
from langchain_core.language_models.chat_models import BaseChatModel

from app.DB.Queries.agent_event import create_agent_event
from app.LLM.llm_factory import LLMFactory
from app.LLM.memory import Memory
from app.Prompts.aura_new import buildAuraSystemPrompt
from app.Task.task_manager import task_manager
from app.Types.agent_types import AuraConfig, OpenAIApiMode, SystemInfo
from app.api.websocket_utils import send_ws_message

if TYPE_CHECKING:
    from app.Tools.tool_calling import Tools


logger = logging.getLogger(__name__)


class WorkerAgent:
    """Run the existing Aura model/tool loop with the full worker tool set.

    The worker deliberately shares the parent task rather than registering an
    untracked asyncio task. That preserves pause, cancellation, client-tool
    routing, rate-limit accounting, and websocket lifecycle behavior while the
    conversational Aura awaits this internal delegation tool.
    """

    def __init__(
        self,
        *,
        llm: BaseChatModel,
        tools: "Tools",
        memory: Memory,
        task_id: str,
        chat_id: str,
        system_info: Optional[SystemInfo],
        aura_config: Optional[AuraConfig],
        history: Optional[list[dict]],
        llm_provider: Optional[str],
        dbpool: Optional[Pool],
        user_id: Optional[str],
        rate_limit_loop: Optional[Any],
        credential_source: str,
        openai_api_mode: Optional[OpenAIApiMode] = None,
        reasoning_effort: Optional[str] = None,
        attached_files: Optional[list[dict]] = None,
        attached_images: Optional[list[dict]] = None,
        screenshot: Optional[Any] = None,
        max_tokens: int = 128000,
    ) -> None:
        self.llm = llm
        self.tools = tools
        self.memory = memory
        self.task_id = task_id
        self.chat_id = chat_id
        self.system_info = system_info
        self.aura_config = aura_config or AuraConfig()
        self.history = list(history or [])
        self.llm_provider = llm_provider
        self.dbpool = dbpool
        self.user_id = user_id
        self.rate_limit_loop = rate_limit_loop
        self.openai_api_mode = openai_api_mode
        self.reasoning_effort = reasoning_effort
        self.attached_files = list(attached_files or [])
        self.attached_images = list(attached_images or [])
        self.screenshot = screenshot
        self.max_tokens = max_tokens
        self.llm_factory = LLMFactory(
            self.memory,
            rate_limit_pool=self.dbpool,
            user_id=self.user_id,
            rate_limit_loop=self.rate_limit_loop,
            fallback_provider=self.llm_provider,
            fallback_model_name=(
                getattr(self.llm, "model_name", None)
                or getattr(self.llm, "model", None)
            ),
            credential_source=credential_source,
        )

    async def run(self, *, query: str, tool_call_id: Optional[str]) -> dict:
        task_state = task_manager.get_state(self.task_id)
        await task_manager.wait_if_paused(self.task_id)
        if task_state.cancelled:
            raise asyncio.CancelledError()

        await self._notify_started(query=query, tool_call_id=tool_call_id)

        worker_tools = self.tools.get_worker_tools()
        prompt = buildAuraSystemPrompt(
            system_info=self.system_info,
            tools=worker_tools,
            chat_id=self.chat_id,
            task_id=self.task_id,
            config=self.aura_config,
        )
        provider = (
            self.llm_provider
            or self.llm_factory.detect_provider_from_llm(self.llm)
        )

        try:
            result = await self.llm_factory.aura_invoker(
                query=query,
                system_prompt=prompt,
                tools=worker_tools,
                system_info=self.system_info,
                llm=self.llm,
                llm_provider=provider,
                agent_type="worker_agent",
                history=self.history,
                attached_files=self.attached_files,
                attached_images=self.attached_images,
                screenshot=self.screenshot,
                max_tokens=self.max_tokens,
                task_id=self.task_id,
                runtime_task_id=self.task_id,
                chat_id=self.chat_id,
                compression_enabled=self.aura_config.compression,
                openai_api_mode=self.openai_api_mode,
                reasoning_effort=self.reasoning_effort,
            )
            response = {
                "success": True,
                "status": "completed",
                "output": result.get("output") or "",
                "worker": {
                    "provider": result.get("provider"),
                    "model": result.get("model"),
                    "iterations": result.get("iterations"),
                    "usage": result.get("usage"),
                },
            }
            await self._notify_finished(
                tool_call_id=tool_call_id,
                response=response,
            )
            return response
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.exception("Worker agent failed for task_id=%s", self.task_id)
            response = {
                "success": False,
                "status": "failed",
                "output": f"Worker agent failed: {exc}",
            }
            await self._notify_finished(
                tool_call_id=tool_call_id,
                response=response,
            )
            return response

    async def _notify_started(
        self,
        *,
        query: str,
        tool_call_id: Optional[str],
    ) -> None:
        state = task_manager.get_state(self.task_id)
        payload = {
            "query": query,
            "message": "Worker agent started in background",
            "status": "processing",
            "worker": {
                "tool": "worker_agent",
                "tool_call_id": tool_call_id,
            },
        }
        await send_ws_message(
            websocket=state.websocket,
            type="aura_status",
            task_id=self.task_id,
            chat_id=self.chat_id,
            payload=payload,
        )
        if self.dbpool is not None:
            await create_agent_event(
                pool=self.dbpool,
                task_id=self.task_id,
                role="assistant",
                message_type="aura_status",
                tool="worker_agent",
                payload=payload,
                seq=state.get_next_seq(),
            )

    async def _notify_finished(
        self,
        *,
        tool_call_id: Optional[str],
        response: dict,
    ) -> None:
        state = task_manager.get_state(self.task_id)
        payload = {
            "tool": "worker_agent",
            "tool_call_id": tool_call_id,
            "content": {
                "role": "tool",
                "message": response.get("output") or "",
                "status": response.get("status"),
            },
            "coming_from": "worker_agent_tool_func/server",
        }
        await send_ws_message(
            websocket=state.websocket,
            type="server_tool_response",
            task_id=self.task_id,
            chat_id=self.chat_id,
            payload=payload,
        )
        if self.dbpool is not None:
            await create_agent_event(
                pool=self.dbpool,
                task_id=self.task_id,
                role="tool",
                message_type="server_tool_response",
                tool="worker_agent",
                payload=payload,
                seq=state.get_next_seq(),
            )
