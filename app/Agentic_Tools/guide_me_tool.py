"""Send an Aura guide step to the connected desktop client."""

import json
import logging
from typing import Any, Optional

from app.DB.Queries.agent_event import create_agent_event
from app.LLM.memory import Memory
from app.Task.task_manager import ClientToolResponseTimeoutError, task_manager
from app.api.websocket_utils import send_ws_message
from app.helper import update_memory


logger = logging.getLogger(__name__)


class GuideMeToolExecutor:
    """Deliver a single visible step and wait only for its render acknowledgment."""

    def __init__(self, task_id: str, chat_id: str, memory: Optional[Memory] = None):
        self.task_id = task_id
        self.chat_id = chat_id
        self.memory = memory

    async def execute(
        self, *, input_params: dict[str, Any], tool_call_id: Optional[str]
    ) -> dict[str, Any]:
        """Use the standard task-scoped request/response flow for the overlay."""
        task_state = task_manager.get_state(self.task_id)
        call_id = tool_call_id
        try:
            call_id = await send_ws_message(
                websocket=task_state.websocket,
                type="client_tool_request",
                task_id=self.task_id,
                chat_id=self.chat_id,
                payload={
                    "tool": "guide_me",
                    "tool_call_id": tool_call_id,
                    "input": input_params,
                    "coming_from": "guide_me_tool_func/server",
                },
            )
            try:
                await create_agent_event(
                    pool=task_state.dbpool,
                    task_id=self.task_id,
                    role="tool",
                    message_type="client_tool_request",
                    tool="guide_me",
                    payload={"tool_call_id": call_id, "input": input_params},
                    seq=task_state.get_next_seq(),
                )
            except Exception:
                # The step may already be visible even when event logging fails.
                logger.exception("Unable to record guide request task_id=%s", self.task_id)
            response = await task_manager.wait_for_tool_response(self.task_id, call_id)
            result = self._read_acknowledgment(response)
        except ClientToolResponseTimeoutError:
            result = {
                "success": False, "status": "timeout",
                "output": "The desktop client did not acknowledge the guide step.",
            }
        except Exception:
            logger.exception("Unable to deliver guide step task_id=%s", self.task_id)
            result = {
                "success": False, "status": "error",
                "output": "The desktop guide step could not be delivered.",
            }

        if self.memory is not None:
            update_memory(
                role="tool", name="guide_me", tool_call_id=call_id,
                content=json.dumps(result), memory=self.memory,
            )
        return result

    @staticmethod
    def _read_acknowledgment(response: dict[str, Any]) -> dict[str, Any]:
        """Trust the expected status only; drawing success says nothing about the user action."""
        payload = response.get("payload")
        if response.get("type") == "client_tool_response" and isinstance(payload, dict):
            result = payload.get("result")
            if payload.get("tool") == "guide_me" and isinstance(result, dict):
                status = result.get("status")
                if result.get("success") is True and status == "displayed":
                    return {"success": True, "status": "displayed", "output": "Guide step displayed."}
                if result.get("success") is False and status == "stale_capture":
                    return {
                        "success": False, "status": "stale_capture",
                        "output": "The screenshot has changed. Capture a fresh screenshot before retrying.",
                    }
                if result.get("success") is False and status == "error":
                    return {
                        "success": False, "status": "error",
                        "output": "The desktop client could not display the guide step.",
                    }
        return {
            "success": False, "status": "invalid_response",
            "output": "The desktop client returned an invalid guide step acknowledgment.",
        }
