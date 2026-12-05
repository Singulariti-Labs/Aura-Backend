"""Aura's client-side tool for interactive, visual walkthroughs."""

from typing import Optional

from app.Agentic_Tools.guide_me_tool import GuideMeToolExecutor
from app.LLM.memory import Memory
from app.Tools.base_tool import BaseTool, get_current_tool_call_id
from app.Types.agent_types import GuideMeToolInput


GUIDE_ME_DESCRIPTION = (
    "Show and optionally speak one step for the user to perform in their current app. "
    "Use for screen-specific questions such as where to click, what to type, or where to drag, "
    "and when the user continues a walkthrough. Reuse a current screenshot with a capture_id "
    "or call screenshot to obtain one. Use top-left-origin pixel coordinates from that screenshot. "
    "If the target is unclear, send a caption without shapes. For audio use optional voice.text "
    "with one short spoken instruction. The user performs the action. Call once per step."
)


class GuideMeTool(BaseTool):
    """Validate one guide step before passing it to the desktop client."""

    def __init__(self, task_id: str, chat_id: str, memory: Optional[Memory] = None):
        super().__init__(
            name="guide_me",
            description=GUIDE_ME_DESCRIPTION,
            memory=memory,
            args_schema=GuideMeToolInput,
        )
        self.executor = GuideMeToolExecutor(task_id=task_id, chat_id=chat_id, memory=memory)

    async def run(self, inputs: GuideMeToolInput) -> dict:
        """Send the validated client contract using the model's tool call ID."""
        return await self.executor.execute(
            input_params=inputs.model_dump(mode="json", by_alias=True, exclude_none=True),
            tool_call_id=get_current_tool_call_id(),
        )
