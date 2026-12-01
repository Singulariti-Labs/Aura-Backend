"""Realtime voice output for user-facing Aura conversation responses.

The package intentionally contains no language model. It accepts completed
conversation-layer text and streams only synthesized audio chunks to the client.
"""

from app.RealtimeVoice.pipeline import (
    RealtimeVoicePipeline,
    create_realtime_voice_pipeline,
)

__all__ = ["RealtimeVoicePipeline", "create_realtime_voice_pipeline"]
