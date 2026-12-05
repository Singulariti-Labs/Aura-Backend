# Aura Realtime Voice

`RealtimeVoice` is a passive output pipeline for the user-facing Aura
conversation layer. It uses ElevenLabs Text-to-Dialogue with
`eleven_v4_turbo` by default, does not call an LLM, and is never passed to the
Worker Agent.

## Speech policy

When voice is enabled, Aura streams the first model turn and opens its
ElevenLabs connection in parallel. Only assistant text deltas reach the voice
parser. The complete provider response is still used for tools, usage, and
history. Speech eligibility is:

- First iteration: stream its tagged text. Playback that begins before the
  outcome of a tool-enabled turn is known uses `opening`.
- Any later iteration with tool calls: silent, even when it contains text.
- First tool-free reply (including direct chat): speak its tagged text as `final`.

The parser finds the first `<aura_voice_response>` block across chunk
boundaries, sends complete sentences, and sends any remaining text when it
finds the closing tag. If the block is malformed or unclosed, the stream stops
and discards the buffered tail. Sentences already played can have been heard.
On later tool-enabled OpenAI Responses turns, streaming starts when the API
identifies a message as `final_answer`. For other providers or messages without
that signal, the pipeline waits for the completed response to classify the turn.

Regular tool requests and results, Worker Agent output, internal reasoning, and
status and context events do not enter the assistant-text parser.

### Tool narration

To add voice to an Aura tool, declare an optional `voice: ToolVoiceInput` in its
input schema and add the tool name to `VOICE_ENABLED_TOOLS` in `pipeline.py`.
The model supplies plain text in `voice.text`. After a successful tool result,
Aura queues it in the existing TTS pipeline. It respects the same voice and mute
settings as assistant replies. The `<aura_voice_response>` tag remains the
format for regular assistant text.

Audio uses the same event sequence and encoding below. Tool speech carries
`phase: "tool"`, `source: "aura_tool"`, `tool`, and `tool_call_id` on every event.
For `guide_me`, synthesis is queued after the desktop acknowledges the overlay.
See the [guide_me client contract](../Agentic_Tools/GUIDE_ME.md).

## Client protocol

Every message uses the existing task-scoped WebSocket envelope and has type:

```text
aura_voice_response_stream
```

The event order for one utterance is:

```text
response.start
audio.delta (zero or more, ordered by sequence)
audio.done
response.done
```

Audio is base64-encoded signed 16-bit little-endian PCM. The default format is
24 kHz mono. The client should decode and enqueue each `audio.delta` immediately
rather than waiting for `audio.done`.

The provider connection registers one resolved voice, streams the segments as a
single dialogue turn, and flushes the first live sentence to start playback.
Closing the dialogue flushes any remaining text, and the backend reads through
the provider's final marker. `eleven_v4` is also
accepted through configuration, but `eleven_v4_turbo` is the realtime default.

Example audio event:

```json
{
  "type": "aura_voice_response_stream",
  "task_id": "task-123",
  "chat_id": "chat-123",
  "payload": {
    "event": "audio.delta",
    "response_id": "aura-voice-...",
    "phase": "opening",
    "source": "aura_conversation",
    "sequence": 0,
    "audio_base64": "..."
  }
}
```

Failures produce `response.error`. Voice failures are non-critical and never
fail or retry the underlying Aura task.

The server-level feature flag is authoritative. A client can mute one request
without enabling the feature itself by sending:

```json
{"voice": {"enabled": false}}
```

## Security and lifecycle

- Realtime and onboarding voice share the server-side `ELEVENLABS_API_KEY`; it
  is never included in client messages or logs.
- The v4 provider transport uses `/v1/text-to-dialogue/stream-input`, while the
  task-scoped client protocol remains stable.
- Official HTTPS/WSS ElevenLabs endpoints are enforced by default. Custom
  endpoints require an explicit opt-in.
- Text, queue, timeout, and WebSocket message sizes are bounded.
- Markdown code blocks and raw URLs remain visible in chat but are not spoken.
- Audio generation runs concurrently with tools but is drained before the task
  emits its completed status.
- Cancellation aborts audio immediately and propagates to the parent Aura task.

See `.env.example` for all `REALTIME_VOICE_*` settings.
