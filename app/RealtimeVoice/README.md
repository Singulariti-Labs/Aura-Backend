# Aura Realtime Voice

`RealtimeVoice` is a passive output pipeline for the user-facing Aura
conversation layer. It uses ElevenLabs Text-to-Dialogue with
`eleven_v4_turbo` by default, does not call an LLM, and is never passed to the
Worker Agent.

## Speech policy

Aura continues to use complete, non-streaming LLM iterations. After each
iteration, `LLMFactory.aura_invoker` emits structural metadata to the pipeline:

- First iteration with tool calls: speak its tagged text as `opening`.
- Any later iteration with tool calls: silent, even when it contains text.
- First tool-free reply (including direct chat): speak its tagged text as `final`.

TTS uses the first `<aura_voice_response>...</aura_voice_response>` block
and ignores later blocks in the same message. A missing, empty, or malformed
first block produces no audio.

Tool requests, tool results, Worker Agent output, status events, internal
reasoning, and context events never enter this pipeline.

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

The provider connection registers one resolved voice, streams all text segments
as a single dialogue turn, flushes the final segment for short-response latency,
and closes only after ElevenLabs emits its final marker. `eleven_v4` is also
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
