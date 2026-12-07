# `guide_me` desktop client contract

The client advertises `client_capabilities: ["guide_me"]` in its regular Aura
`user_input` payload. Aura can then choose `guide_me` automatically for a request
such as “Show me where to drag this loop.”

## Render one step

Handle the normal task-scoped `client_tool_request` for `payload.tool == "guide_me"`.
The server sends this shape of `payload.input`:

```json
{
  "capture_id": "cap-42",
  "annotations": [
    { "shape": "circle", "center": [110, 200], "radius": 20 },
    { "shape": "box", "bounds": [90, 180, 130, 220] },
    { "shape": "arrow", "from": [110, 200], "to": [740, 210] }
  ],
  "caption": "Drag to Track 1",
  "voice": { "text": "Drag the loop to Track 1." }
}
```

Coordinates and circle radii are in pixels of the image provided to Aura. The
image origin is its upper-left corner. A box uses `[left, top, right, bottom]`.
Retain the capture-to-screen transform when capturing the image, including any
crop, resize, monitor origin, or DPI conversion. Check that the capture still
matches the active target and that the shapes fit its image before drawing.

Place the caption beside its shape where it fits without covering the target.
Accept caption-only instructions with an empty `annotations` list and no
`capture_id`. Replace the previous step with the new one, keeping the overlay
click-through so the user can interact with the app. Put Next and Stop in the
assistant UI. Play tool audio from `aura_voice_response_stream` using its
`tool_call_id` to match the step.

After displaying the step, reply immediately using the same `task_id`, `chat_id`,
and `payload.tool_call_id`:

```json
{
  "type": "client_tool_response",
  "task_id": "task-123",
  "chat_id": "chat-123",
  "payload": {
    "tool": "guide_me",
    "tool_call_id": "guide-step-2",
    "result": { "success": true, "status": "displayed" }
  }
}
```

Use `success: false, status: "stale_capture"` for an unknown, expired, or moved
capture. Use `success: false, status: "error"` for other rendering failures.
The acknowledgment describes rendering. Aura can then speak the step and end
the turn. The client keeps the overlay visible after that turn ends.

## Continue or stop

On **Next**, clear the prior highlight and stop its playback before taking a new
screenshot. Submit a normal Aura request in the same chat with a new task ID,
the capability list, a short continuation such as “Next walkthrough step,” and
the fresh screenshot. Use the existing screenshot object shape with these fields:

```json
{
  "data": "<base64 PNG>",
  "mime_type": "image/png",
  "capture_id": "cap-43",
  "resolution": { "width": 1280, "height": 720 }
}
```

For an Aura-initiated `screenshot` call, return `capture_id` alongside
`image_base64` and `resolution`, or associate the screenshot with the request's
`tool_call_id`. Aura uses that ID as the fallback. On **Stop**, clear the overlay
and stop playback. Cancel any in-flight walkthrough turn using the existing
task cancellation flow.
