import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import WebSocketDisconnect

from app.Types.agent_types import RecentInteraction
from app.api import websocket_routes


class TaskRequestRecentInteractionsTests(unittest.IsolatedAsyncioTestCase):
    async def run_requests(self, payloads):
        """Run the real WebSocket handler with an inline scheduler and a stub agent."""
        requests = [
            {
                "type": "task_request",
                "chat_id": "chat-1",
                "task_id": f"task-{index}",
                "payload": {"query": "Show me what to do", **payload},
            }
            for index, payload in enumerate(payloads, 1)
        ]
        websocket = SimpleNamespace(
            client=None,
            query_params={"token": "test-token"},
            receive_json=AsyncMock(side_effect=[*requests, WebSocketDisconnect()]),
        )

        async def submit(**request):
            await request["runner_factory"]()
            return SimpleNamespace(accepted=True)

        scheduler = SimpleNamespace(
            submit=AsyncMock(side_effect=submit),
            finalize=AsyncMock(),
            disconnect=AsyncMock(),
        )
        agent = Mock(return_value=SimpleNamespace(invoke=AsyncMock()))
        send = AsyncMock()
        with patch.multiple(
            websocket_routes,
            manager=SimpleNamespace(connect=AsyncMock(), disconnect=Mock()),
            token_verifier=SimpleNamespace(verify=Mock(return_value={"sub": "user"})),
            get_pool=AsyncMock(return_value=object()),
            get_user_by_auth0_id=AsyncMock(return_value={"id": "user-1"}),
            check_rate_limit_for_request=AsyncMock(return_value=SimpleNamespace(allowed=True)),
            task_scheduler=scheduler,
            Agent=agent,
            send_ws_message=send,
        ):
            await websocket_routes.websocket_endpoint(websocket)

        return agent, scheduler, send

    async def test_forwards_recent_interactions_in_order_apart_from_chat_history(self):
        entries = [
            {"user_message": f"Question {number}", "assistant_message": f"Answer … {number}"}
            for number in range(10)
        ]
        history = [{"role": "user", "content": "Earlier chat message"}]
        agent, scheduler, _ = await self.run_requests([
            {"messages": history, "recent_interactions": entries},
            {"recent_interactions": []},
            {},
        ])

        self.assertEqual(scheduler.submit.await_count, 3)
        first, second, third = (call.kwargs for call in agent.call_args_list)
        self.assertEqual(first["history"], history)
        self.assertEqual(first["recent_interactions"], [RecentInteraction(**entry) for entry in entries])
        self.assertEqual(second["recent_interactions"], [])
        self.assertEqual(third["recent_interactions"], [])

    async def test_rejects_malformed_recent_interactions_before_admission(self):
        entry = {"user_message": "Open Settings", "assistant_message": "Press Windows + I."}
        invalid_values = [None, {}, ["wrong shape"], [{"user_message": "Missing reply"}],
                          [{**entry, "assistant_message": 1}], [entry] * 11]
        agent, scheduler, send = await self.run_requests([
            *({"recent_interactions": value} for value in invalid_values),
            {"recent_interactions": [entry]},
        ])

        scheduler.submit.assert_awaited_once()
        agent.assert_called_once()
        errors = [call.kwargs for call in send.await_args_list if call.kwargs["type"] == "error_message"]
        self.assertEqual([error["task_id"] for error in errors], [
            f"task-{index}" for index in range(1, len(invalid_values) + 1)
        ])
        self.assertTrue(all(
            error["payload"]["error_code"] == "INVALID_RECENT_INTERACTIONS" for error in errors
        ))

    async def test_idle_websocket_releases_the_completed_request(self):
        class Request(dict):
            pass

        request_ref = None

        async def receive_json():
            nonlocal request_ref
            if request_ref is not None:
                self.assertIsNone(request_ref())
                raise WebSocketDisconnect()
            request = Request(
                type="task_request",
                chat_id="chat-1",
                task_id="task-1",
                payload={"query": "Describe the screen", "screenshot": {"data": "image"}},
            )
            request_ref = weakref.ref(request)
            return request

        async def submit(**request):
            await request["runner_factory"]()
            return SimpleNamespace(accepted=True)

        websocket = SimpleNamespace(
            client=None, query_params={"token": "test-token"}, receive_json=receive_json
        )
        with patch.multiple(
            websocket_routes,
            manager=SimpleNamespace(connect=AsyncMock(), disconnect=Mock()),
            token_verifier=SimpleNamespace(verify=Mock(return_value={"sub": "user"})),
            get_pool=AsyncMock(return_value=object()),
            get_user_by_auth0_id=AsyncMock(return_value={"id": "user-1"}),
            check_rate_limit_for_request=AsyncMock(return_value=SimpleNamespace(allowed=True)),
            task_scheduler=SimpleNamespace(submit=submit, disconnect=AsyncMock()),
            Agent=lambda **kwargs: SimpleNamespace(invoke=AsyncMock()),
            send_ws_message=AsyncMock(),
        ):
            await websocket_routes.websocket_endpoint(websocket)
