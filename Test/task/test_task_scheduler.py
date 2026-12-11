import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from app.Context.Store.memory import InMemoryContextStore
from app.Task.TaskCoordinator.config import TaskCoordinatorSettings
from app.Task.TaskCoordinator.memory import InMemoryTaskCoordinator
from app.Task.TaskCoordinator.models import TaskStatus
from app.Task.task_manager import TaskManager
from app.Task.task_scheduler import TaskScheduler


class _FakeWebSocket:
    def __init__(self):
        self.state = SimpleNamespace()


class TaskSchedulerLifecycleTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        settings = TaskCoordinatorSettings(
            backend="memory",
            max_running_per_user=1,
            max_running_per_instance=1,
            max_queued_per_instance=10,
        )
        self.coordinator = InMemoryTaskCoordinator(settings)
        self.runtime_manager = TaskManager()
        self.scheduler = TaskScheduler(
            self.coordinator,
            self.runtime_manager,
        )
        self.websocket = _FakeWebSocket()
        self.pool = object()

    async def test_terminal_cleanup_promotes_and_starts_next_task(self):
        first_started = asyncio.Event()
        second_started = asyncio.Event()
        second_release = asyncio.Event()

        async def first_runner():
            terminal_status = TaskStatus.COMPLETED
            first_started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                terminal_status = TaskStatus.CANCELLED
            finally:
                await self.scheduler.finalize("task-1", terminal_status)

        async def second_runner():
            second_started.set()
            try:
                await second_release.wait()
            finally:
                await self.scheduler.finalize(
                    "task-2",
                    TaskStatus.COMPLETED,
                )

        with (
            patch(
                "app.Task.task_scheduler.create_task",
                new_callable=AsyncMock,
            ),
            patch(
                "app.Task.task_scheduler.update_task_status",
                new_callable=AsyncMock,
                return_value=True,
            ) as update_status,
            patch(
                "app.Task.task_scheduler.send_ws_message",
                new_callable=AsyncMock,
            ),
        ):
            first = await self.scheduler.submit(
                task_id="task-1",
                user_id="user-1",
                chat_id="chat-1",
                query="first",
                websocket=self.websocket,
                pool=self.pool,
                runner_factory=first_runner,
            )
            second = await self.scheduler.submit(
                task_id="task-2",
                user_id="user-1",
                chat_id="chat-2",
                query="second",
                websocket=self.websocket,
                pool=self.pool,
                runner_factory=second_runner,
            )

            self.assertEqual(first.status, TaskStatus.RUNNING)
            self.assertEqual(second.status, TaskStatus.QUEUED)
            await asyncio.wait_for(first_started.wait(), timeout=1)

            self.assertTrue(
                await self.scheduler.cancel("task-1", "user-1")
            )
            await asyncio.wait_for(second_started.wait(), timeout=1)

            self.assertIsNone(
                self.runtime_manager.get_state_or_none("task-1")
            )
            self.assertEqual(
                (await self.coordinator.get_task("task-2")).status,
                TaskStatus.RUNNING,
            )

            second_task = self.runtime_manager.get_state("task-2").task
            second_release.set()
            await asyncio.wait_for(second_task, timeout=1)

            self.assertEqual(await self.coordinator.running_count(), 0)
            self.assertEqual(await self.coordinator.queued_count(), 0)
            self.assertIsNone(
                self.runtime_manager.get_state_or_none("task-2")
            )

            status_values = [
                call.kwargs["status"]
                for call in update_status.await_args_list
            ]
            self.assertIn(TaskStatus.CANCELLED.value, status_values)
            self.assertIn(TaskStatus.RUNNING.value, status_values)
            self.assertIn(TaskStatus.COMPLETED.value, status_values)

    async def test_queued_task_can_be_cancelled_without_starting(self):
        release_running = asyncio.Event()
        queued_started = asyncio.Event()

        async def running_runner():
            try:
                await release_running.wait()
            finally:
                await self.scheduler.finalize(
                    "running",
                    TaskStatus.COMPLETED,
                )

        async def queued_runner():
            queued_started.set()

        with (
            patch(
                "app.Task.task_scheduler.create_task",
                new_callable=AsyncMock,
            ),
            patch(
                "app.Task.task_scheduler.update_task_status",
                new_callable=AsyncMock,
                return_value=True,
            ),
            patch(
                "app.Task.task_scheduler.send_ws_message",
                new_callable=AsyncMock,
            ) as send,
        ):
            await self.scheduler.submit(
                task_id="running",
                user_id="user-1",
                chat_id="chat-1",
                query="running",
                websocket=self.websocket,
                pool=self.pool,
                runner_factory=running_runner,
            )
            await self.scheduler.submit(
                task_id="queued",
                user_id="user-1",
                chat_id="chat-2",
                query="queued",
                websocket=self.websocket,
                pool=self.pool,
                runner_factory=queued_runner,
                emit_status=False,
                compression_trigger="preflight",
                client_task_id="source-task",
                compression_id="queued",
            )

            self.assertFalse(
                await self.scheduler.cancel("queued", "another-user")
            )
            self.assertTrue(
                await self.scheduler.cancel("queued", "user-1")
            )
            self.assertFalse(queued_started.is_set())
            self.assertIsNone(await self.coordinator.get_task("queued"))
            self.assertIsNone(
                self.runtime_manager.get_state_or_none("queued")
            )
            compression_call = next(
                call
                for call in send.await_args_list
                if call.kwargs.get("type") == "compression"
            )
            self.assertEqual(
                compression_call.kwargs["payload"]["trigger"],
                "preflight",
            )
            self.assertEqual(compression_call.kwargs["task_id"], "source-task")
            self.assertEqual(compression_call.kwargs["compression_id"], "queued")
            self.assertEqual(
                compression_call.kwargs["payload"]["compression_id"],
                "queued",
            )

            running_task = self.runtime_manager.get_state("running").task
            release_running.set()
            await asyncio.wait_for(running_task, timeout=1)

    async def test_cancelling_before_runner_starts_releases_slot_and_request(self):
        first_entered = asyncio.Event()
        second_started = asyncio.Event()
        request_released = asyncio.Event()

        async def first_runner():
            first_entered.set()
            return TaskStatus.COMPLETED

        async def second_runner():
            second_started.set()
            return TaskStatus.COMPLETED

        async def save_status(*, pool, task_id, status):
            if task_id == "early" and status == TaskStatus.CANCELLED.value:
                request_released.set()

        with (
            patch("app.Task.task_scheduler.create_task", new=AsyncMock()),
            patch("app.Task.task_scheduler.update_task_status", side_effect=save_status),
            patch("app.Task.task_scheduler.send_ws_message", new=AsyncMock()) as send,
        ):
            await self.scheduler.submit(
                task_id="early", user_id="user-1", chat_id="chat-1", query="first",
                websocket=self.websocket, pool=self.pool, runner_factory=first_runner,
            )
            await self.scheduler.submit(
                task_id="next", user_id="user-1", chat_id="chat-2", query="second",
                websocket=self.websocket, pool=self.pool, runner_factory=second_runner,
            )
            self.assertTrue(await self.scheduler.cancel("early", "user-1"))
            await asyncio.wait_for(request_released.wait(), timeout=1)
            await asyncio.wait_for(second_started.wait(), timeout=1)
            self.assertFalse(first_entered.is_set())
            self.assertIsNone(self.runtime_manager.get_state_or_none("early"))
            self.assertIsNone(await self.coordinator.get_task("early"))
            self.assertTrue(any(
                call.kwargs["task_id"] == "early" and call.kwargs["payload"]["status"] == "cancelled"
                for call in send.await_args_list
            ))
            await self.scheduler.finalize("next", TaskStatus.COMPLETED)

    async def test_finalization_releases_context_and_promotes_even_if_status_write_stalls(self):
        first_status_write = asyncio.Event()
        release_status_write = asyncio.Event()
        next_started = asyncio.Event()
        next_release = asyncio.Event()
        store = InMemoryContextStore()
        await store.save("first-context", object())

        async def first_runner():
            return TaskStatus.COMPLETED

        async def next_runner():
            next_started.set()
            await next_release.wait()
            return TaskStatus.COMPLETED

        async def save_status(*, pool, task_id, status):
            if task_id == "first":
                first_status_write.set()
                await release_status_write.wait()
                raise RuntimeError("status database unavailable")

        with (
            patch("app.Context.Store.factory.context_store", store),
            patch("app.Task.task_scheduler.create_task", new=AsyncMock()),
            patch("app.Task.task_scheduler.update_task_status", side_effect=save_status) as save,
            patch("app.Task.task_scheduler.send_ws_message", new=AsyncMock()),
        ):
            await self.scheduler.submit(
                task_id="first", user_id="user-1", chat_id="chat-1", query="first",
                websocket=self.websocket, pool=self.pool, runner_factory=first_runner,
            )
            self.runtime_manager.register_context("first", "first-context")
            await self.scheduler.submit(
                task_id="next", user_id="user-1", chat_id="chat-2", query="second",
                websocket=self.websocket, pool=self.pool, runner_factory=next_runner,
            )
            await asyncio.wait_for(first_status_write.wait(), timeout=1)
            waiter = asyncio.create_task(self.scheduler.finalize("first", TaskStatus.COMPLETED))
            await asyncio.sleep(0)
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter

            try:
                await asyncio.wait_for(next_started.wait(), timeout=1)
                self.assertIsNone(await store.get("first-context"))
                self.assertIsNone(self.runtime_manager.get_state_or_none("first"))
                self.assertIsNone(await self.coordinator.get_task("first"))
            finally:
                release_status_write.set()
                next_release.set()

            with self.assertLogs("app.Task.task_scheduler", level="ERROR"):
                self.assertTrue(await self.scheduler.finalize("first", TaskStatus.COMPLETED))
            self.assertEqual(
                sum(call.kwargs["task_id"] == "first" for call in save.await_args_list), 1
            )
            await self.scheduler.finalize("next", TaskStatus.COMPLETED)

    async def test_disconnect_releases_running_and_queued_tasks_while_status_writes_wait(self):
        running_started = asyncio.Event()
        both_writes_started = asyncio.Event()
        release_writes = asyncio.Event()
        cancelled_ids = set()

        async def running_runner():
            running_started.set()
            await asyncio.Event().wait()

        async def queued_runner():
            self.fail("The queued task started after its client disconnected")

        async def save_status(*, pool, task_id, status):
            if status == TaskStatus.CANCELLED.value:
                cancelled_ids.add(task_id)
                if len(cancelled_ids) == 2:
                    both_writes_started.set()
                await release_writes.wait()

        with (
            patch("app.Task.task_scheduler.create_task", new=AsyncMock()),
            patch("app.Task.task_scheduler.update_task_status", side_effect=save_status),
            patch("app.Task.task_scheduler.send_ws_message", new=AsyncMock()),
        ):
            await self.scheduler.submit(
                task_id="running", user_id="user-1", chat_id="chat-1", query="first",
                websocket=self.websocket, pool=self.pool, runner_factory=running_runner,
            )
            await self.scheduler.submit(
                task_id="queued", user_id="user-1", chat_id="chat-2", query="second",
                websocket=self.websocket, pool=self.pool, runner_factory=queued_runner,
            )
            await asyncio.wait_for(running_started.wait(), timeout=1)
            disconnect = asyncio.create_task(self.scheduler.disconnect(self.websocket))
            try:
                await asyncio.wait_for(both_writes_started.wait(), timeout=1)
                self.assertEqual(cancelled_ids, {"running", "queued"})
                self.assertEqual(self.runtime_manager.task_ids_for_websocket(self.websocket), ())
                self.assertEqual(await self.coordinator.running_count(), 0)
                self.assertEqual(await self.coordinator.queued_count(), 0)
            finally:
                release_writes.set()
                await asyncio.wait_for(disconnect, timeout=1)
