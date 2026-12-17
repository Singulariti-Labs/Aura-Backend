"""Run with fakeredis[lua] or set TEST_TASK_REDIS_URL for a real Redis."""
import asyncio
import os
import unittest
from uuid import uuid4

from app.Task.TaskCoordinator import (
    RejectionReason, TaskCoordinatorSettings, TaskStatus, create_task_coordinator,
)


class RedisCoordinatorTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        url = os.getenv("TEST_TASK_REDIS_URL")
        if not url:
            try:
                from fakeredis import FakeServer, FakeAsyncRedis
                import lupa
            except ImportError:
                self.skipTest("Install fakeredis[lua] or set TEST_TASK_REDIS_URL")
            server = FakeServer()
        settings = TaskCoordinatorSettings(
            backend="redis", redis_namespace="test:" + uuid4().hex,
            redis_url=url or "redis://localhost", max_running_per_user=1,
            max_running_per_instance=2, max_queued_per_instance=2,
        )
        def worker():
            if url:
                instance = create_task_coordinator(settings)
            else:
                from app.Task.TaskCoordinator.redis_backend import RedisTaskCoordinator
                client = FakeAsyncRedis(server=server, decode_responses=True)
                instance = RedisTaskCoordinator(settings, client=client)
            self.addAsyncCleanup(instance.close)
            self.addAsyncCleanup(instance._call, "close")
            return instance
        self.a, self.b = worker(), worker()

    async def submit(self, worker, task, user="u", chat=None):
        return await worker.submit_task(task_id=task, user_id=user, chat_id=chat or task)

    async def finish(self, worker, task):
        return await worker.finish_task(task_id=task, terminal_status=TaskStatus.COMPLETED)

    async def test_atomic_chat_and_task_reservation(self):
        results = await asyncio.gather(
            self.submit(self.a, "1", chat="same"), self.submit(self.b, "2", chat="same")
        )
        self.assertEqual(sum(r.accepted for r in results), 1)
        rejected = next(r for r in results if not r.accepted)
        self.assertEqual(rejected.reason, RejectionReason.CHAT_ALREADY_RUNNING)
        duplicate = await self.submit(self.b, rejected.conflicting_task_id)
        self.assertEqual(duplicate.reason, RejectionReason.DUPLICATE_TASK_ID)

    async def test_remote_release_promotes_only_on_owning_worker(self):
        await self.submit(self.a, "1")
        self.assertTrue(await self.b.is_owned_by("1", "u"))
        self.assertEqual((await self.submit(self.b, "2")).status, TaskStatus.QUEUED)
        self.assertFalse((await self.finish(self.b, "1")).finished)
        self.assertEqual((await self.finish(self.a, "1")).promoted_task_ids, ())
        self.assertEqual(await self.b._call("poll"), ["2"])
        self.assertEqual(await self.b.running_count(), 1)
        self.assertEqual(await self.b.queued_count(), 0)
        self.assertEqual(await self.b._call("renew", "2", "missing"), ["missing"])

    async def test_capacity_and_fair_promotion(self):
        for task, user in zip("1234", "abac"):
            await self.submit(self.a, task, user)
        self.assertEqual((await self.submit(self.a, "5")).reason, RejectionReason.QUEUE_FULL)
        self.assertEqual((await self.finish(self.a, "2")).promoted_task_ids, ("4",))
        self.assertEqual((await self.finish(self.a, "1")).promoted_task_ids, ("3",))
        self.assertFalse((await self.finish(self.a, "1")).finished)
        await self.finish(self.a, "3")
        await self.finish(self.a, "4")
        self.assertEqual(await self.a.client.exists(*self.a.keys), 0)

    async def test_expired_worker(self):
        await self.submit(self.a, "1")
        await self.a.client.zadd(self.a.keys[3], {"1": 0})
        self.assertEqual((await self.submit(self.b, "2", chat="1")).status, TaskStatus.RUNNING)
        self.assertIsNone(await self.a.get_task("1"))

    async def test_scheduler_starts_queued_runner_on_its_own_worker(self):
        from unittest.mock import patch
        from app.Task.task_manager import TaskManager
        from app.Task.task_scheduler import TaskScheduler

        scheduler = TaskScheduler(self.b, TaskManager())
        await self.b.start(scheduler)
        started = asyncio.Event()

        async def runner():
            started.set()
            await asyncio.Event().wait()

        with (
            patch("app.Task.task_scheduler.create_task"),
            patch("app.Task.task_scheduler.update_task_status", return_value=True),
        ):
            await self.submit(self.a, "1")
            admission = await scheduler.submit(
                task_id="2", user_id="u", chat_id="2", query="test",
                websocket=object(), pool=object(), runner_factory=runner, emit_status=False,
            )
            self.assertEqual(admission.status, TaskStatus.QUEUED)
            self.assertFalse(await scheduler.cancel("1", "u"))
            await self.finish(self.a, "1")
            await asyncio.wait_for(started.wait(), timeout=4)
            task = scheduler.runtime_manager.get_state("2").task
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
            await scheduler.finalize("2", TaskStatus.CANCELLED)
            self.assertIsNone(await self.b.get_task("2"))
