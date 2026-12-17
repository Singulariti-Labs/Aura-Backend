"""Redis admission with global user/chat limits and worker-local execution."""

import asyncio
import json
import logging
from pathlib import Path
from uuid import uuid4

from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.redis_config import redis_prefix

from .base import TaskCoordinator
from .models import AdmissionResult, FinishResult, RejectionReason, TaskMetadata, TaskStatus

logger = logging.getLogger(__name__)


class RedisTaskCoordinator(TaskCoordinator):
    def __init__(self, settings, *, client=None):
        self.settings = settings
        self.client = client or Redis.from_url(
            settings.redis_url, decode_responses=True,
            socket_connect_timeout=3, socket_timeout=5,
        )
        self.worker = uuid4().hex
        prefix = redis_prefix(settings.redis_namespace, "tasks")
        self.keys = [prefix + name for name in (
            "registry", "chats", "users", "leases",
            self.worker + ":running", self.worker + ":queue",
        )]
        self.script = self.client.register_script(
            Path(__file__).with_name("coordinate.lua").read_text(encoding="utf-8")
        )
        self._services = []

    async def _call(self, operation, *args):
        s = self.settings
        return await self.script(keys=self.keys, args=[
            operation, self.worker, s.max_running_per_user,
            s.max_running_per_instance, s.max_queued_per_instance, *args,
        ])

    async def submit_task(self, *, task_id, user_id, chat_id):
        ids = [value.strip() for value in (task_id, user_id, chat_id)]
        if not all(ids):
            return AdmissionResult(False, reason=RejectionReason.INVALID_REQUEST)
        result = await self._call("submit", *ids)
        if result[0] == "rejected":
            return AdmissionResult(False, reason=RejectionReason(result[1]),
                                   conflicting_task_id=result[2] if len(result) > 2 else None)
        return AdmissionResult(True, status=TaskStatus(result[0]))

    async def finish_task(self, *, task_id, terminal_status):
        if not terminal_status.is_terminal:
            raise ValueError("finish_task requires a terminal task status")
        result = await self._call("finish", task_id)
        return FinishResult(bool(result[0]), tuple(result[1:]))

    async def get_task(self, task_id):
        raw = await self._call("get", task_id)
        if raw:
            user, chat, status, _ = json.loads(raw)
            return TaskMetadata(task_id, user, chat, TaskStatus(status))
        return None

    async def is_owned_by(self, task_id, user_id):
        task = await self.get_task(task_id)
        return task is not None and task.user_id == user_id

    async def running_count(self):
        return await self.client.scard(self.keys[4])

    async def queued_count(self):
        return await self.client.llen(self.keys[5])

    async def start(self, scheduler):
        await self._call("poll")
        self._services = [
            asyncio.create_task(self._heartbeat(scheduler)),
            asyncio.create_task(self._poll(scheduler)),
        ]

    async def _poll(self, scheduler):
        # Only this worker has the runner factory and WebSocket. Reconcile
        # promotions even if an earlier finish/poll response was lost.
        while True:
            await asyncio.sleep(1)
            try:
                waiting = [key for key, state in scheduler.runtime_manager.tasks.items()
                           if state.awaiting_promotion]
                if waiting:
                    promoted = await self._call("poll", *waiting)
                    if promoted:
                        await scheduler._start_promoted(promoted)
            except Exception:
                logger.exception("Redis task promotion failed")

    async def _heartbeat(self, scheduler):
        # Renew separately so slow database or socket writes cannot stall us.
        loop = asyncio.get_running_loop()
        renewed = loop.time()
        while True:
            await asyncio.sleep(15)
            states = scheduler.runtime_manager.tasks.copy()
            try:
                lost = await self._call("renew", *states)
                renewed = loop.time()
            except Exception:
                logger.exception("Redis task lease renewal failed")
                if loop.time() - renewed < 40:
                    continue
                lost = list(states)
            for task_id in lost:
                state = states[task_id]
                if scheduler.runtime_manager.get_state_or_none(task_id) is state:
                    scheduler.runtime_manager.cancel_task(task_id)
                    if state.task is None:
                        scheduler._schedule_finalization(task_id, TaskStatus.FAILED)

    async def close(self):
        if self._services:
            for service in self._services:
                service.cancel()
            await asyncio.gather(*self._services, return_exceptions=True)
            self._services.clear()
            try:
                await self._call("close")
            except RedisError:
                logger.exception("Redis cleanup failed. Reservations will expire.")
        await self.client.aclose()
