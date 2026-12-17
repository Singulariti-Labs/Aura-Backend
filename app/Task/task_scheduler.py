"""Application service joining portable coordination with local execution."""

import asyncio
import logging
from functools import partial
from typing import Iterable, Optional

from asyncpg import Pool
from fastapi import WebSocket

from app.DB.Queries.task import create_task, update_task_status
from app.Task.TaskCoordinator import (
    AdmissionResult,
    RejectionReason,
    TaskCoordinator,
    TaskStatus,
    task_coordinator,
)
from app.Task.task_manager import (
    TaskControlState,
    TaskManager,
    TaskRunnerFactory,
    task_manager,
)
from app.api.websocket_utils import send_ws_message


logger = logging.getLogger(__name__)
TASK_STATUS_WRITE_TIMEOUT_SECONDS = 60


class TaskScheduler:
    """Admit, queue, execute, and clean up tasks in one server process.

    The scheduler is deliberately backend-neutral. It depends only on the
    ``TaskCoordinator`` contract, with local runners and WebSockets for either backend.
    """

    def __init__(
        self,
        coordinator: TaskCoordinator,
        runtime_manager: TaskManager,
    ):
        self.coordinator = coordinator
        self.runtime_manager = runtime_manager
        self._finalizing: dict[str, asyncio.Task[bool]] = {}

    async def submit(
        self,
        *,
        task_id: str,
        user_id: str,
        chat_id: str,
        query: str,
        websocket: WebSocket,
        pool: Pool,
        runner_factory: TaskRunnerFactory,
        emit_status: bool = True,
        compression_trigger: Optional[str] = None,
        client_task_id: Optional[str] = None,
        compression_id: Optional[str] = None,
    ) -> AdmissionResult:
        """Reserve a chat, persist the task, and start it when eligible."""

        if task_id in self._finalizing:
            return AdmissionResult(
                accepted=False,
                reason=RejectionReason.DUPLICATE_TASK_ID,
                conflicting_task_id=task_id,
            )

        admission = await self.coordinator.submit_task(
            task_id=task_id,
            user_id=user_id,
            chat_id=chat_id,
        )
        if not admission.accepted:
            return admission

        try:
            state = self.runtime_manager.register_task(
                task_id,
                websocket=websocket,
                pool=pool,
                user_id=user_id,
                chat_id=chat_id,
                runner_factory=runner_factory,
                emit_status=emit_status,
                compression_trigger=compression_trigger,
                client_task_id=client_task_id,
                compression_id=compression_id,
            )
        except Exception:
            finish_result = await self.coordinator.finish_task(
                task_id=task_id,
                terminal_status=TaskStatus.FAILED,
            )
            await self._start_promoted(finish_result.promoted_task_ids)
            raise

        state.awaiting_promotion = admission.status == TaskStatus.QUEUED
        try:
            async with state.status_lock:
                await create_task(
                    pool=pool,
                    task_id=task_id,
                    chat_id=chat_id,
                    query=query,
                    user_id=user_id,
                    status=admission.status.value,
                )
        except (Exception, asyncio.CancelledError):
            self.runtime_manager.remove_task(task_id)
            await self.finalize(task_id, TaskStatus.FAILED)
            raise

        if state.cancelled or self.runtime_manager.get_state_or_none(task_id) is not state:
            return admission

        if admission.status == TaskStatus.RUNNING:
            try:
                self._start_runner(task_id)
            except Exception:
                logger.exception("Failed to start admitted task %s", task_id)
                await self.finalize(task_id, TaskStatus.FAILED)
                raise
        elif emit_status:
            metadata = await self.coordinator.get_task(task_id)
            if metadata is not None and metadata.status == TaskStatus.QUEUED:
                await self._notify_status(
                    websocket=websocket,
                    task_id=task_id,
                    chat_id=chat_id,
                    status="queued",
                    message="Task is queued and will start when capacity is available",
                )

        return admission

    def _start_runner(self, task_id: str) -> None:
        """Observe the runner's outcome even if it is cancelled before its first instruction."""
        task = self.runtime_manager.start_task(task_id)
        task.add_done_callback(partial(self._runner_finished, task_id))

    def _runner_finished(self, task_id: str, runner: asyncio.Task) -> None:
        """Translate a runner outcome into the task's terminal transition."""
        try:
            status = runner.result() or TaskStatus.COMPLETED
        except asyncio.CancelledError:
            status = TaskStatus.CANCELLED
        except Exception:
            logger.exception("Task runner failed task_id=%s", task_id)
            status = TaskStatus.FAILED

        state = self.runtime_manager.get_state_or_none(task_id)
        if state is not None and state.task is runner:
            self._schedule_finalization(
                task_id,
                status,
                cancel_message="Task was cancelled" if runner.cancelled() else None,
            )

    async def finalize(
        self,
        task_id: str,
        terminal_status: TaskStatus,
    ) -> bool:
        """Wait for terminal cleanup without propagating caller cancellation to it."""

        if not terminal_status.is_terminal:
            raise ValueError("finalize requires a terminal task status")

        return await asyncio.shield(self._schedule_finalization(task_id, terminal_status))

    def _schedule_finalization(
        self,
        task_id: str,
        terminal_status: TaskStatus,
        *,
        cancel_message: str | None = None,
    ) -> asyncio.Task[bool]:
        """Share one cleanup task across runner completion, cancellation, and disconnect."""
        existing = self._finalizing.get(task_id)
        if existing is not None:
            return existing

        cleanup = asyncio.create_task(
            self._finish_task(task_id, terminal_status, cancel_message),
            name=f"agent-task-cleanup:{task_id}",
        )
        self._finalizing[task_id] = cleanup
        cleanup.add_done_callback(partial(self._finalization_finished, task_id))
        return cleanup

    def _finalization_finished(self, task_id: str, cleanup: asyncio.Task[bool]) -> None:
        """Release the cleanup task reference and report any unexpected failure."""
        self._finalizing.pop(task_id, None)
        if not cleanup.cancelled() and (failure := cleanup.exception()) is not None:
            logger.error("Task cleanup failed task_id=%s", task_id, exc_info=failure)

    async def _finish_task(
        self, task_id: str, terminal_status: TaskStatus, cancel_message: str | None
    ) -> bool:
        """Release request data and capacity before waiting for the database status write."""
        state = self.runtime_manager.remove_task(task_id)
        pool = state.dbpool if state is not None else None
        status_lock = state.status_lock if state is not None else None
        cancellation_notice = None
        if state is not None:
            if cancel_message and not state.connection_closed:
                cancellation_notice = self._notify_cancelled(task_id, state, cancel_message)
            if state.context_ids:
                from app.Context.Store.factory import context_store

                for context_id in state.context_ids:
                    try:
                        await context_store.delete(context_id)
                    except Exception:
                        logger.exception("Could not delete task context %s", context_id)
                state.context_ids.clear()
        del state

        finish_result = await self.coordinator.finish_task(
            task_id=task_id,
            terminal_status=terminal_status,
        )
        cleanup_work = [self._start_promoted(finish_result.promoted_task_ids)]
        if pool is not None and status_lock is not None:
            cleanup_work.append(self._persist_status(pool, task_id, terminal_status, status_lock))
        if cancellation_notice is not None:
            cleanup_work.append(cancellation_notice)
        await asyncio.gather(*cleanup_work)
        return finish_result.finished

    async def cancel(self, task_id: str, user_id: str) -> bool:
        """Cancel an owned queued or running task."""

        metadata = await self.coordinator.get_task(task_id)
        if metadata is None or metadata.user_id != user_id:
            return False

        state = self.runtime_manager.get_state_or_none(task_id)
        if state is None:
            # A Redis reservation may belong to another worker.
            return False

        if metadata.status == TaskStatus.QUEUED or state.task is None:
            state.cancelled = True
            await asyncio.shield(self._schedule_finalization(
                task_id, TaskStatus.CANCELLED, cancel_message="Queued task was cancelled"
            ))
            return True

        self.runtime_manager.cancel_task(task_id)
        return True

    async def pause(self, task_id: str, user_id: str) -> bool:
        """Pause an owned running task at its next cooperative checkpoint."""

        metadata = await self.coordinator.get_task(task_id)
        if (
            metadata is None
            or metadata.user_id != user_id
            or metadata.status != TaskStatus.RUNNING
        ):
            return False
        return await self.runtime_manager.pause_task(task_id)

    async def resume(self, task_id: str, user_id: str) -> bool:
        """Resume an owned running task."""

        metadata = await self.coordinator.get_task(task_id)
        if (
            metadata is None
            or metadata.user_id != user_id
            or metadata.status != TaskStatus.RUNNING
        ):
            return False
        return await self.runtime_manager.resume_task(task_id)

    async def provide_input(self, task_id: str, user_id: str, data) -> bool:
        """Route client input only when task ownership is valid."""

        if not await self.coordinator.is_owned_by(task_id, user_id):
            return False
        try:
            self.runtime_manager.provide_input(task_id, data)
        except KeyError:
            return False
        return True

    async def disconnect(self, websocket: WebSocket) -> None:
        """Cancel every task on the socket and give their cleanups a shared grace period."""

        task_ids = self.runtime_manager.mark_websocket_closed(websocket)
        running_tasks: set[asyncio.Task] = set()

        for task_id in task_ids:
            metadata = await self.coordinator.get_task(task_id)
            state = self.runtime_manager.get_state_or_none(task_id)
            if metadata is None or state is None:
                continue

            if metadata.status == TaskStatus.QUEUED or state.task is None:
                self._schedule_finalization(task_id, TaskStatus.CANCELLED)
                continue

            self.runtime_manager.cancel_task(task_id)
            running_tasks.add(state.task)

        loop = asyncio.get_running_loop()
        deadline = loop.time() + 2
        pending_runners = set()
        if running_tasks:
            _, pending_runners = await asyncio.wait(running_tasks, timeout=2)

        cleanups = {self._finalizing[task_id] for task_id in task_ids if task_id in self._finalizing}
        pending_cleanups = set()
        if cleanups:
            _, pending_cleanups = await asyncio.wait(
                cleanups, timeout=max(0, deadline - loop.time())
            )
        if pending_runners or pending_cleanups:
            logger.warning(
                "Disconnected tasks still stopping runners=%d cleanups=%d",
                len(pending_runners), len(pending_cleanups),
            )

    async def _start_promoted(self, task_ids: Iterable[str]) -> None:
        """Start promoted tasks in order after checking their owners are still active."""
        for task_id in task_ids:
            metadata = await self.coordinator.get_task(task_id)
            state = self.runtime_manager.get_state_or_none(task_id)

            if metadata is None:
                continue

            if state is None or state.connection_closed or state.cancelled:
                self._schedule_finalization(task_id, TaskStatus.CANCELLED)
                continue

            if not state.awaiting_promotion:
                continue
            state.awaiting_promotion = False
            async with state.status_lock:
                if not self._can_start_promoted(task_id, state):
                    continue
                await self._write_status(state.dbpool, task_id, TaskStatus.RUNNING)
            if not self._can_start_promoted(task_id, state):
                continue
            if state.emit_status:
                await self._notify_status(
                    websocket=state.websocket,
                    task_id=task_id,
                    chat_id=metadata.chat_id,
                    status="processing",
                    message="Task left the queue and is starting",
                )
            if not self._can_start_promoted(task_id, state):
                continue
            try:
                self._start_runner(task_id)
            except Exception:
                logger.exception("Failed to start promoted task %s", task_id)
                self._schedule_finalization(task_id, TaskStatus.FAILED)

    def _can_start_promoted(self, task_id: str, state: TaskControlState) -> bool:
        """Recheck ownership after waits that allow a cancellation or disconnect."""
        return (
            self.runtime_manager.get_state_or_none(task_id) is state
            and not state.cancelled
            and not state.connection_closed
        )

    async def _persist_status(
        self, pool: Pool, task_id: str, status: TaskStatus, lock: asyncio.Lock
    ) -> None:
        """Write the terminal status after any earlier status write for this task."""
        async with lock:
            await self._write_status(pool, task_id, status)

    async def _write_status(self, pool: Pool | None, task_id: str, status: TaskStatus) -> None:
        """Bound status persistence so a database stall cannot hold a promotion indefinitely."""
        if pool is not None:
            try:
                async with asyncio.timeout(TASK_STATUS_WRITE_TIMEOUT_SECONDS):
                    await update_task_status(pool=pool, task_id=task_id, status=status.value)
            except Exception:
                logger.exception("Could not persist task status task_id=%s status=%s", task_id, status.value)

    async def _notify_cancelled(self, task_id: str, state: TaskControlState, message: str) -> None:
        """Notify the client when a task is cancelled before its runner can reply."""
        if state.emit_status:
            await self._notify_status(
                websocket=state.websocket,
                task_id=task_id,
                chat_id=state.chat_id,
                status="cancelled",
                message=message,
            )
        elif state.websocket is not None:
            response_task_id = state.client_task_id or task_id
            trigger = state.compression_trigger or "manual"
            try:
                await send_ws_message(
                    state.websocket,
                    type="compression",
                    task_id=response_task_id,
                    chat_id=state.chat_id,
                    compression_id=state.compression_id,
                    payload={
                        "type": "compression",
                        "schema_version": 1,
                        "compression_id": state.compression_id,
                        "task_id": response_task_id,
                        "chat_id": state.chat_id,
                        "status": "failed",
                        "trigger": trigger,
                        "trigger_reason": trigger,
                        "message": "Context compression was cancelled",
                        "error": {
                            "code": "COMPRESSION_CANCELLED",
                            "message": "Context compression was cancelled",
                        },
                    },
                )
            except Exception:
                logger.debug("Could not send cancellation for task %s", task_id, exc_info=True)

    async def _notify_status(
        self,
        *,
        websocket: Optional[WebSocket],
        task_id: str,
        chat_id: str | None,
        status: str,
        message: str,
    ) -> None:
        """Best-effort status delivery used by scheduler transitions."""

        if websocket is None:
            return
        try:
            await send_ws_message(
                websocket,
                type="aura_status",
                task_id=task_id,
                chat_id=chat_id,
                payload={
                    "message": message,
                    "status": status,
                },
            )
        except Exception:
            logger.debug(
                "Could not deliver scheduler status for task %s",
                task_id,
                exc_info=True,
            )


task_scheduler = TaskScheduler(task_coordinator, task_manager)
