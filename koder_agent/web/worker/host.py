"""The web session host: the terminal host's contract, presented as protocol events.

The session flow, the scheduler and every producer of human-input requests
talk to this object exactly as they talk to ``ui.host.TerminalHost``. It owns
presentation and input routing only. Scheduling, tools, permissions, hooks and
persistence stay with their owners; an event sent from here reports what
happened and is never the reason it happened.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager, suppress
from types import SimpleNamespace
from typing import Any

from koder_agent.core.queued_input import (
    QueuedInputEntry,
    QueuedInputManager,
    QueuePhase,
    plan_followup_turns,
)
from koder_agent.core.working_indicator import WAITING_FOR_APPROVAL, working_indicator
from koder_agent.ui.contracts import SectionKind, SectionPhase, UIOwner
from koder_agent.ui.host import TerminalOperationCancelledError
from koder_agent.ui.interactions import InputPort, InputRequest
from koder_agent.ui.panels.approvals import ApprovalPrompt, OptionPrompt, decision_record
from koder_agent.utils.async_tasks import await_owned_task

from ..history import display_user_text, project_history
from ..protocol import clip
from .channel import Channel
from .render import render_ansi
from .stream import WebStream

logger = logging.getLogger(__name__)

IDLE, RUNNING, AWAITING, CANCELLING = "idle", "running", "awaiting_input", "cancelling"
# Messages that change what the session does wait until it accepts input.
_DEFERRED = frozenset({"submit", "interrupt", "queue"})
_PREVIEW_CHARS = 48 * 1024
OPERATION_NOTICE_SECONDS = 0.4


def _prompt_payload(request: InputRequest, details: str | None) -> dict[str, Any]:
    """An input request as data: the same choices and answers the terminal shows."""
    label = request.label
    payload: dict[str, Any] = {"type": "text", "label": str(label), "default": request.default}
    if isinstance(label, OptionPrompt):
        payload = {
            "type": "options",
            "label": str(label),
            "question": label.question,
            "default_index": label.default_index,
            "choices": [
                {
                    "label": choice.label,
                    "value": choice.value,
                    "key": choice.key,
                    "verdict": choice.verdict,
                }
                for choice in label.choices
            ],
        }
    if isinstance(label, ApprovalPrompt):
        preview = label.preview
        payload.update(
            type="approval",
            tool_name=label.tool_name,
            action=label.action,
            target=label.target,
            reason=label.reason,
            rule=label.rule,
            session=label.session,
            persistent=bool(getattr(label, "persistent", True)),
            foreground_agent=label.foreground_agent,
            preview={
                "kind": preview.kind,
                "text": preview.text[:_PREVIEW_CHARS],
                "path": preview.path,
                "old": preview.old[:_PREVIEW_CHARS],
                "new": preview.new[:_PREVIEW_CHARS],
                "patch": preview.patch[:_PREVIEW_CHARS],
            },
            details=clip(details or "", _PREVIEW_CHARS)[0],
        )
    return payload


class WebHost:
    def __init__(
        self,
        prompt: Any,
        channel: Channel,
        *,
        session_id: str,
        queue_manager: QueuedInputManager | None = None,
    ) -> None:
        self.prompt = prompt
        self.channel = channel
        owner = UIOwner(session_id or "local", uuid.uuid4().hex)
        # ``bind_output`` and the session flow read ``state.owner`` only.
        self.state = SimpleNamespace(owner=owner)
        self.queue_manager = queue_manager or QueuedInputManager()
        self.input_port = InputPort(
            session_id=owner.session_id, ui_epoch=owner.epoch, dispatch=self.dispatch_input
        )
        self.buffer = None  # No terminal editor; the flow tolerates its absence.
        self.closed = False
        self.accepting = True
        self.exit_requested = False
        self.history_loaded = False
        self.active_stream: WebStream | None = None
        self._elicitation_handler: Any = None
        self._started = False
        self._ready = False
        self._deferred: list[dict[str, Any]] = []
        self._pump_task: asyncio.Task | None = None
        self._ticker: asyncio.Task | None = None
        self._exit_owner: Any = None
        self._input_waiter: asyncio.Future[str] | None = None
        self._pending_submission: str | None = None
        self._turn_images: list[str] = []
        self._followups: deque[str] = deque()
        self._operation_task: asyncio.Task | None = None
        self._operation_started = 0.0
        self._operation_user_cancelled = False
        self._activity_interrupted = False
        self._activity_failed = False
        self._cancel_intent: str | None = None
        self._cancelling = False
        self._interactions: dict[str, asyncio.Future[str]] = {}
        self._broker_tasks: dict[str, asyncio.Task] = {}
        self._queue_seen: set[str] = set()
        self._removers: list[Any] = []
        self._mode = ""
        self._activity: dict[str, Any] | None = None
        self._turn: dict[str, Any] | None = None
        self._blocks = 0
        self._loop: asyncio.AbstractEventLoop | None = None

    # -- transport -------------------------------------------------------------

    def emit(self, message_type: str, /, **fields: Any) -> None:
        if self.closed:
            return
        self.channel.send({**fields, "type": message_type})

    def _put_block(self, kind: str, **fields: Any) -> str:
        self._blocks += 1
        identity = f"b{self._blocks}-{uuid.uuid4().hex[:8]}"
        self.emit("block", op="put", block={"id": identity, "kind": kind, **fields})
        return identity

    def notify_block(self, text: str, *, level: str = "info") -> None:
        self._put_block("notice", text=text, level=level)

    # -- lifecycle -------------------------------------------------------------

    async def start(self) -> None:
        if self._started or self.closed:
            return
        self._started = True
        self._loop = asyncio.get_running_loop()
        self._removers = [
            self.queue_manager.on_transition(self._queue_changed),
            self.queue_manager.approval_broker.on_change(self._broker_changed),
        ]
        self.queue_manager.approval_broker.activate()
        self._pump_task = asyncio.create_task(self._pump(), name="koder-web-input")
        self._ticker = asyncio.create_task(self._tick(), name="koder-web-activity")
        self._publish_mode()

    def set_exit_owner(self, task: asyncio.Task | None) -> None:
        self._exit_owner = task

    @property
    def elicitation_handler(self):
        if self._elicitation_handler is None:
            if self.closed:
                raise EOFError("Input owner is closed")
            from koder_agent.mcp.elicitation import ElicitationHandler

            self._elicitation_handler = ElicitationHandler(input_port=self.input_port)
        return self._elicitation_handler

    def _fail_waiters(self) -> None:
        waiters = [self._input_waiter, *self._interactions.values()]
        for waiter in waiters:
            if waiter is not None and not waiter.done():
                waiter.set_exception(EOFError("Session is closing"))

    def request_exit(self) -> None:
        """The peer asked to stop (or went away): end the turn, then the session."""
        if self.exit_requested:
            return
        self.exit_requested = True
        self.accepting = False
        self.prompt.stop_refreshing()
        self._interrupt_running(False)
        self._fail_waiters()

    async def begin_shutdown(self) -> None:
        self.accepting = False
        await self.prompt.retire_background()
        if self._elicitation_handler is not None:
            self._elicitation_handler.retire()
        self._fail_waiters()
        self.queue_manager.approval_broker.deactivate()
        await self.input_port.aclose()

    async def aclose(self) -> None:
        if self.closed:
            return
        self.accepting = False
        self._fail_waiters()
        task = self._operation_task
        if task is not None and not task.done():
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
        with suppress(Exception):
            await self.input_port.aclose()
        for remove in self._removers:
            with suppress(Exception):
                remove()
        for task in (self._ticker, self._pump_task, *self._broker_tasks.values()):
            if task is not None and not task.done() and task is not asyncio.current_task():
                task.cancel()
                with suppress(Exception, asyncio.CancelledError):
                    await task
        self._publish_mode("closed")
        self.closed = True

    # -- mode and activity -----------------------------------------------------

    @property
    def mode(self) -> str:
        if self._interactions:
            return AWAITING
        if self._cancelling:
            return CANCELLING
        if self.active_stream is not None or self._operation_task is not None:
            return RUNNING
        if self._pending_submission is not None or self._followups:
            return RUNNING
        return IDLE

    @property
    def busy(self) -> bool:
        return self.mode != IDLE

    def _publish_mode(self, forced: str | None = None) -> None:
        mode = forced or self.mode
        if mode != self._mode:
            self._mode = mode
            self.emit("mode", mode=mode)
            if mode == IDLE and self._activity is not None:
                # Nothing runs any more; do not wait for the next tick to say so.
                self._activity = None
                self.emit("activity", activity=None)

    async def _tick(self) -> None:
        """Publish the working indicator's wording while something runs."""
        ticks = 0
        while not self.closed:
            await asyncio.sleep(0.25)
            activity = None
            if self.active_stream is not None:
                head, detail = working_indicator.status_parts(esc_hint=False)
                if head:
                    parts = detail.strip("()").split(" · ")
                    retry = working_indicator.retry_state()
                    activity = {
                        "word": head.split(" ", 1)[-1].rstrip("…"),
                        "elapsed": parts[0] if parts else "",
                        "detail": parts[1:],
                        "paused": working_indicator.is_paused,
                        "retry": (
                            {"attempt": retry.attempt, "max": retry.max_attempts}
                            if retry is not None
                            else None
                        ),
                    }
            elif (
                self._operation_task is not None
                and time.monotonic() - self._operation_started > OPERATION_NOTICE_SECONDS
            ):
                # Most commands answer at once; only a slow one needs a notice.
                activity = {"word": "Running command", "elapsed": "", "detail": []}
            if activity != self._activity:
                self._activity = activity
                self.emit("activity", activity=activity)
            ticks += 1
            if activity is not None and ticks % 4 == 0:
                self.prompt.publish_status()

    # -- inbound messages ------------------------------------------------------

    async def _pump(self) -> None:
        while True:
            message = await self.channel.receive()
            if message is None or message.get("type") == "shutdown":
                self.request_exit()
                return
            if message["type"] in _DEFERRED and not self._ready:
                self._deferred.append(message)
                continue
            self._dispatch(message)

    def _dispatch(self, message: dict[str, Any]) -> None:
        try:
            kind = message["type"]
            if kind == "submit":
                self.submit(str(message.get("text") or ""), images=message.get("images") or [])
            elif kind == "interrupt":
                self.interrupt(send=bool(message.get("send")))
            elif kind == "respond":
                self.respond(str(message.get("id") or ""), str(message.get("value") or ""))
            elif kind == "cancel_request":
                self.cancel_request(str(message.get("id") or ""))
            elif kind == "queue":
                self._queue_operation(message)
            elif kind == "rpc":
                task = asyncio.create_task(self.prompt.handle_rpc(message), name="koder-web-rpc")
                task.add_done_callback(lambda done: done.cancelled() or done.exception())
        except Exception:
            logger.warning("Dropped a malformed %s message", message.get("type"), exc_info=True)

    # -- submissions -----------------------------------------------------------

    def _echo_user(self, text: str, *, images: int = 0, steer: bool = False) -> None:
        self._put_block("user", text=display_user_text(text), images=images, steer=steer)

    def submit(self, text: str, *, images: list[str] | None = None) -> None:
        if not self.accepting or not text.strip():
            return
        images = [str(path) for path in images or [] if path]
        self.prompt.remember_input(display_user_text(text))
        if self.busy:
            if images:
                self.emit("notice", text="Images attach to a new turn; the text was queued.")
            self.queue_manager.enqueue(text)
            return
        self._admit(text, images)

    def _admit(self, text: str, images: list[str] | None = None) -> None:
        # One submission is admitted at a time, so these belong to it alone.
        self._turn_images = list(images or ())
        self._pending_submission = text
        # Busy before the echo: a client that sees the message never sees it
        # beside an idle session.
        self._publish_mode()
        self._echo_user(text, images=len(images or ()))
        waiter = self._input_waiter
        if waiter is not None and not waiter.done():
            self._pending_submission = None
            waiter.set_result(text)

    def take_images(self) -> list[str]:
        images, self._turn_images = self._turn_images, []
        return images

    async def get_input(self) -> str:
        await self.start()
        if not self.accepting:
            raise EOFError("Session is closing")
        if not self._ready:
            self._ready = True
            self.prompt.announce_ready()
            deferred, self._deferred = self._deferred, []
            for message in deferred:
                self._dispatch(message)
        if self._pending_submission is None and self._followups:
            self._admit(self._followups.popleft())
        if self._pending_submission is not None:
            text, self._pending_submission = self._pending_submission, None
            self._publish_mode(RUNNING)
            return text
        self._publish_mode()
        self.prompt.publish_status()
        waiter: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._input_waiter = waiter
        try:
            return await waiter
        finally:
            if self._input_waiter is waiter:
                self._input_waiter = None

    # -- queue -----------------------------------------------------------------

    def _queue_changed(self, transitions: tuple[QueuedInputEntry, ...] = ()) -> None:
        loop = self._loop
        if loop is None or self.closed:
            return
        try:
            same_loop = asyncio.get_running_loop() is loop
        except RuntimeError:
            same_loop = False
        if not same_loop:
            with suppress(RuntimeError):
                loop.call_soon_threadsafe(self._queue_changed, transitions)
            return
        for entry in transitions:
            if entry.phase not in {QueuePhase.ATTACHED, QueuePhase.FAILED}:
                continue
            if entry.id in self._queue_seen:
                continue
            self._queue_seen.add(entry.id)
            if entry.phase is QueuePhase.ATTACHED:
                self._echo_user(entry.text, steer=True)
            else:
                self.notify_block(
                    "Queued message not sent · send it again if needed\n" + entry.text,
                    level="error",
                )
        self.emit(
            "queue",
            entries=[
                {"id": entry.id, "text": entry.text, "held": entry.held}
                for entry in self.queue_manager.entries
            ],
        )

    def _queue_operation(self, message: dict[str, Any]) -> None:
        operation = message.get("op")
        if operation == "send":
            self.send_queued()
            return
        entry = self.queue_manager.try_take(str(message.get("id") or ""))
        if entry is None:
            self.emit("notice", text="Already sent · nothing to change")
            self._queue_changed()
            return
        if operation == "edit" and str(message.get("text") or "").strip():
            self.queue_manager.restore_taken(entry, text=str(message["text"]).strip())
        elif operation == "remove":
            self.queue_manager.finish_taken(entry, submitted=False)
        else:
            self.queue_manager.restore_taken(entry)

    def send_queued(self) -> int:
        """Explicit send of messages kept after an interrupted or failed turn."""
        if self.closed or not self.accepting or self.busy:
            return 0
        self.queue_manager.release_held()
        return self._send_unheld()

    def _send_unheld(self) -> int:
        texts = self.queue_manager.claim_next_turn()
        if texts:
            self._followups.extend(plan_followup_turns(texts))
            self._deliver_followup()
        return len(texts)

    def _deliver_followup(self) -> None:
        waiter = self._input_waiter
        if (
            waiter is None
            or waiter.done()
            or self._pending_submission is not None
            or not self._followups
        ):
            return  # The next get_input() admits it.
        self._admit(self._followups.popleft())

    def _settle_queue(self) -> None:
        """After the outermost foreground activity: send the queue or keep it.

        A normal finish sends everything queued as the next turn. An
        interrupted or failed one keeps it for an explicit send, unless the
        interrupt itself asked to send and nothing failed.
        """
        interrupted, self._activity_interrupted = self._activity_interrupted, False
        failed, self._activity_failed = self._activity_failed, False
        intent, self._cancel_intent = self._cancel_intent, None
        self._cancelling = False
        self.queue_manager.open_tool_boundary()
        if self.closed or not self.accepting:
            return
        if interrupted and not (intent == "send" and not failed):
            followups, self._followups = list(self._followups), deque()
            self.queue_manager.hold_pending(followups)
            return
        self._send_unheld()

    # -- model turns -----------------------------------------------------------

    @asynccontextmanager
    async def capture_stream(self, queue_manager: QueuedInputManager):
        from koder_agent.ui.interactions import bind_input_port, reset_input_port

        await self.start()
        if not self.accepting:
            raise EOFError("Session is closing")
        if queue_manager is not self.queue_manager:
            raise RuntimeError("Streaming queue must belong to this session's host")
        if self.active_stream is not None:
            raise RuntimeError("A streaming presentation is already active")
        token = bind_input_port(self.input_port)
        self.queue_manager.open_tool_boundary()
        turn_id = uuid.uuid4().hex[:12]
        stream = WebStream(self, turn_id)
        self.active_stream = stream
        started = time.monotonic()
        self._turn = {"id": turn_id, "usage": self.prompt.usage_totals()}
        self.emit("turn", op="start", turn=turn_id, started=round(time.time(), 2))
        self._publish_mode()
        outcome = SectionPhase.COMPLETE
        try:
            yield stream
        except BaseException as error:
            outcome = (
                SectionPhase.CANCELLED
                if isinstance(error, asyncio.CancelledError)
                else SectionPhase.FAILED
            )
            raise
        finally:
            reset_input_port(token)
            try:
                if not stream.projector.finished:
                    stream.flush_sections()
                    if stream._manager is None and stream.final_text:
                        self._put_block("assistant", text=stream.final_text, phase="complete")
                    stream.projector.finish(stream._manager, stream.outcome or outcome)
            except Exception:
                logger.debug("Failed to settle the turn's presentation", exc_info=True)
            stream.close()
            self.active_stream = None
            reported = stream.outcome or outcome
            interrupted = stream.cancel_requested or reported is not SectionPhase.COMPLETE
            self._activity_interrupted |= interrupted
            self._activity_failed |= SectionPhase.FAILED in (stream.outcome, outcome)
            account = {
                "outcome": reported.value,
                "elapsed": round(time.monotonic() - started, 2),
                "tools": stream.projector.tool_calls,
                "usage": self.prompt.usage_delta(self._turn["usage"]),
            }
            # The turn's closing line stays in the transcript; the event only
            # tells a client that nothing is running any more.
            self.emit(
                "block",
                op="put",
                block={"id": f"{turn_id}:summary", "kind": "summary", **account},
            )
            self.emit("turn", op="finish", turn=turn_id, **account)
            self._turn = None
            if self._operation_task is None:
                self._settle_queue()
            self._publish_mode()
            self.prompt.publish_status()

    # -- foreground commands ---------------------------------------------------

    async def run_operation(self, operation) -> Any:
        """Own a slash command, shell line or agent mention and its cancellation."""
        if self._operation_task is not None:
            if hasattr(operation, "close"):
                operation.close()
            raise RuntimeError("A foreground operation is already running")
        task = asyncio.ensure_future(operation)
        self._operation_task = task
        self._operation_started = time.monotonic()
        self._operation_user_cancelled = False
        self._publish_mode()
        completed = False
        try:
            result = await asyncio.shield(task)
            completed = True
            return result
        except asyncio.CancelledError:
            if not task.done() and not task.cancelling():
                task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
            caller = asyncio.current_task()
            if self._operation_user_cancelled and (caller is None or not caller.cancelling()):
                raise TerminalOperationCancelledError from None
            raise
        finally:
            user_cancelled = self._operation_user_cancelled
            if self._operation_task is task:
                self._operation_task = None
                self._operation_user_cancelled = False
            self._activity_interrupted |= not completed
            self._activity_failed |= not completed and not user_cancelled
            if self.active_stream is None:
                self._settle_queue()
            self._publish_mode()
            self.prompt.publish_status()

    # -- interruption ----------------------------------------------------------

    def interrupt(self, *, send: bool = False) -> bool:
        """Stop the innermost thing, as Ctrl+C does in the terminal.

        An open request is dismissed, which is a denial; the turn goes on and
        a second stop interrupts it. A foreground sub-agent's request is the
        exception: denying it also interrupts the parent turn that owns the
        child. With nothing open, the running turn or command is interrupted.
        """
        if self._interactions:
            if not self._interrupt_for_child_request():
                for waiter in list(self._interactions.values()):
                    if not waiter.done():
                        waiter.set_exception(EOFError("Input cancelled"))
            return True
        return self._interrupt_running(send and self.queue_manager.has_unheld())

    def _interrupt_for_child_request(self) -> bool:
        """Deny a displayed foreground child request and interrupt its parent."""
        broker = self.queue_manager.approval_broker
        requester = broker.requester
        if requester is None or requester.background or not broker.has_pending_request:
            return False
        if self.active_stream is None and (
            self._operation_task is None or self._operation_task.done()
        ):
            return False
        label = broker.prompt
        # Deny first, synchronously: nothing answered while the cancellation
        # propagates can still reach (and allow) the request.
        broker.deny_foreground_subagents()
        if isinstance(label, ApprovalPrompt):
            self.notify_block(decision_record(label, "").plain.lstrip("✔✗ "), level="error")
        self._interrupt_running(False)
        return True

    def _interrupt_running(self, send: bool) -> bool:
        stream = self.active_stream
        if stream is not None and stream.request_cancel():
            self._interrupting(send)
            return True
        task = self._operation_task
        if task is not None and not task.done():
            self._interrupting(send)
            self._operation_user_cancelled = True
            if not task.cancelling():
                task.cancel()
            return True
        return False

    def _interrupting(self, send: bool) -> None:
        # Foreground children belong to the interrupted turn: deny what they
        # are waiting on now, and stop attaching queued input to tool results
        # the model may never see.
        self.queue_manager.approval_broker.deny_foreground_subagents()
        if not send:
            self._cancel_intent = "keep"
        elif self._cancel_intent is None:
            self._cancel_intent = "send"
        self.queue_manager.close_tool_boundary()
        self._cancelling = True
        self._publish_mode()

    # -- human input -----------------------------------------------------------

    async def dispatch_input(self, request: InputRequest) -> str:
        await self.start()
        owner = self.state.owner
        if (
            not self.accepting
            or request.session_id != owner.session_id
            or request.ui_epoch != owner.epoch
        ):
            raise EOFError("Input owner is no longer active")
        broker = self.queue_manager.approval_broker
        details = None
        if (
            request.kind == "approval"
            and broker.request_id is not None
            and request.request_id.startswith(broker.request_id + ":")
        ):
            details = broker.details
        working_indicator.pause(
            WAITING_FOR_APPROVAL if request.kind == "approval" else "waiting for input"
        )
        waiter: asyncio.Future[str] = asyncio.get_running_loop().create_future()
        self._interactions[request.request_id] = waiter
        self.emit(
            "request",
            op="open",
            id=request.request_id,
            kind=request.kind,
            secret=request.kind == "secret",
            context=clip(request.context, _PREVIEW_CHARS)[0],
            requester=request.requester,
            prompt=_prompt_payload(request, details),
        )
        self._publish_mode()
        try:
            return await waiter
        finally:
            working_indicator.resume()
            self._interactions.pop(request.request_id, None)
            self.emit("request", op="close", id=request.request_id)
            self._publish_mode()

    def respond(self, request_id: str, value: str) -> None:
        waiter = self._interactions.get(request_id)
        if waiter is not None and not waiter.done():
            waiter.set_result(value)

    def cancel_request(self, request_id: str) -> None:
        waiter = self._interactions.get(request_id)
        if waiter is not None and not waiter.done():
            waiter.set_exception(EOFError("Input cancelled"))

    def _broker_changed(self) -> None:
        broker = self.queue_manager.approval_broker
        request_id = broker.request_id
        for key, task in tuple(self._broker_tasks.items()):
            if key != request_id or not broker.has_pending_request:
                if task is not asyncio.current_task():
                    task.cancel()
        if request_id and broker.has_pending_request and request_id not in self._broker_tasks:
            task = asyncio.create_task(
                self._answer_broker(broker, request_id, broker.prompt or ""),
                name="koder-web-approval",
            )
            self._broker_tasks[request_id] = task
            task.add_done_callback(lambda _task: self._broker_tasks.pop(request_id, None))

    async def _answer_broker(self, broker: Any, request_id: str, label: str) -> None:
        try:
            async with self.input_port.session("approval", request_id=request_id) as lease:
                if broker.request_id != request_id or not broker.has_pending_request:
                    return
                requester = broker.requester
                answer = await lease.read(
                    label, requester=requester.display if requester is not None else ""
                )
        except EOFError:
            answer = ""
        except Exception:
            # A presentation fault must not leave the tool waiting forever:
            # an unanswered request is a denial.
            logger.warning("Approval request could not be presented; denying", exc_info=True)
            answer = ""
        if broker.submit(answer, request_id=request_id) and isinstance(label, ApprovalPrompt):
            # One transcript line per decided request, restating the verdict
            # this answer maps to; the approver alone decides.
            record = decision_record(label, answer).plain
            denied = record.startswith("✗")
            self.notify_block(record.lstrip("✔✗ "), level="error" if denied else "success")

    # -- output ----------------------------------------------------------------

    def add_output(
        self, renderable: Any, *, kind: SectionKind = SectionKind.NOTICE, text: str = ""
    ):
        if self.closed:
            return None
        if kind is SectionKind.USER:
            self._echo_user(text or str(renderable))
        elif kind in {SectionKind.COMMAND, SectionKind.SHELL}:
            body, clipped = clip(text or getattr(renderable, "text", "") or str(renderable))
            self._put_block("output", source=kind.value, text=body, truncated=clipped)
        else:
            try:
                ansi = render_ansi(renderable)
            except Exception:
                ansi = text or str(renderable)
            if ansi.strip():
                body, clipped = clip(ansi)
                self._put_block("output", source="system", ansi=body, truncated=clipped)
        return None

    async def flush(self) -> None:
        return None

    def invalidate(self) -> None:
        return None

    # Notices are short and transient; the client shows the newest one.

    @property
    def notice(self) -> str:
        return ""

    @notice.setter
    def notice(self, value: str) -> None:
        self.set_notice("general", value)

    def set_notice(self, slot: str, text: str) -> None:
        self.emit("notice", text=text, slot=slot)

    def post_notice(self, text: str) -> None:
        if text:
            self.emit("notice", text=text)

    def dismiss_notice(self, text: str) -> None:
        return None

    def prefill(self, text: str) -> None:
        if text and not self.closed:
            self.emit("prefill", text=text)

    def restore_history(self, items: list[dict]) -> None:
        if self.history_loaded or self.closed:
            return
        self.reload_history(items)

    def reload_history(self, items: list[dict]) -> None:
        """Replace the transcript with the stored conversation."""
        if self.closed:
            return
        blocks, omitted = project_history(items)
        self.history_loaded = True
        self.emit("history", blocks=blocks, omitted=omitted)
