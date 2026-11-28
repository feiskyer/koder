"""Workspace authority and deadlines, independent of compute SDK task ownership."""

from __future__ import annotations

import asyncio
import math
import time
import uuid
from collections.abc import Awaitable, Callable
from contextlib import asynccontextmanager, contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass, replace
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from .audit import AuditEvent, AuditUnavailableError, EventLog
from .authority import AuthorityBound, BaseAuthorityPolicy, authority_digest, constrain_plan

if TYPE_CHECKING:
    from .config import SandboxConfigV1

_ACTIVE_WORKSPACE_OWNER = ContextVar("sandbox_workspace_owner", default=None)


def current_workspace_owner():
    return _ACTIVE_WORKSPACE_OWNER.get()


@contextmanager
def workspace_authority_scope(owner):
    from koder_agent.auth.oauth_session import provider_oauth_scope

    token = _ACTIVE_WORKSPACE_OWNER.set(owner)
    try:
        helper = getattr(owner, "_provider_auth", None)
        with helper.scope() if helper is not None else provider_oauth_scope(None):
            yield
    finally:
        _ACTIVE_WORKSPACE_OWNER.reset(token)


class ControlDeniedError(PermissionError):
    """The captured workspace authority is no longer valid."""


class Phase(StrEnum):
    NEW = "NEW"
    STARTING = "STARTING"
    SETUP = "SETUP"
    SEALING = "SEALING"
    RUN = "RUN"
    LOCKED = "LOCKED"
    CLOSING = "CLOSING"
    CLOSED = "CLOSED"


@dataclass(frozen=True)
class WorkspaceIdentity:
    runtime_id: str
    session_id: str
    node_id: str
    generation: str

    @property
    def owner_id(self) -> str:
        return ":".join((self.runtime_id, self.session_id, self.node_id))


@dataclass(frozen=True)
class ExecutionPlan:
    backend: str
    policy_digest: str
    config: SandboxConfigV1
    network_path: str
    required_mcp: tuple[str, ...] = ()
    authority_bounds: tuple[AuthorityBound, ...] = ()
    declared_config: SandboxConfigV1 | None = None
    base_policy: BaseAuthorityPolicy | None = None

    @property
    def authority_digest(self) -> str:
        return authority_digest(self.authority_bounds)


@dataclass(frozen=True)
class Admission:
    identity: WorkspaceIdentity
    epoch: int
    phase: Phase
    policy_digest: str
    authority_digest: str = ""
    ancestors: tuple[Admission, ...] = ()


@dataclass(frozen=True)
class PreparationReceipt:
    generation: str
    policy_digest: str
    event_id: str


@dataclass(frozen=True)
class MaintenanceRecord:
    """Durable progress, never permission to replay an installation."""

    operation_id: str
    started_at: float
    setup_expires_at: float
    stage: str = "quiescing"
    setup_outcome: str = "not_started"
    cleanup_outcome: str = "unknown"
    exit_code: int | None = None
    reason: str | None = None
    previous_policy_digest: str | None = None
    requested_policy_digest: str | None = None
    fetch_outcome: str | None = None


@dataclass(frozen=True)
class StopResult:
    status: str  # confirmed-deleted, intentionally-paused, retained, unconfirmed
    reason: str


@dataclass(frozen=True)
class ClosedWorkspace:
    """Content-free history for a durably closed, confirmed-deleted generation."""

    identity: WorkspaceIdentity
    parent_identity: WorkspaceIdentity | None
    epoch: int
    policy_digest: str
    stop_result: StopResult
    lock_reasons: tuple[str, ...]
    created_at: float
    absolute_expires_at: float | None


@dataclass(frozen=True)
class _Activity:
    deadline: float | None
    command: bool


Persist = Callable[[dict], Awaitable[None]]
Terminate = Callable[[], Awaitable[StopResult]]


class WorkspaceControl:
    """One owner's admission, phase and clocks; never enters an SDK context.

    Revocation happens synchronously before any I/O. A captured admission is
    checked again after awaited work, so a phase change cannot lend it new rights.
    """

    def __init__(
        self,
        identity: WorkspaceIdentity,
        plan: ExecutionPlan,
        *,
        audit: EventLog,
        persist: Persist,
        terminate: Terminate,
        clock: Callable[[], float] = time.monotonic,
        utc_clock: Callable[[], float] = time.time,
        stop_timeout: float = 5.0,
        parent: WorkspaceControl | None = None,
    ):
        self.identity = identity
        if parent is not None and parent.identity.runtime_id != identity.runtime_id:
            raise ValueError("sandbox child and parent must belong to the same control runtime")
        self.parent = parent
        self.children: set[WorkspaceControl] = set()
        self.plan = constrain_plan(plan, parent=parent)
        self.audit = audit
        self._persist = persist
        self._terminate = terminate
        self._clock = clock
        self._utc_clock = utc_clock
        self._stop_timeout = stop_timeout
        self.phase = Phase.NEW
        self.epoch = 0
        self.lock_reasons: set[str] = set()
        self.setup_receipt: PreparationReceipt | None = None
        self.seal_receipt: PreparationReceipt | None = None
        self.seal_started = False
        self.ready_mcp: set[str] = set()
        self.credential_revisions: tuple[tuple[str, int], ...] = ()
        self._run_committed = False
        # Counts live network allowances adopted without rebuilding compute.
        self.policy_revision = 0
        self._content_update_active = False
        self._content_update_identity = None
        self.maintenance: MaintenanceRecord | None = None
        self._maintenance_active = False
        self._maintenance_identity = None
        self._retained_lease_children: frozenset[WorkspaceControl] = frozenset()
        self._revokers: list[Callable[[], None]] = []
        from .egress_inspector import EgressEventRing

        # Sanitized, in-memory decisions for /sandbox network events and the inspector.
        self.egress_events = EgressEventRing()
        self._activities: dict[str, _Activity] = {}
        self._timer: asyncio.Task | None = None
        self._changed = asyncio.Event()
        self._stop_task: asyncio.Task[StopResult] | None = None
        self._persist_lock = asyncio.Lock()
        self._authority_lock = asyncio.Lock()
        self._registry: SandboxControlRuntime | None = None
        self._close_persisted = False
        self.consumers_closed = False
        self.compute_stop_result: StopResult | None = None
        self._allocation_cleanup_receipt: dict | None = None
        self._remove_parent_revoker: Callable[[], None] | None = None
        self.stop_result: StopResult | None = None
        self.last_activity = utc_clock()
        self.created_at = self.last_activity
        self.idle_expires_at = self.last_activity + self.limits.workspace_idle_timeout_seconds
        ttl = self.limits.workspace_ttl_seconds
        self.absolute_expires_at = None if ttl is None else self.last_activity + ttl
        self._idle_deadline = clock() + self.limits.workspace_idle_timeout_seconds
        self._absolute_deadline = None if ttl is None else clock() + ttl
        self._setup_deadline: float | None = None
        self._preservation_deadline: float | None = None
        self.preservation_expires_at: float | None = None
        self._continuing_setup = False
        idle_lock = self.limits.idle_network_lock_seconds
        self._idle_lock_deadline = None if idle_lock is None else clock() + idle_lock
        self._remove_audit_listener = audit.add_failure_listener(
            identity.owner_id, identity.generation, self._audit_failed
        )
        if parent is not None:
            parent.children.add(self)
            self._remove_parent_revoker = parent.add_revoker(self._ancestor_revoked)
            if parent.absolute_expires_at is not None:
                self.absolute_expires_at = min(
                    self.absolute_expires_at or float("inf"), parent.absolute_expires_at
                )
                self._absolute_deadline = clock() + self.absolute_expires_at - utc_clock()

    def _ancestor_revoked(self) -> None:
        self.revoke_access("ancestor_revoked")

    @property
    def limits(self):
        return self.plan.config.limits

    @property
    def model_allowed(self) -> bool:
        return (
            self.phase == Phase.RUN
            and self._run_committed
            and not self._content_update_active
            and not self._maintenance_active
            and (self.maintenance is None or self.maintenance.stage == "complete")
            and not self.lock_reasons
            and self.audit.available
            and self._receipts_valid()
            and set(self.plan.required_mcp) <= self.ready_mcp
            and self.deadline_reason() is None
            and not self._idle_network_due()
            and (self.parent is None or self.parent.model_allowed)
        )

    def _receipts_valid(self) -> bool:
        return all(
            receipt is not None
            and receipt.generation == self.identity.generation
            and receipt.policy_digest == self.plan.policy_digest
            for receipt in (self.setup_receipt, self.seal_receipt)
        )

    def add_revoker(self, revoke: Callable[[], None]) -> Callable[[], None]:
        self._revokers.append(revoke)

        def remove() -> None:
            if revoke in self._revokers:
                self._revokers.remove(revoke)

        return remove

    def _invalidate(self, phase: Phase) -> None:
        self.phase = phase
        self.epoch += 1
        self._run_committed = False
        self.ready_mcp.clear()
        for revoke in self._revokers:
            try:
                revoke()
            except Exception:
                # A broken listener must never prevent other revocations or stop.
                self.lock_reasons.add("revocation_unconfirmed")
                if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                    self.phase = Phase.LOCKED
        self._changed.set()

    def _audit_failed(self) -> None:
        self.revoke_access("audit_unavailable")

    def revoke_access(self, reason: str) -> None:
        """Close admission now; storage and backend cleanup may follow asynchronously."""
        self.lock_reasons.add(reason)
        if self.phase not in {Phase.CLOSING, Phase.CLOSED, Phase.LOCKED}:
            self._invalidate(Phase.LOCKED)

    def _own_admission(self, *, setup: bool = False) -> Admission:
        if not self.audit.available:
            self._audit_failed()
        if self._idle_network_due():
            self.revoke_access("idle")
        expected = Phase.SETUP if setup else Phase.RUN
        if (
            self.phase != expected
            or self.lock_reasons
            or self.deadline_reason() is not None
            or not self.audit.available
            or (not setup and (not self._run_committed or not self._receipts_valid()))
        ):
            raise ControlDeniedError("sandbox workspace has no current admission")
        return Admission(
            self.identity,
            self.epoch,
            self.phase,
            self.plan.policy_digest,
            self.plan.authority_digest,
        )

    def capture(self, *, setup: bool = False) -> Admission:
        own = self._own_admission(setup=setup)
        return replace(own, ancestors=() if self.parent is None else (self.parent.capture(),))

    def capture_configuration(self) -> Admission:
        """Capture operator reconfiguration without reopening a policy-change lock."""
        if self.phase == Phase.RUN:
            self.require_content_update()
            return self.capture()
        if (
            self.phase != Phase.LOCKED
            or self.lock_reasons != {"policy_changed"}
            or self.seal_started
            or self._content_update_active
            or not self._receipts_valid()
            or self.deadline_reason() is not None
            or not self.audit.available
            or self.maintenance is not None
            and self.maintenance.stage != "complete"
        ):
            raise ControlDeniedError("workspace is not available for configuration update")
        return Admission(
            self.identity,
            self.epoch,
            self.phase,
            self.plan.policy_digest,
            self.plan.authority_digest,
            () if self.parent is None else (self.parent.capture(),),
        )

    def owned_by(self, ancestor: WorkspaceControl) -> bool:
        parent = self.parent
        while parent is not None:
            if parent is ancestor:
                return True
            parent = parent.parent
        return False

    def recheck_handoff_source(self, admission: Admission, target: WorkspaceControl) -> None:
        """Recheck an edge while allowing its deliberate anchor revocation.

        Returning from B to its group anchor A intentionally revokes B's old
        epoch when A narrows. No unrelated lock, stop or authority change is
        excused by that expected, synchronous invalidation.
        """
        try:
            self.recheck(admission)
            return
        except ControlDeniedError:
            pass
        node, saved = self, admission
        while True:
            expected = replace(saved, ancestors=())
            if node is target:
                pass  # The target transaction checks its own exact sealing epoch.
            elif node.owned_by(target):
                if not (
                    node.identity == saved.identity
                    and node.epoch == saved.epoch + 1
                    and node.phase == Phase.LOCKED
                    and node.lock_reasons == {"ancestor_revoked"}
                    and node.plan.policy_digest == saved.policy_digest
                    and node.plan.authority_digest == saved.authority_digest
                ):
                    raise ControlDeniedError("handoff source changed beyond anchor revocation")
            elif node._own_admission(setup=saved.phase == Phase.SETUP) != expected:
                raise ControlDeniedError("handoff source authority changed")
            if node.parent is None:
                if saved.ancestors:
                    raise ControlDeniedError("handoff ancestry changed")
                return
            if len(saved.ancestors) != 1:
                raise ControlDeniedError("handoff ancestry changed")
            node, saved = node.parent, saved.ancestors[0]

    def recheck(self, admission: Admission) -> None:
        current = self.capture(setup=admission.phase == Phase.SETUP)
        if current != admission:
            raise ControlDeniedError("sandbox authority changed while the operation was pending")

    def require_model(self) -> None:
        self.capture()
        if not self.model_allowed or not self.audit.available:
            raise ControlDeniedError("sandbox preparation or required MCP is not ready")

    def require_content_update(self) -> None:
        """Admit operator recovery while a required MCP package is unavailable."""
        self.capture()
        if (
            self._content_update_active
            or self._maintenance_active
            or self.maintenance is not None
            and self.maintenance.stage != "complete"
        ):
            raise ControlDeniedError("sandbox content or maintenance operation is not ready")
        if self.parent is not None:
            self.parent.require_content_update()

    def require_initializing(self) -> None:
        self._require_phase(Phase.STARTING, self.epoch)

    async def begin_start(self, *, recovery: dict | None = None) -> None:
        if self.phase != Phase.NEW:
            raise ControlDeniedError("sandbox initialization has already started")
        if self.parent is not None:
            self.parent.capture()
        if recovery is not None:
            self.restore_deadlines(recovery)
            old_identity = recovery.get("identity", {})
            receipts = (recovery.get("setup_receipt"), recovery.get("seal_receipt"))
            if (
                recovery.get("version") != 1
                or recovery.get("policy_digest") != self.plan.policy_digest
                or recovery.get("authority_digest", "") != self.plan.authority_digest
                or old_identity.get("session_id") != self.identity.session_id
                or old_identity.get("node_id") != self.identity.node_id
                or not all(
                    isinstance(receipt, dict)
                    and receipt.get("generation") == old_identity.get("generation")
                    and receipt.get("policy_digest") == self.plan.policy_digest
                    and isinstance(receipt.get("event_id"), str)
                    for receipt in receipts
                )
                or self.lock_reasons - {"recovery_required", "unconfirmed_activity"}
            ):
                raise ControlDeniedError("sandbox recovery lacks valid preparation or deadlines")
            # No saved approval is reactivated. A new generation must still
            # create/verify compute and dispose its old process domain at seal.
            self.lock_reasons.clear()
        self._invalidate(Phase.STARTING)
        epoch = self.epoch
        if not self._continuing_setup:
            self._setup_deadline = self._clock() + self.limits.setup_timeout_seconds
        self._timer = asyncio.create_task(self._watch_deadlines(), name="sandbox-deadlines")
        await self._record("workspace_start", "success")
        self._require_phase(Phase.STARTING, epoch)
        await self._save()
        self._require_phase(Phase.STARTING, epoch)

    async def enter_setup(self) -> None:
        if self.phase != Phase.STARTING or self.lock_reasons:
            raise ControlDeniedError("sandbox cannot enter setup")
        self.phase = Phase.SETUP
        epoch = self.epoch
        await self._record("setup_start", "success")
        self._require_phase(Phase.SETUP, epoch)
        await self._save()
        self._require_phase(Phase.SETUP, epoch)

    async def seal_setup(
        self,
        *,
        cleanup_processes: Callable[[], Awaitable[None]],
        apply_run_policy: Callable[[], Awaitable[None]],
        recovering: bool = False,
    ) -> None:
        epoch = await self.begin_seal()
        try:
            await cleanup_processes()
            self._require_sealing(epoch)
            await apply_run_policy()
            self._require_sealing(epoch)
            self.seal_receipt = await self._record("seal_completed", "success")
            self._require_sealing(epoch)
            self.seal_started = False
            self._setup_deadline = None
            self.phase = Phase.RUN
            if not recovering:
                self._touch()
            await self._save()
            self._require_phase(Phase.RUN, epoch)
            self._run_committed = True
            self._changed.set()
        except BaseException:
            if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                await self.lock_network("seal_unconfirmed")
            raise

    async def begin_seal(self) -> int:
        if self.phase != Phase.SETUP or self.lock_reasons:
            raise ControlDeniedError("sandbox has no successful setup to seal")
        self._invalidate(Phase.SEALING)
        epoch = self.epoch
        self.seal_started = True
        self.setup_receipt = await self._record("setup_completed", "success")
        await self._record("seal_started", "begin")
        await self._save()
        self._require_sealing(epoch)
        return epoch

    async def replacement_for_setup(
        self,
        identity,
        *,
        persist,
        terminate,
        old_result: StopResult,
        before_publish=None,
        retained_children=(),
    ):
        """Create an unstarted replacement after the old compute was confirmed stopped.

        The caller must register/assign it, then begin_start before native create.
        Its deadline values and authority are inherited, never renewed by rebuild.
        """
        self._require_sealing(self.epoch)
        if (
            old_result.status != "confirmed-deleted"
            or identity.generation == self.identity.generation
        ):
            raise ControlDeniedError(
                "setup replacement needs confirmed old compute termination and a fresh generation"
            )
        if (identity.runtime_id, identity.session_id, identity.node_id) != (
            self.identity.runtime_id,
            self.identity.session_id,
            self.identity.node_id,
        ):
            raise ControlDeniedError("setup replacement must retain its logical owner")

        def check_children():
            if {child for child in self.children if child.phase != Phase.CLOSED} != set(
                retained_children
            ):
                raise ControlDeniedError("setup replacement descendant ownership changed")
            if retained_children and (
                not self._maintenance_active
                or self.maintenance is None
                or self.maintenance.stage != "sealing"
                or self.maintenance.cleanup_outcome != "confirmed"
                or any(
                    child.parent is not self
                    or child.phase != Phase.LOCKED
                    or child.lock_reasons - {"ancestor_revoked", "policy_changed"}
                    or "ancestor_revoked" not in child.lock_reasons
                    or child._activities
                    or child._content_update_active
                    or child._maintenance_active
                    or child.deadline_reason() is not None
                    or not child.audit.available
                    for child in retained_children
                )
            ):
                raise ControlDeniedError("setup replacement requires quiescent revoked descendants")

        check_children()
        self._retained_lease_children = frozenset(retained_children)
        try:
            await self.finish_close(old_result)
            await self.aclose()
        finally:
            self._retained_lease_children = frozenset()
        if self.parent is not None:
            self.parent.children.discard(self)
        if before_publish is not None:
            before_publish()
        if self._stop_task is not None:
            raise ControlDeniedError("setup replacement was explicitly stopped")
        check_children()
        replacement = WorkspaceControl(
            identity,
            self.plan,
            audit=self.audit,
            persist=persist,
            terminate=terminate,
            clock=self._clock,
            utc_clock=self._utc_clock,
            stop_timeout=self._stop_timeout,
            parent=self.parent,
        )
        replacement.plan = self.plan
        for name in (
            "created_at",
            "last_activity",
            "idle_expires_at",
            "absolute_expires_at",
            "_idle_deadline",
            "_absolute_deadline",
            "_setup_deadline",
            "_idle_lock_deadline",
        ):
            setattr(replacement, name, getattr(self, name))
        replacement.epoch = self.epoch
        replacement._continuing_setup = True
        if self._maintenance_active:
            # One maintenance transaction continues across the verified process-domain
            # replacement. It keeps its lock and receipt; SETUP is never replayed.
            replacement.maintenance = self.maintenance
            replacement._maintenance_active = True
            replacement._maintenance_identity = self._maintenance_identity
            replacement._authority_lock = self._authority_lock
        for child in retained_children:
            child._remove_parent_revoker()
            self.children.discard(child)
            child.parent = replacement
            replacement.children.add(child)
            child._remove_parent_revoker = replacement.add_revoker(child._ancestor_revoked)
        if self._registry is not None:
            self._registry._retire(self)
        return replacement

    def _require_sealing(self, epoch: int) -> None:
        self._require_phase(Phase.SEALING, epoch)

    async def rebind_authority(
        self,
        plan: ExecutionPlan,
        *,
        quiesce: Callable[[], Awaitable[None]],
        apply_limits: Callable[[ExecutionPlan], Awaitable[None]],
        start_consumers: Callable[[], Awaitable[None]],
        validate_source: Callable[[], None],
    ) -> None:
        """Narrow an active handoff target before restarting its consumers."""
        async with self._authority_lock:
            if self.phase not in {Phase.RUN, Phase.LOCKED} or self.lock_reasons - {
                "ancestor_revoked"
            }:
                raise ControlDeniedError("handoff target is not available for authority rebinding")
            if self.parent is not None:
                self.parent.capture()
            if (
                plan.backend != self.plan.backend
                or plan.policy_digest != self.plan.policy_digest
                or plan.network_path != self.plan.network_path
                or (plan.declared_config or plan.config)
                != (self.plan.declared_config or self.plan.config)
                or not {bound.digest for bound in self.plan.authority_bounds}
                <= {bound.digest for bound in plan.authority_bounds}
            ):
                raise ControlDeniedError("handoff cannot replace or widen its declared plan")
            validate_source()
            self.plan = constrain_plan(plan, parent=self.parent)
            self._narrow_deadlines()
            self.lock_reasons.discard("ancestor_revoked")
            self._invalidate(Phase.SEALING)
            epoch = self.epoch
            self.seal_started = True
            try:
                await self._record("authority_rebind_started", "begin")
                await self._save()
                self._require_sealing(epoch)
                await quiesce()
                self._require_sealing(epoch)
                self._activities = {
                    key: value for key, value in self._activities.items() if not value.command
                }
                validate_source()
                await apply_limits(self.plan)
                self._require_sealing(epoch)
                validate_source()
                self.seal_receipt = await self._record("authority_rebind_completed", "success")
                self._require_sealing(epoch)
                self.seal_started = False
                self.phase = Phase.RUN
                await self._save()
                self._require_phase(Phase.RUN, epoch)
                self._run_committed = True
                await start_consumers()
                self._require_phase(Phase.RUN, epoch)
                validate_source()
                self._changed.set()
            except BaseException:
                if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                    await self.lock_network("authority_rebind_unconfirmed")
                raise

    def _narrow_deadlines(self) -> None:
        self.idle_expires_at = min(
            self.idle_expires_at, self.last_activity + self.limits.workspace_idle_timeout_seconds
        )
        self._idle_deadline = self._clock() + self.idle_expires_at - self._utc_clock()
        if self.limits.workspace_ttl_seconds is not None:
            absolute = self.created_at + self.limits.workspace_ttl_seconds
            self.absolute_expires_at = min(self.absolute_expires_at or float("inf"), absolute)
            self._absolute_deadline = self._clock() + self.absolute_expires_at - self._utc_clock()
        if self.limits.idle_network_lock_seconds is not None:
            idle_lock = (
                self._clock()
                + self.last_activity
                + self.limits.idle_network_lock_seconds
                - self._utc_clock()
            )
            self._idle_lock_deadline = min(self._idle_lock_deadline or float("inf"), idle_lock)

    async def update_content(
        self,
        *,
        preflight,
        quiesce,
        update,
        start_consumers,
        recovering=False,
        capture_consumers: Callable[[], None] | None = None,
    ):
        """Change input bytes under one revoked epoch without re-entering SETUP."""
        async with self._authority_lock:
            content_locks = {"input_refresh_unconfirmed", "content_update_unconfirmed"}
            if recovering and self.phase == Phase.LOCKED:
                if (
                    self.lock_reasons - content_locks
                    or not self._receipts_valid()
                    or self.deadline_reason() is not None
                    or not self.audit.available
                ):
                    raise ControlDeniedError(
                        "input reconciliation cannot clear other workspace locks"
                    )
                if self.parent is not None:
                    self.parent.capture()
            else:
                self.require_content_update()
            if self._activities:
                raise ControlDeniedError(
                    "workspace has active operations; wait before refreshing inputs"
                )
            preflight()
            deadline = asyncio.get_running_loop().time() + self.limits.inputs.timeout_seconds
            admission = self.capture() if capture_consumers is not None else None
            self._content_update_identity = object()
            if capture_consumers is not None:
                self._content_update_active = True
                try:
                    capture_consumers()
                    self.recheck(admission)
                    if self._activities:
                        raise ControlDeniedError("content capture started workspace operations")
                except BaseException:
                    self._content_update_active = False
                    self._content_update_identity = None
                    self._changed.set()
                    raise
            plan, identity = self.plan, self.identity
            self._content_update_active = True
            if recovering:
                self.lock_reasons.difference_update(content_locks)
            self._invalidate(Phase.SEALING)
            epoch = self.epoch
            quiescent = False

            def recheck():
                self._require_sealing(epoch)
                if self.plan is not plan or self.identity != identity or self._activities:
                    raise ControlDeniedError("input refresh authority or quiescence changed")

            async def resume():
                self.phase = Phase.RUN
                self._touch()
                await self._save()
                self._require_phase(Phase.RUN, epoch)
                self._run_committed = True
                await start_consumers()
                self._require_phase(Phase.RUN, epoch)
                await self._record("content_update_completed", "success")
                await self._save()

            try:
                async with asyncio.timeout_at(deadline):
                    await self._record("content_update_started", "begin")
                    await self._save()
                    recheck()
                    await quiesce()
                    recheck()
                    quiescent = True
                    result = await update(recheck)
                    recheck()
                    await resume()
                    return result
            except BaseException:
                if (
                    quiescent
                    and not recovering
                    and self.phase == Phase.SEALING
                    and not self.lock_reasons
                    and self.deadline_reason() is None
                ):
                    # A denied source/recipient or unsupported selection changed
                    # no unconfirmed bytes. Restore its existing consumers.
                    try:
                        async with asyncio.timeout(self.limits.inputs.timeout_seconds):
                            await resume()
                    except BaseException:
                        if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                            await self.lock_network("content_update_unconfirmed")
                        raise
                elif self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                    self._touch()
                    await self.lock_network("content_update_unconfirmed")
                raise
            finally:
                self._content_update_active = False
                self._content_update_identity = None
                self._changed.set()

    async def maintain(
        self,
        *,
        operation_id: str,
        preflight: Callable[[], None],
        quiesce: Callable[[], Awaitable[None]],
        setup: Callable[[Callable[[], None]], Awaitable[int]],
        cleanup_processes: Callable[[], Awaitable[None]],
        apply_run_policy: Callable[[], Awaitable[None]],
        start_consumers: Callable[[], Awaitable[None]],
        capture_consumers: Callable[[], None] | None = None,
        prepare_inputs: Callable[[Callable[[], None]], Awaitable[None]] | None = None,
        complete_setup: Callable[[Callable[[], None]], Awaitable[None]] | None = None,
        replacement_plan: ExecutionPlan | None = None,
        apply_plan: Callable[[ExecutionPlan, Callable[[], None]], Awaitable[None]] | None = None,
        fetch_inputs: Callable[[Callable[[], None]], Awaitable[None]] | None = None,
        rebuild_compute: Callable[[Callable[[WorkspaceControl], None]], Awaitable[None]]
        | None = None,
        replace_compute: Callable[[Callable[[WorkspaceControl], None]], Awaitable[None]]
        | None = None,
        deferred_mcp: tuple[str, ...] = (),
    ) -> MaintenanceRecord:
        """Execute one approved installation under the existing plan.

        ``preflight`` validates the caller's current approval and SDK turn state.
        ``quiesce`` must confirm stopping consumers and the whole command domain;
        it may be called again for failure cleanup. ``prepare_inputs`` can apply
        approved candidates only after quiescence is confirmed. ``setup`` runs
        installation once, after its unknown-result intent saves. Recovery never
        replays setup or clears an incomplete maintenance record.
        """
        owner = self
        async with self._authority_lock:
            if replacement_plan is None:
                owner.require_content_update()
            else:
                owner.capture_configuration()
                if (
                    apply_plan is None
                    or replacement_plan.backend != owner.plan.backend
                    or (
                        replacement_plan.network_path != owner.plan.network_path
                        or replacement_plan.config.network.proxy_route
                        != owner.plan.config.network.proxy_route
                    )
                    and rebuild_compute is None
                    or not {bound.digest for bound in owner.plan.authority_bounds}
                    <= {bound.digest for bound in replacement_plan.authority_bounds}
                ):
                    raise ControlDeniedError(
                        "configuration update needs same-backend replacement and inherited bounds"
                    )
                replacement_plan = constrain_plan(replacement_plan, parent=owner.parent)
            if not operation_id or (
                owner.maintenance is not None
                and (
                    owner.maintenance.operation_id == operation_id
                    or owner.maintenance.stage != "complete"
                )
            ):
                raise ControlDeniedError("maintenance operation is invalid or already started")
            if any(not item.command for item in owner._activities.values()):
                raise ControlDeniedError("workspace has active operations; wait before maintenance")
            preflight()
            plan, identity = owner.plan, owner.identity
            expires = owner._utc_clock() + owner.limits.setup_timeout_seconds
            if owner.absolute_expires_at is not None:
                expires = min(expires, owner.absolute_expires_at)
            owner.maintenance = MaintenanceRecord(
                operation_id,
                owner._utc_clock(),
                expires,
                previous_policy_digest=plan.policy_digest if replacement_plan is not None else None,
                requested_policy_digest=replacement_plan.policy_digest
                if replacement_plan is not None
                else None,
            )
            owner._maintenance_active = True
            owner._maintenance_identity = object()
            owner._setup_deadline = owner._clock() + expires - owner._utc_clock()
            epoch = owner.epoch
            expected_phase = owner.phase
            setup_started = False
            setup_finalized = False

            def recheck():
                if replacement_plan is not None and expected_phase == Phase.LOCKED:
                    if (
                        owner.phase != Phase.LOCKED
                        or owner.epoch != epoch
                        or owner.lock_reasons != {"policy_changed"}
                        or owner.deadline_reason() is not None
                        or not owner.audit.available
                    ):
                        raise ControlDeniedError("configuration update was revoked")
                else:
                    owner._require_phase(expected_phase, epoch)
                if owner.plan is not plan or owner.identity != identity:
                    raise ControlDeniedError("maintenance cannot replace its workspace or plan")
                if owner.parent is not None:
                    owner.parent.capture()

            async def progress(**changes):
                owner.maintenance = replace(owner.maintenance, **changes)
                await owner._save()
                recheck()

            async def cleanup():
                await progress(stage="sealing", cleanup_outcome="unknown")
                await cleanup_processes()
                recheck()
                await progress(cleanup_outcome="confirmed")

            async def apply_policy():
                if complete_setup is not None and not setup_finalized:
                    await complete_setup(recheck)
                    recheck()
                await apply_run_policy()

            def adopt(replacement):
                nonlocal owner, identity, epoch
                if (
                    owner.phase != Phase.CLOSED
                    or replacement.plan is not plan
                    or replacement.maintenance is not owner.maintenance
                    or replacement._maintenance_identity is not owner._maintenance_identity
                    or replacement._authority_lock is not owner._authority_lock
                ):
                    raise ControlDeniedError("maintenance replacement lost its owner")
                owner = replacement
                identity = replacement.identity
                # begin_start and the following begin_seal each invalidate once.
                epoch = replacement.epoch + 2

            try:
                if capture_consumers is not None:
                    capture_consumers()
                    recheck()
                owner.setup_receipt = owner.seal_receipt = None
                owner.seal_started = False
                if replacement_plan is not None:
                    owner.lock_reasons.discard("policy_changed")
                owner._invalidate(Phase.SEALING)
                epoch = owner.epoch
                expected_phase = Phase.SEALING
                async with asyncio.timeout(max(0, expires - owner._utc_clock())):
                    # Revocation already happened even if audit or storage fails.
                    await owner._save()
                    recheck()
                    await owner._record("maintenance_started", "begin", operation_id=operation_id)
                    recheck()
                    await quiesce()
                    recheck()
                    if owner._activities:
                        raise ControlDeniedError("maintenance command domain is not quiescent")
                    await progress(cleanup_outcome="confirmed")
                    if replacement_plan is not None:
                        # All old consumers are stopped before the approved plan replaces them.
                        owner.plan = plan = replacement_plan
                        owner._narrow_deadlines()
                        owner._invalidate(Phase.SEALING)
                        epoch = owner.epoch
                        expires = min(
                            expires,
                            owner.maintenance.started_at + owner.limits.setup_timeout_seconds,
                            owner.absolute_expires_at or float("inf"),
                        )
                        owner._setup_deadline = owner._clock() + expires - owner._utc_clock()
                        await progress(setup_expires_at=expires)
                        await apply_plan(plan, recheck)
                        recheck()
                    if rebuild_compute is not None:
                        await progress(stage="sealing")
                        await rebuild_compute(adopt)
                        owner._require_phase(Phase.SETUP, epoch - 1)
                        await owner.begin_seal()
                        await cleanup()
                        owner.seal_started = False
                        await progress(stage="quiescing")
                    if fetch_inputs is not None:
                        owner.phase = Phase.STARTING
                        expected_phase = Phase.SETUP
                        await owner.enter_setup()
                        await progress(
                            stage="fetching", fetch_outcome="unknown", cleanup_outcome="unknown"
                        )
                        await fetch_inputs(recheck)
                        recheck()
                        epoch += 1
                        expected_phase = Phase.SEALING
                        await owner.begin_seal()
                        await cleanup_processes()
                        recheck()
                        owner.seal_started = False
                        await progress(
                            stage="quiescing", fetch_outcome="success", cleanup_outcome="confirmed"
                        )
                    if prepare_inputs is not None:
                        await prepare_inputs(recheck)
                        recheck()
                    owner.phase = Phase.STARTING
                    expected_phase = Phase.SETUP
                    await owner.enter_setup()
                    recheck()
                    await progress(
                        stage="setup", setup_outcome="unknown", cleanup_outcome="unknown"
                    )
                    setup_started = True
                    exit_code = await setup(recheck)
                    if type(exit_code) is not int:
                        raise TypeError("maintenance setup must return an integer exit code")
                    owner.maintenance = replace(
                        owner.maintenance,
                        setup_outcome="success" if exit_code == 0 else "failed",
                        exit_code=exit_code,
                    )
                    recheck()
                    await progress()
                    if exit_code != 0:
                        raise ControlDeniedError(
                            f"maintenance setup exited with status {exit_code}"
                        )
                    # begin_seal revokes SETUP; the wrappers observe its new epoch.
                    epoch += 1
                    expected_phase = Phase.SEALING
                    if replace_compute is not None:
                        await owner.begin_seal()
                        await cleanup()
                        if complete_setup is not None:
                            await complete_setup(recheck)
                            recheck()
                            setup_finalized = True

                        await replace_compute(adopt)
                        # The SDK replacement restores bytes under STARTING/SETUP.
                        owner._require_phase(Phase.SETUP, epoch - 1)
                    await owner.seal_setup(cleanup_processes=cleanup, apply_run_policy=apply_policy)
                    expected_phase = Phase.RUN
                    owner._setup_deadline = owner._clock() + expires - owner._utc_clock()
                    recheck()
                    await progress(stage="starting_consumers", cleanup_outcome="unknown")
                    await start_consumers()
                    recheck()
                    if not set(owner.plan.required_mcp) <= owner.ready_mcp | set(deferred_mcp):
                        raise ControlDeniedError("maintenance required MCP consumers are not ready")
                    await owner._record(
                        "maintenance_completed", "success", operation_id=operation_id
                    )
                    recheck()
                    await progress(stage="complete", cleanup_outcome="confirmed")
                    owner._setup_deadline = None
                    owner._changed.set()
                    return owner.maintenance
            except BaseException as exc:
                if not setup_started:
                    owner.maintenance = replace(owner.maintenance, setup_outcome="not_started")
                reason = (
                    "setup_failed"
                    if owner.maintenance.setup_outcome == "failed"
                    else "maintenance_cancelled"
                    if isinstance(exc, asyncio.CancelledError)
                    else "maintenance_timeout"
                    if isinstance(exc, TimeoutError)
                    else "maintenance_unconfirmed"
                )
                owner.revoke_access("maintenance_unconfirmed")
                owner.maintenance = replace(owner.maintenance, stage="failed", reason=reason)
                # Stop remains permitted after audit/storage/deadline failure.
                # Never substitute a repeated setup or optimistic return to RUN.
                try:
                    async with asyncio.timeout(owner._stop_timeout):
                        await quiesce()
                    if owner._activities:
                        raise ControlDeniedError("maintenance cleanup left active operations")
                    owner.maintenance = replace(owner.maintenance, cleanup_outcome="confirmed")
                except BaseException:
                    owner.maintenance = replace(owner.maintenance, cleanup_outcome="unknown")
                    owner.lock_reasons.add("maintenance_cleanup_unconfirmed")
                try:
                    async with asyncio.timeout(owner._stop_timeout):
                        await owner._save()
                        await owner._record(
                            "maintenance_failed", "failed", reason=reason, operation_id=operation_id
                        )
                except BaseException:
                    # _save/_record retain their independent failure locks.
                    pass
                raise
            finally:
                owner._maintenance_active = False
                owner._maintenance_identity = None
                owner._changed.set()
                self._maintenance_active = False
                self._maintenance_identity = None

    def _require_phase(self, phase: Phase, epoch: int) -> None:
        if (
            self.phase != phase
            or self.epoch != epoch
            or self.lock_reasons
            or self.deadline_reason() is not None
        ):
            raise ControlDeniedError("sandbox transition was revoked")

    async def mark_mcp_ready(
        self, server: str, *, validate: Callable[[], None] | None = None
    ) -> None:
        admission = self.capture()
        if server not in self.plan.required_mcp:
            raise ValueError("MCP server is not in the prepared plan")
        if validate is not None:
            validate()
        await self._save()
        self.recheck(admission)
        if validate is not None:
            validate()
        self.ready_mcp.add(server)

    async def lock_network(self, reason: str) -> None:
        self.revoke_access(reason)
        try:
            await self._record("network_locked", "success", reason=reason)
        except AuditUnavailableError:
            self._audit_failed()
        await self._save()

    async def apply_network_allowance(self, plan: ExecutionPlan) -> None:
        """Adopt a plan that only adds network rules, without rebuilding compute.

        The epoch bump runs every revoker, so old admissions and all proxied
        connections end before any request is checked against the new rules.
        """
        if (
            self.phase not in {Phase.SETUP, Phase.RUN}
            or self.lock_reasons
            or self.seal_started
            or self._content_update_active
            or self.deadline_reason() is not None
            or not self.audit.available
            or (self.maintenance is not None and self.maintenance.stage != "complete")
        ):
            raise ControlDeniedError("network allowances need an unlocked, running workspace")
        old = self.plan
        if (
            plan.backend != old.backend
            or plan.network_path != old.network_path
            or plan.config.credentials != old.config.credentials
            or replace(plan.config, network=old.config.network) != old.config
        ):
            raise ControlDeniedError("a network allowance may change only network rules")
        phase = self.phase
        self.plan = plan
        self._invalidate(phase)
        epoch = self.epoch
        await self._save()
        self._require_phase(phase, epoch)
        if phase == Phase.RUN:
            self._run_committed = True
        self.policy_revision += 1
        await self._record("network_policy_live_update", "success", reason="allowance")

    async def record_live_network_update(self, reason: str) -> None:
        """Audit a network grant adopted without a plan change (network.onDenied ask)."""
        self.policy_revision += 1
        await self._record("network_policy_live_update", "success", reason=reason)

    async def clear_lock(self, reason: str) -> None:
        if (
            self.phase != Phase.LOCKED
            or not self._receipts_valid()
            or self.seal_started
            or (self.maintenance is not None and self.maintenance.stage != "complete")
        ):
            raise ControlDeniedError("sandbox initialization must be recovered before unlocking")
        if self.deadline_reason() or not self.audit.available:
            raise ControlDeniedError("sandbox deadline or audit still prevents admission")
        self.lock_reasons.discard(reason)
        if not self.lock_reasons:
            self._invalidate(Phase.RUN)
            epoch = self.epoch
            # Explicitly resuming the network restarts only its idle window;
            # recovery/unlocking never grants a fresh workspace lifetime.
            idle_lock = self.limits.idle_network_lock_seconds
            self._idle_lock_deadline = None if idle_lock is None else self._clock() + idle_lock
            await self._save()
            self._require_phase(Phase.RUN, epoch)
            self._run_committed = True
            return
        await self._save()

    async def begin_activity(self, *, command: bool = False, timeout: float | None = None) -> str:
        admission = self.capture(setup=self.phase == Phase.SETUP)
        if command:
            count = sum(activity.command for activity in self._activities.values())
            if count >= self.limits.max_concurrent_commands:
                raise ControlDeniedError("sandbox command concurrency limit reached")
            timeout = self.limits.command_timeout_seconds if timeout is None else timeout
            if (
                type(timeout) not in (int, float)
                or not math.isfinite(timeout)
                or not 0 < timeout <= self.limits.max_command_timeout_seconds
            ):
                raise ValueError("sandbox command timeout exceeds its configured limit")
        elif timeout is not None and (
            type(timeout) not in (int, float) or not math.isfinite(timeout) or timeout <= 0
        ):
            raise ValueError("invalid sandbox activity timeout")
        key = uuid.uuid4().hex
        self._activities[key] = _Activity(
            None if timeout is None else self._clock() + timeout, command
        )
        self._touch()
        try:
            await self._save()
            self.recheck(admission)
        except BaseException:
            self._activities.pop(key, None)
            self._changed.set()
            raise
        return key

    async def end_activity(self, key: str) -> None:
        if self._activities.pop(key, None) is not None:
            if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
                self._touch()
            await self._save()

    @asynccontextmanager
    async def activity(self, *, command: bool = False, timeout: float | None = None):
        key = await self.begin_activity(command=command, timeout=timeout)
        try:
            yield key
        finally:
            await self.end_activity(key)

    def _touch(self) -> None:
        self.last_activity = self._utc_clock()
        self.idle_expires_at = self.last_activity + self.limits.workspace_idle_timeout_seconds
        self._idle_deadline = self._clock() + self.limits.workspace_idle_timeout_seconds
        idle_lock = self.limits.idle_network_lock_seconds
        self._idle_lock_deadline = None if idle_lock is None else self._clock() + idle_lock
        self._changed.set()

    def _idle_network_due(self) -> bool:
        return (
            self.phase == Phase.RUN
            and not self._activities
            and self._idle_lock_deadline is not None
            and self._clock() >= self._idle_lock_deadline
        )

    def deadline_reason(self) -> str | None:
        now = self._clock()
        if self._absolute_deadline is not None and now >= self._absolute_deadline:
            return "absolute_deadline"
        if self._setup_deadline is not None and now >= self._setup_deadline:
            return "setup_deadline"
        if any(a.deadline is not None and now >= a.deadline for a in self._activities.values()):
            return "command_deadline"
        if (
            self.phase in {Phase.RUN, Phase.LOCKED}
            and not self._activities
            and now >= self._idle_deadline
        ):
            return "idle_deadline"
        return None

    def remaining_lease_seconds(self) -> float | None:
        """Native lease bound; observing it never counts as workspace activity."""
        return self._remaining_lease_seconds()

    def _remaining_lease_seconds(self, child=None) -> float | None:
        # A retained child's lease remains bounded while the deleted parent's
        # metadata closes. Admission stays revoked; the old compute gets no lease.
        retaining_child = (
            child in self._retained_lease_children
            and child.parent is self
            and self.phase == Phase.CLOSED
            and self._maintenance_active
            and self._stop_task is None
            and self.stop_result is not None
            and self.stop_result.status == "confirmed-deleted"
        )
        if (
            self.phase == Phase.CLOSED
            and not retaining_child
            or (self.phase == Phase.CLOSING and self._preservation_deadline is None)
        ):
            return 0.0
        deadlines = [
            value
            for value in (
                self._setup_deadline,
                self._absolute_deadline,
                self._preservation_deadline,
            )
            if value is not None
        ]
        deadlines.extend(
            item.deadline for item in self._activities.values() if item.deadline is not None
        )
        if not self._activities and self.phase in {Phase.RUN, Phase.LOCKED}:
            deadlines.append(self._idle_deadline)
        remaining = max(0.0, min(deadlines) - self._clock()) if deadlines else None
        if self.parent is not None:
            inherited = self.parent._remaining_lease_seconds(self)
            if inherited is not None:
                remaining = min(remaining, inherited) if remaining is not None else inherited
        return remaining

    async def _watch_deadlines(self) -> None:
        while self.phase != Phase.CLOSED:
            if self.phase == Phase.CLOSING and self._preservation_deadline is None:
                return
            reason = self.deadline_reason()
            if (
                reason is None
                and self._preservation_deadline is not None
                and self._clock() >= self._preservation_deadline
            ):
                reason = "preservation_deadline"
            if reason is not None:
                await self.emergency_stop(reason)
                return
            if self._idle_network_due():
                try:
                    await self.lock_network("idle")
                except Exception:
                    # Admission was revoked synchronously; still watch the
                    # workspace deadline if recording the lock failed.
                    pass
                continue
            deadlines = [a.deadline for a in self._activities.values() if a.deadline is not None]
            deadlines.extend(
                d
                for d in (
                    self._absolute_deadline,
                    self._setup_deadline,
                    self._preservation_deadline,
                )
                if d is not None
            )
            if self.phase in {Phase.RUN, Phase.LOCKED} and not self._activities:
                deadlines.append(self._idle_deadline)
                if self.phase == Phase.RUN and self._idle_lock_deadline is not None:
                    deadlines.append(self._idle_lock_deadline)
            self._changed.clear()
            delay = max(0.001, min(deadlines) - self._clock()) if deadlines else None
            try:
                await asyncio.wait_for(self._changed.wait(), timeout=delay)
            except TimeoutError:
                pass

    async def emergency_stop(self, reason: str = "stop_requested") -> StopResult:
        if (
            self.phase == Phase.CLOSED
            and self.stop_result is not None
            and not self._maintenance_active
        ):
            return self.stop_result
        if self._stop_task is None:
            self._preservation_deadline = None
            self.preservation_expires_at = None
            self.lock_reasons.add(reason)
            self._invalidate(Phase.CLOSING)
            self._stop_task = asyncio.create_task(self._stop(reason), name="sandbox-stop")
        return await asyncio.shield(self._stop_task)

    async def begin_close(self, *, preservation_timeout_seconds: float | None = None) -> None:
        """Revoke before bounded, ordinary result preservation starts."""
        if self.phase not in {Phase.CLOSING, Phase.CLOSED}:
            timeout = (
                self.limits.max_command_timeout_seconds
                if preservation_timeout_seconds is None
                else preservation_timeout_seconds
            )
            if (
                not math.isfinite(timeout)
                or not 0 < timeout <= self.limits.max_command_timeout_seconds
            ):
                raise ValueError("invalid sandbox preservation timeout")
            if reason := self.deadline_reason():
                await self.emergency_stop(reason)
                raise ControlDeniedError("expired workspace cannot start result preservation")
            self._preservation_deadline = self._clock() + timeout
            self.preservation_expires_at = self._utc_clock() + timeout
            self._invalidate(Phase.CLOSING)
        await self._save()

    def _confirmed_close_result(self, result: StopResult) -> StopResult:
        if (
            result.status != "confirmed-deleted"
            and self.consumers_closed
            and not self.children
            and "revocation_unconfirmed" not in self.lock_reasons
        ):
            if self._allocation_cleanup_receipt is not None:
                stop = self._allocation_cleanup_receipt["stop_result"]
                result = StopResult(stop["status"], stop["reason"])
            elif (
                self.compute_stop_result is not None
                and self.compute_stop_result.status == "confirmed-deleted"
            ):
                result = self.compute_stop_result
        return result

    async def finish_close(self, result: StopResult) -> None:
        self.stop_result = self._confirmed_close_result(result)
        self.phase = Phase.CLOSED
        self._preservation_deadline = None
        self.preservation_expires_at = None
        self._remove_audit_listener()
        self._changed.set()
        self._close_persisted = False
        try:
            await self._save()
            self._close_persisted = True
        finally:
            await self._notify_closed()

    async def _notify_closed(self) -> None:
        if self._registry is not None:
            self._registry._retire(self)
        parent = self.parent
        if (
            parent is not None
            and parent._registry is not None
            and parent.phase == Phase.CLOSED
            and parent.stop_result is not None
            and not parent.children
            and "revocation_unconfirmed" not in parent.lock_reasons
        ):
            result = parent._confirmed_close_result(parent.stop_result)
            if result.status == "confirmed-deleted":
                # Join the parent's durable acknowledgement within this close,
                # without reentering the allocation reconciliation lock.
                await parent.finish_close(result)

    async def confirm_consumers_closed(self) -> None:
        """Persist an owned MCP retirement without inventing compute deletion."""
        registry = self._registry
        self.consumers_closed = True
        if self.phase == Phase.CLOSED and self.stop_result is not None:
            await self.finish_close(self.stop_result)
            if registry is not None:
                await registry._finish_allocation_cleanups()
        else:
            await self._save()

    async def aclose(self) -> None:
        if self.phase != Phase.CLOSED:
            await self.emergency_stop()
        if self._timer is not None and self._timer is not asyncio.current_task():
            await self._timer

    async def _stop(self, reason: str) -> StopResult:
        # Do not wait for event persistence, a model, snapshot, or the normal close lock.
        child_stops = [
            asyncio.create_task(child.emergency_stop("ancestor_stopped")) for child in self.children
        ]
        try:
            result = await asyncio.wait_for(self._terminate(), timeout=self._stop_timeout)
        except (Exception, asyncio.CancelledError):
            result = StopResult("unconfirmed", reason)
        if child_stops:
            await asyncio.wait(child_stops, timeout=self._stop_timeout)
            for task in child_stops:
                task.add_done_callback(
                    lambda result: result.exception() if not result.cancelled() else None
                )
            if any(
                child.stop_result is None or child.stop_result.status != "confirmed-deleted"
                for child in self.children
            ):
                result = StopResult("unconfirmed", "descendant_stop_unconfirmed")
        result = self._confirmed_close_result(result)
        self.stop_result = result
        self.phase = Phase.CLOSED
        self._remove_audit_listener()
        self._changed.set()
        try:
            await asyncio.wait_for(self._save(), timeout=self._stop_timeout)
            self._close_persisted = True
        except Exception:
            self.lock_reasons.add("recovery_write_failed")
        try:
            await asyncio.wait_for(
                self._record("workspace_stopped", result.status, reason=reason),
                timeout=self._stop_timeout,
            )
        except Exception:
            self.lock_reasons.add("audit_unavailable")
        await self._notify_closed()
        return result

    async def _record(
        self, kind: str, result: str, *, reason: str | None = None, operation_id: str | None = None
    ):
        identity, policy_digest = self.identity, self.plan.policy_digest
        try:
            receipt = await self.audit.emit(
                AuditEvent(
                    kind=kind,
                    owner_id=self.identity.owner_id,
                    generation=self.identity.generation,
                    phase=self.phase,
                    epoch=self.epoch,
                    result=result,
                    reason=reason,
                    operation_id=operation_id,
                ),
                durable=True,
            )
        except AuditUnavailableError:
            self._audit_failed()
            raise
        return PreparationReceipt(identity.generation, policy_digest, receipt.event_id)

    async def _save(self) -> None:
        try:
            async with self._persist_lock:
                await self._persist(self.serialize())
        except BaseException:
            self.lock_reasons.add("recovery_write_failed")
            if self.phase not in {Phase.CLOSING, Phase.CLOSED, Phase.LOCKED}:
                self._invalidate(Phase.LOCKED)
            raise

    def serialize(self) -> dict:
        return {
            "version": 1,
            "identity": asdict(self.identity),
            "policy_digest": self.plan.policy_digest,
            "authority_digest": self.plan.authority_digest,
            "parent_identity": asdict(self.parent.identity) if self.parent else None,
            "phase": str(self.phase),
            "epoch": self.epoch,
            "lock_reasons": sorted(self.lock_reasons),
            "last_activity": self.last_activity,
            "created_at": self.created_at,
            "idle_expires_at": self.idle_expires_at,
            "absolute_expires_at": self.absolute_expires_at,
            "preservation_expires_at": self.preservation_expires_at,
            "had_active_operations": bool(self._activities),
            "seal_started": self.seal_started,
            "setup_receipt": asdict(self.setup_receipt) if self.setup_receipt else None,
            "seal_receipt": asdict(self.seal_receipt) if self.seal_receipt else None,
            "stop_result": asdict(self.stop_result) if self.stop_result else None,
            "consumers_closed": self.consumers_closed,
            "compute_stop_result": asdict(self.compute_stop_result)
            if self.compute_stop_result is not None
            else None,
            "credential_revisions": [list(item) for item in self.credential_revisions],
            "maintenance": asdict(self.maintenance) if self.maintenance is not None else None,
        }

    def restore_deadlines(self, saved: dict) -> None:
        """Restore expiry, never authority; a recovery coordinator must verify receipts."""
        if self.phase != Phase.NEW:
            raise ControlDeniedError("cannot restore a live workspace control")
        self._invalidate(Phase.LOCKED)
        self.lock_reasons.add("recovery_required")
        maintenance = saved.get("maintenance")
        if maintenance is not None:
            try:
                self.maintenance = MaintenanceRecord(**maintenance)
                if (
                    not isinstance(self.maintenance.operation_id, str)
                    or not self.maintenance.operation_id
                    or self.maintenance.stage
                    not in {
                        "quiescing",
                        "fetching",
                        "setup",
                        "sealing",
                        "starting_consumers",
                        "complete",
                        "failed",
                    }
                    or self.maintenance.setup_outcome
                    not in {"not_started", "unknown", "success", "failed"}
                    or self.maintenance.cleanup_outcome not in {"unknown", "confirmed"}
                    or self.maintenance.fetch_outcome not in {None, "unknown", "success"}
                    or not all(
                        type(value) in (int, float) and math.isfinite(value)
                        for value in (
                            self.maintenance.started_at,
                            self.maintenance.setup_expires_at,
                        )
                    )
                    or self.maintenance.setup_expires_at < self.maintenance.started_at
                    or (
                        self.maintenance.stage == "complete"
                        and (
                            self.maintenance.setup_outcome != "success"
                            or self.maintenance.fetch_outcome == "unknown"
                            or self.maintenance.cleanup_outcome != "confirmed"
                            or self.maintenance.exit_code != 0
                        )
                    )
                ):
                    raise ValueError("invalid maintenance progress")
            except (TypeError, ValueError):
                self.lock_reasons.add("invalid_maintenance")
            else:
                if self.maintenance.stage != "complete":
                    self.lock_reasons.add("maintenance_unconfirmed")
                    self._setup_deadline = (
                        self._clock() + self.maintenance.setup_expires_at - self._utc_clock()
                    )
        try:
            last = float(saved["last_activity"])
            created = float(saved.get("created_at", last))
            idle = float(saved["idle_expires_at"])
            absolute = saved.get("absolute_expires_at")
            absolute = None if absolute is None else float(absolute)
            if not all(math.isfinite(value) for value in (created, last, idle)) or (
                absolute is not None and not math.isfinite(absolute)
            ):
                raise ValueError
            if last > self._utc_clock() or idle < last or created > last:
                raise ValueError
        except (KeyError, TypeError, ValueError):
            self.lock_reasons.add("invalid_deadline")
            return
        self.last_activity, self.idle_expires_at, self.absolute_expires_at = last, idle, absolute
        self.created_at = created
        self._idle_deadline = self._clock() + idle - self._utc_clock()
        self._absolute_deadline = (
            None if absolute is None else self._clock() + absolute - self._utc_clock()
        )
        idle_lock = self.limits.idle_network_lock_seconds
        self._idle_lock_deadline = (
            None if idle_lock is None else self._clock() + last + idle_lock - self._utc_clock()
        )
        if saved.get("had_active_operations"):
            self.lock_reasons.add("unconfirmed_activity")
        if saved.get("seal_started"):
            self.lock_reasons.add("seal_unconfirmed")
        if self.deadline_reason():
            self.lock_reasons.add("deadline")


class SandboxControlRuntime:
    """Process assembly and ownership registry, with no second authorization model."""

    def __init__(self, *, audit_path: Path | None = None, vault=None, upstream_ca_bundle=None):
        self.runtime_id = uuid.uuid4().hex
        self._upstream_ca_bundle = upstream_ca_bundle
        self.workspaces: dict[WorkspaceIdentity, WorkspaceControl] = {}
        self.pending_cleanup: dict[WorkspaceIdentity, WorkspaceControl] = {}
        self.closed: dict[WorkspaceIdentity, ClosedWorkspace] = {}
        self._cleanup_lock = asyncio.Lock()
        self._audit_path = audit_path
        self._audit: EventLog | None = None
        self._audit_config = None
        self._vault = vault
        self._egress = None
        self._proxies = {}
        self._allocation_reconcilers = {}
        self.allocation_errors = {}
        self._credential_scope_consents: set[str] = set()
        self._credential_scope_consent_lock = asyncio.Lock()
        self._close_task = None

    @property
    def vault(self):
        if self._vault is None:
            from koder_agent.auth.vault import SecretStore

            self._vault = SecretStore()
        return self._vault

    @property
    def egress(self):
        if self._egress is None:
            from .egress import EgressGate

            self._egress = EgressGate(self.vault, upstream_ca_bundle=self._upstream_ca_bundle)
        return self._egress

    def audit_for(self, config) -> EventLog:
        if self._close_task is not None:
            raise ControlDeniedError("sandbox runtime is closing")
        if self._audit is None:
            from koder_agent.harness.paths import harness_home_dir

            self._audit_config = config
            self._audit = EventLog(
                self._audit_path or harness_home_dir() / "sandbox-audit/v1/audit.sqlite",
                queue_size=config.queue_size,
                event_bytes=config.max_event_bytes,
                disk_bytes=config.max_bytes,
                retention_days=config.retention_days,
            )
        elif config != self._audit_config:
            raise ControlDeniedError("workspaces in one runtime must share sandbox.audit limits")
        return self._audit

    def register(self, control: WorkspaceControl) -> None:
        if self._close_task is not None:
            raise ControlDeniedError("sandbox runtime is closing")
        if control.identity.runtime_id != self.runtime_id:
            raise ValueError("workspace belongs to another sandbox runtime")
        if any(
            control.identity in group
            for group in (self.workspaces, self.pending_cleanup, self.closed)
        ):
            raise ValueError("workspace generation is already registered")
        if control.phase == Phase.CLOSED:
            raise ValueError("cannot register a closed workspace generation")
        self.workspaces[control.identity] = control
        control._registry = self

    def _retire(self, control: WorkspaceControl) -> None:
        identity = control.identity
        if control._registry is not self or control.phase != Phase.CLOSED:
            return
        self.workspaces.pop(identity, None)
        if (
            not control._close_persisted
            or control.stop_result is None
            or control.stop_result.status != "confirmed-deleted"
            or "revocation_unconfirmed" in control.lock_reasons
            or control.children
        ):
            self.pending_cleanup[identity] = control
            return
        self.closed[identity] = ClosedWorkspace(
            identity=identity,
            parent_identity=control.parent.identity if control.parent is not None else None,
            epoch=control.epoch,
            policy_digest=control.plan.policy_digest,
            stop_result=control.stop_result,
            lock_reasons=tuple(sorted(control.lock_reasons)),
            created_at=control.created_at,
            absolute_expires_at=control.absolute_expires_at,
        )
        self.pending_cleanup.pop(identity, None)
        control._allocation_cleanup_receipt = None
        control._registry = None
        if control._remove_parent_revoker is not None:
            control._remove_parent_revoker()
            control._remove_parent_revoker = None
        if control.parent is not None:
            control.parent.children.discard(control)
            self._retire(control.parent)

    async def relay_proxy(self):
        """A plain host-loopback forward proxy, reached only through stdio relays.

        Relayed bytes never cross a network, so the listener needs no outer TLS;
        every request still authenticates with its phase's proxy credentials.
        """
        from .proxy import ProxyServer

        if self._close_task is not None:
            raise ControlDeniedError("sandbox runtime is closing")
        proxy = self._proxies.get(("relay",))
        if proxy is None:
            proxy = self._proxies[("relay",)] = ProxyServer(self.egress, transport="relay")
        try:
            await proxy.start()
        except asyncio.CancelledError:
            raise
        except BaseException:
            await proxy.aclose()
            if self._proxies.get(("relay",)) is proxy:
                self._proxies.pop(("relay",))
            raise
        return proxy

    async def proxy_for(
        self, advertised_host: str, *, bind_host: str = "127.0.0.1", dual_loopback: bool = False
    ):
        from .gateway import GatewayServer

        if self._close_task is not None:
            raise ControlDeniedError("sandbox runtime is closing")
        key = (
            (bind_host, advertised_host, "paired")
            if dual_loopback
            else (bind_host, advertised_host)
        )
        proxy = self._proxies.get(key)
        if proxy is None:
            proxy = GatewayServer(
                self.egress,
                host=bind_host,
                forward_proxy=True,
                advertised_host=advertised_host,
                dual_loopback=dual_loopback,
            )
            self._proxies[key] = proxy
        try:
            await proxy.start()
        except asyncio.CancelledError:
            # The shared start task and listener belong to this runtime, not
            # to a single workspace waiting for them.
            raise
        except BaseException:
            await proxy.aclose()
            if self._proxies.get(key) is proxy:
                self._proxies.pop(key)
            raise
        return proxy

    async def stop_all(self) -> list[StopResult | BaseException]:
        return await asyncio.gather(
            *(
                control.emergency_stop()
                for control in self.workspaces.values()
                if control.phase != Phase.CLOSED
            ),
            return_exceptions=True,
        )

    async def confirm_allocation_cleanup(self, record: dict) -> None:
        """Join a durable compute deletion with this process's other cleanup facts."""
        identity = WorkspaceIdentity(
            record.get("runtime_id"),
            record.get("session_id"),
            record.get("node_id"),
            record.get("generation"),
        )
        control = self.pending_cleanup.get(identity)
        if (
            control is None
            or control.phase != Phase.CLOSED
            or record.get("backend") != control.plan.backend
            or record.get("request_state") != "deleted"
            or record.get("creation_settled") is not True
            or (record.get("stop_result") or {}).get("status") != "confirmed-deleted"
        ):
            return
        # The allocation has left the active catalog. Keep its value receipt if
        # the control save fails, so a retry never repeats native deletion.
        control._allocation_cleanup_receipt = record.copy()
        await self._finish_allocation_cleanups()

    async def _finish_allocation_cleanups(self) -> None:
        async with self._cleanup_lock:
            while True:
                ready = next(
                    (
                        control
                        for control in self.pending_cleanup.values()
                        if (
                            control._allocation_cleanup_receipt is not None
                            or control.compute_stop_result is not None
                            and control.compute_stop_result.status == "confirmed-deleted"
                        )
                        and not control.children
                        and "revocation_unconfirmed" not in control.lock_reasons
                        and (
                            control.consumers_closed
                            or control.stop_result is not None
                            and control.stop_result.status == "confirmed-deleted"
                        )
                    ),
                    None,
                )
                if ready is None:
                    return
                result = ready.compute_stop_result
                if ready._allocation_cleanup_receipt is not None:
                    stop = ready._allocation_cleanup_receipt["stop_result"]
                    result = StopResult(stop["status"], stop["reason"])
                await ready.finish_close(result)
                ready._allocation_cleanup_receipt = None

    def watch_allocations(self, scope):
        from .recovery import reconcile_allocations

        if self._close_task is not None:
            raise ControlDeniedError("sandbox runtime is closing")
        # Cleanup authorization remains on each durable generation. One observer
        # handles those already-requested cleanups for the known conversation.
        scope = {key: scope[key] for key in ("settings_origin", "root_session_id")}
        key = (str(scope["settings_origin"]), scope["root_session_id"])
        previous = self._allocation_reconcilers.get(key)
        if previous is not None and not previous.done():
            return previous
        self.allocation_errors.pop(key, None)

        async def reconcile():
            await self._finish_allocation_cleanups()
            await reconcile_allocations(on_cleanup=self.confirm_allocation_cleanup, **scope)

        task = asyncio.create_task(reconcile())
        self._allocation_reconcilers[key] = task

        def completed(result):
            if not result.cancelled():
                error = result.exception()
                if error is not None:
                    self.allocation_errors[key] = type(error).__name__

        task.add_done_callback(completed)
        return task

    async def aclose(self) -> None:
        from koder_agent.utils.async_tasks import await_owned_task

        if self._close_task is None:
            self._close_task = asyncio.create_task(self._close())
        await await_owned_task(self._close_task)

    async def _close(self) -> None:
        controls = (*self.workspaces.values(), *self.pending_cleanup.values())
        await self.stop_all()
        for task in self._allocation_reconcilers.values():
            task.cancel()
        await asyncio.gather(*self._allocation_reconcilers.values(), return_exceptions=True)
        await asyncio.gather(*(control.aclose() for control in controls))
        await asyncio.gather(*(proxy.aclose() for proxy in self._proxies.values()))
        if self._egress is not None:
            await self._egress.aclose()
        if self._vault is not None:
            await self._vault.lock()
        if self._audit is not None:
            await self._audit.aclose()
