"""Observed workspace transitions for independently authorized credentials."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from .control import Admission, ExecutionPlan, Phase, PreparationReceipt, WorkspaceControl

if TYPE_CHECKING:
    from koder_agent.auth.vault import SecretStore

    from .sdk_binding import ManagedSandbox


class AuthTransitionDeniedError(PermissionError):
    """A credential's declared control transition is no longer current."""


@dataclass(eq=False)
class WorkspaceAuthTransition:
    """An in-process observation record; it contains no credential or grant."""

    kind: str
    control: WorkspaceControl
    admission: Admission
    plan: ExecutionPlan
    vault: SecretStore
    vault_epoch: int
    issuer: WorkspaceAuthTransitions = field(repr=False)
    matches_context: Callable[[], bool] = field(repr=False)
    parent_transition: WorkspaceAuthTransition | None = field(default=None, repr=False)
    content_update_identity: object | None = field(default=None, repr=False)
    maintenance_identity: object | None = field(default=None, repr=False)
    maintenance_operation_id: str | None = None
    first_sealing_epoch: int | None = None
    prior_setup_receipt: PreparationReceipt | None = None
    prior_seal_receipt: PreparationReceipt | None = None
    ancestor_epoch: int | None = None
    epoch: int | None = None
    finished_admission: Admission | None = None


class WorkspaceAuthTransitions:
    """Verify phase facts without reading secrets or restoring send authority.

    The credential owner supplies its own immutable-context check and calls
    ``observe`` from its existing control revoker. Failed observation remains
    that owner's responsibility to revoke. Completed parent records remain
    current only until their owner revokes or starts another transition.
    """

    def __init__(self, sandbox: ManagedSandbox):
        self.sandbox = sandbox
        self._current: WorkspaceAuthTransition | None = None
        self._completed: WorkspaceAuthTransition | None = None
        self._closed = False

    def _capture(self) -> tuple[WorkspaceControl, Admission]:
        sandbox = self.sandbox
        if (
            self._closed
            or sandbox.closed
            or not sandbox.policy.enabled
            or sandbox.policy.enhancement is None
            or sandbox.policy.raw.get("executionMode", "workspace") != "workspace"
            or sandbox.control is None
            or sandbox.workspace is None
        ):
            raise AuthTransitionDeniedError("authorization requires a prepared version 1 workspace")
        control = sandbox.control
        return control, control.capture(setup=control.phase == Phase.SETUP)

    def begin(
        self,
        kind: str,
        *,
        parent: WorkspaceAuthTransition | None = None,
        matches_context: Callable[[], bool],
    ) -> WorkspaceAuthTransition:
        """Capture one declared transition while its old transport admission exists."""
        control, admission = self._capture()
        if kind not in {"seal", "content", "maintenance"} or admission.phase != (
            Phase.SETUP if kind == "seal" else Phase.RUN
        ):
            raise AuthTransitionDeniedError("transition kind does not match admission")
        if self._current is not None:
            raise AuthTransitionDeniedError("transition is already in progress")
        if parent is not None and (
            kind not in {"content", "maintenance"}
            or not isinstance(parent, WorkspaceAuthTransition)
            or parent.kind != kind
            or control.parent is not parent.control
            or admission.ancestors != (parent.admission,)
            or parent.issuer._current is not parent
            or not parent.issuer._matches(parent)
            or parent.epoch is not None
            or parent.ancestor_epoch is not None
        ):
            raise AuthTransitionDeniedError("parent transition is not linked")
        if not matches_context():
            raise AuthTransitionDeniedError("transition authorization context changed")
        vault = self.sandbox.control_runtime.vault
        proof = WorkspaceAuthTransition(
            kind,
            control,
            admission,
            control.plan,
            vault,
            vault._epoch,
            self,
            matches_context,
            parent,
        )
        if kind == "content" and parent is None and control._content_update_active:
            proof.content_update_identity = control._content_update_identity
        if kind == "maintenance" and parent is None:
            operation = control.maintenance
            if (
                not control._maintenance_active
                or control._maintenance_identity is None
                or operation is None
                or operation.stage != "quiescing"
                or operation.setup_outcome != "not_started"
            ):
                raise AuthTransitionDeniedError("maintenance capture is not active")
            proof.maintenance_identity = control._maintenance_identity
            proof.maintenance_operation_id = operation.operation_id
            proof.prior_setup_receipt = control.setup_receipt
            proof.prior_seal_receipt = control.seal_receipt
        self._completed = None
        self._current = proof
        return proof

    def _matches(self, proof: WorkspaceAuthTransition) -> bool:
        control = proof.control
        return (
            proof.issuer is self
            and not self._closed
            and not self.sandbox.closed
            and self.sandbox.control is control
            and control.identity == proof.admission.identity
            and (
                control.plan == proof.plan
                if proof.parent_transition is not None
                else control.plan is proof.plan
            )
            and self.sandbox.control_runtime.vault is proof.vault
            and proof.vault._epoch == proof.vault_epoch
            and control._stop_task is None
            and (
                proof.content_update_identity is None
                or control._content_update_identity is proof.content_update_identity
            )
            and (
                proof.maintenance_identity is None
                or control._maintenance_identity is proof.maintenance_identity
            )
            and proof.matches_context()
        )

    @staticmethod
    def _root_active(proof: WorkspaceAuthTransition) -> bool:
        control = proof.control
        if proof.kind == "content":
            return control._content_update_active
        if proof.kind == "maintenance":
            return (
                control._maintenance_active
                and proof.maintenance_identity is not None
                and control._maintenance_identity is proof.maintenance_identity
                and control.maintenance is not None
                and control.maintenance.operation_id == proof.maintenance_operation_id
            )
        return False

    def _finished_parent(self, proof: WorkspaceAuthTransition) -> bool:
        parent = proof.parent_transition
        if (
            parent is None
            or proof.control.parent is not parent.control
            or proof.admission.ancestors != (parent.admission,)
            or parent.issuer._completed is not parent
            or parent.finished_admission is None
            or not parent.issuer._matches(parent)
        ):
            return False
        try:
            _, admission = parent.issuer._capture()
            return admission == parent.finished_admission and (
                parent.issuer._finished_parent(parent)
                if parent.parent_transition is not None
                else parent.issuer._root_active(parent)
            )
        except PermissionError:
            return False

    def observe(self) -> bool:
        """Observe the active proof from the credential owner's control revoker."""
        return self._current is not None and self._observe(self._current)

    def _observe(self, proof: WorkspaceAuthTransition) -> bool:
        if self._current is not proof or not self._matches(proof):
            return False
        control, parent = proof.control, proof.parent_transition
        if parent is None:
            try:
                ancestors = () if control.parent is None else (control.parent.capture(),)
            except PermissionError:
                return False
            if ancestors != proof.admission.ancestors:
                return False
        elif control.phase == Phase.LOCKED:
            # Descendant revokers run before their parents' listeners. Observe
            # the root seal and each exact ancestor-only lock recursively.
            if (
                proof.epoch is not None
                or proof.kind not in {"content", "maintenance"}
                or control.lock_reasons != {"ancestor_revoked"}
                or control.epoch != proof.admission.epoch + 1
                or control.parent is not parent.control
                or proof.admission.ancestors != (parent.admission,)
                or not parent.issuer._observe(parent)
            ):
                return False
            proof.ancestor_epoch = control.epoch
            return True
        elif not self._finished_parent(proof):
            return False
        if parent is None and proof.kind == "maintenance":
            return self._observe_maintenance(proof)
        expected = proof.admission.epoch + (2 if parent is not None else 1)
        if (
            control.phase != Phase.SEALING
            or control.epoch != expected
            or proof.epoch not in (None, expected)
            or control.lock_reasons
            or control.deadline_reason() is not None
            or (parent is not None and proof.ancestor_epoch != proof.admission.epoch + 1)
            or (proof.kind == "content" and parent is None and not control._content_update_active)
        ):
            return False
        if proof.kind == "content" and parent is None:
            identity = control._content_update_identity
            if identity is None:
                return False
            proof.content_update_identity = identity
        proof.epoch = control.epoch
        return True

    def _observe_maintenance(self, proof: WorkspaceAuthTransition) -> bool:
        control, operation = proof.control, proof.control.maintenance
        if (
            not self._root_active(proof)
            or control.phase != Phase.SEALING
            or control.lock_reasons
            or control.deadline_reason() is not None
        ):
            return False
        first = proof.admission.epoch + 1
        if control.epoch == first:
            if (
                proof.epoch not in (None, first)
                or operation.stage != "quiescing"
                or operation.setup_outcome != "not_started"
            ):
                return False
            proof.first_sealing_epoch = proof.epoch = first
            return True
        if (
            control.epoch != first + 1
            or proof.first_sealing_epoch != first
            or proof.epoch not in (first, first + 1)
            or operation.stage not in {"setup", "sealing"}
            or operation.setup_outcome != "success"
            or operation.exit_code != 0
        ):
            return False
        # begin_seal revokes before writing receipts; RUN validation requires
        # the new receipts before any caller may restore credentials.
        proof.epoch = control.epoch
        return True

    def validate(self, proof: WorkspaceAuthTransition) -> tuple[WorkspaceControl, Admission]:
        """Require the exact observed transition before a caller restores grants."""
        if proof is None or proof is not self._current:
            raise AuthTransitionDeniedError("continuation token is not current")
        return self._validate_run_admission(proof)

    def validate_completed(
        self, proof: WorkspaceAuthTransition
    ) -> tuple[WorkspaceControl, Admission]:
        """Validate credential maintenance while the completed transaction is open.

        This does not grant model-request admission. The original coordinator
        must still be in its transaction; later RUN use follows the
        consumer's ordinary admission checks.
        """
        if (
            proof is None
            or proof is not self._completed
            or proof.kind not in {"content", "maintenance"}
            or proof.finished_admission is None
        ):
            raise AuthTransitionDeniedError("completed transition token is not current")
        control, admission = self._validate_run_admission(proof)
        if admission != proof.finished_admission:
            raise AuthTransitionDeniedError("completed transition admission changed")
        return control, admission

    def _validate_run_admission(
        self, proof: WorkspaceAuthTransition
    ) -> tuple[WorkspaceControl, Admission]:
        control, admission = self._capture()
        parent = proof.parent_transition
        ancestors = proof.admission.ancestors
        if parent is not None:
            if not self._finished_parent(proof):
                raise AuthTransitionDeniedError("parent transition is not complete")
            ancestors = (parent.finished_admission,)
        if (
            not self._matches(proof)
            or proof.epoch is None
            or admission.phase != Phase.RUN
            or admission.epoch != proof.epoch
            or admission.policy_digest != proof.admission.policy_digest
            or admission.authority_digest != proof.admission.authority_digest
            or admission.ancestors != ancestors
            or (
                proof.kind in {"content", "maintenance"}
                and parent is None
                and not self._root_active(proof)
            )
            or (
                proof.kind == "maintenance"
                and parent is None
                and (
                    proof.first_sealing_epoch != proof.admission.epoch + 1
                    or proof.epoch != proof.admission.epoch + 2
                    or control.maintenance.stage not in {"starting_consumers", "complete"}
                    or control.maintenance.setup_outcome != "success"
                    or control.maintenance.exit_code != 0
                    or control.setup_receipt == proof.prior_setup_receipt
                    or control.seal_receipt == proof.prior_seal_receipt
                )
            )
            or not control._receipts_valid()
        ):
            raise AuthTransitionDeniedError("controlled transition did not complete")
        return control, admission

    def complete(self, proof: WorkspaceAuthTransition) -> Admission:
        """Publish successful completion for children after the caller's last await."""
        _, admission = self.validate(proof)
        proof.finished_admission = admission
        self._completed = proof
        self._current = None
        return admission

    def revoke(self) -> None:
        self._current = self._completed = None

    def close(self) -> None:
        self._closed = True
        self.revoke()
