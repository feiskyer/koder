"""Durable references for a conversation's compute workspace."""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from copy import deepcopy
from pathlib import Path

from agents.sandbox import Manifest
from agents.sandbox.entries import Dir
from filelock import FileLock

from koder_agent.harness.session_env import build_sandbox_env

from .manifest import ImportedFile, prepare_manifest
from .profile import conversation_reference as conversation_reference
from .profile import forget_workspace as forget_workspace
from .profile import remember_workspace as remember_workspace
from .profile import remembered_settings_origin as remembered_settings_origin
from .profile import remembered_workspace as remembered_workspace
from .profile import write_json as write_json
from .provider_options import resolve_environment_references
from .runtime_inputs import UNIX_RUNTIME_INPUTS
from .sessions import SandboxSessionError


def allocation_catalog_path(settings_origin: Path, root_session_id: str) -> Path:
    return conversation_reference(settings_origin, root_session_id).with_suffix(".allocations.json")


def _allocation_catalog(settings_origin: Path, root_session_id: str) -> dict:
    path = allocation_catalog_path(settings_origin, root_session_id)
    if not path.exists():
        return {
            "version": 1,
            "settings_origin": str(settings_origin.resolve()),
            "root_session_id": root_session_id,
            "allocations": {},
        }
    value = json.loads(path.read_text())
    if (
        not isinstance(value, dict)
        or value.get("version") != 1
        or value.get("settings_origin") != str(settings_origin.resolve())
        or value.get("root_session_id") != root_session_id
        or not isinstance(value.get("allocations"), dict)
    ):
        raise SandboxSessionError("sandbox allocation catalog is invalid; it was not overwritten")
    return value


def _allocation_record(value: object) -> dict:
    if not isinstance(value, dict) or value.get("version") != 1:
        raise SandboxSessionError("unsupported sandbox allocation record")
    value.setdefault("superseded", False)
    value.setdefault("backend_context", {})
    if type(value["superseded"]) is not bool:
        raise SandboxSessionError("invalid allocation replacement state")
    if not isinstance(value["backend_context"], dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value["backend_context"].items()
    ):
        raise SandboxSessionError("invalid allocation backend context")
    generation = value.get("generation")
    if (
        not isinstance(generation, str)
        or len(generation) != 32
        or any(char not in "0123456789abcdef" for char in generation)
    ):
        raise SandboxSessionError("invalid sandbox allocation generation")
    for key in (
        "backend",
        "origin",
        "settings_origin",
        "session_id",
        "root_session_id",
        "node_id",
        "data_root",
    ):
        if not isinstance(value.get(key), str) or not value[key]:
            raise SandboxSessionError("sandbox allocation ownership is incomplete")
    for key in ("origin", "settings_origin", "data_root"):
        if not Path(value[key]).is_absolute():
            raise SandboxSessionError("sandbox allocation paths must be absolute")
    if (
        value.get("request_state")
        not in {"intent", "requesting", "acquired", "unconfirmed", "deleted"}
        or type(value.get("creation_settled")) is not bool
        or type(value.get("cleanup_requested")) is not bool
    ):
        raise SandboxSessionError("invalid sandbox allocation state")
    if value["request_state"] == "deleted" and not value["creation_settled"]:
        raise SandboxSessionError("unsettled allocation cannot be declared deleted")
    if not isinstance(value.get("resource_ids"), dict) or any(
        not isinstance(key, str) or not isinstance(item, str)
        for key, item in value["resource_ids"].items()
    ):
        raise SandboxSessionError("invalid sandbox allocation resource identities")
    return value


def save_allocation(value: dict) -> dict:
    """Persist one generation and retain a scoped reference across /fresh."""
    value = _allocation_record(deepcopy(value))
    catalog_path = allocation_catalog_path(Path(value["settings_origin"]), value["root_session_id"])
    catalog_path.parent.mkdir(parents=True, exist_ok=True)
    with FileLock(str(catalog_path) + ".lock", mode=0o600):
        catalog = _allocation_catalog(Path(value["settings_origin"]), value["root_session_id"])
        path = Path(value["data_root"]) / "allocations" / f"{value['generation']}.json"
        if path.exists():
            previous = _allocation_record(json.loads(path.read_text()))
            if any(
                previous[key] != value[key]
                for key in (
                    "backend",
                    "origin",
                    "settings_origin",
                    "session_id",
                    "root_session_id",
                    "node_id",
                    "data_root",
                    "generation",
                )
            ):
                raise SandboxSessionError("sandbox allocation generation cannot change ownership")
            if previous["request_state"] == "deleted":
                return previous
            value["cleanup_requested"] |= previous["cleanup_requested"]
            value["superseded"] |= previous["superseded"]
            if previous["backend_context"]:
                if (
                    value["backend_context"]
                    and value["backend_context"] != previous["backend_context"]
                ):
                    raise SandboxSessionError("allocation cannot change backend context")
                value["backend_context"] = previous["backend_context"]
            if previous["request_state"] != "intent" and previous["creation_settled"]:
                value["creation_settled"] = True
            for key, resource in previous["resource_ids"].items():
                if key in value["resource_ids"] and value["resource_ids"][key] != resource:
                    raise SandboxSessionError(
                        "allocation generation cannot rebind a resource identity"
                    )
                value["resource_ids"][key] = resource
            reference = {key: value[key] for key in ("data_root", "session_id", "node_id")}
            if previous == value and catalog["allocations"].get(value["generation"]) == reference:
                return previous
        write_json(path, value)
        entries = catalog["allocations"]
        if value["request_state"] == "deleted" and value["creation_settled"]:
            entries.pop(value["generation"], None)
        else:
            entries[value["generation"]] = {
                "data_root": value["data_root"],
                "session_id": value["session_id"],
                "node_id": value["node_id"],
            }
        write_json(catalog_path, catalog)
    return value


def load_allocations(
    *,
    settings_origin: Path,
    root_session_id: str,
    session_id: str | None = None,
    node_id: str | None = None,
) -> list[dict]:
    """Read only references belonging to this conversation's catalog."""
    catalog = _allocation_catalog(settings_origin, root_session_id)
    result = []
    for generation, reference in catalog["allocations"].items():
        if not isinstance(reference, dict):
            raise SandboxSessionError("invalid sandbox allocation reference")
        if (
            session_id is not None
            and reference.get("session_id") != session_id
            or node_id is not None
            and reference.get("node_id") != node_id
        ):
            continue
        root = Path(reference.get("data_root", ""))
        if (
            not root.is_absolute()
            or not isinstance(generation, str)
            or len(generation) != 32
            or any(char not in "0123456789abcdef" for char in generation)
        ):
            raise SandboxSessionError("invalid sandbox allocation reference path")
        path = root / "allocations" / f"{generation}.json"
        value = _allocation_record(json.loads(path.read_text()))
        if (
            value["generation"] != generation
            or value["data_root"] != str(root)
            or value["settings_origin"] != str(settings_origin.resolve())
            or value["root_session_id"] != root_session_id
            or any(value[key] != reference.get(key) for key in ("session_id", "node_id"))
        ):
            raise SandboxSessionError("sandbox allocation reference has different ownership")
        if value["request_state"] != "deleted":
            result.append(value)
    return result


def load_allocation_generation(data_root: Path, generation: str) -> dict:
    """Read a known generation, including a confirmed deleted predecessor."""
    if (
        not isinstance(generation, str)
        or len(generation) != 32
        or any(char not in "0123456789abcdef" for char in generation)
    ):
        raise SandboxSessionError("invalid sandbox allocation generation")
    value = _allocation_record(
        json.loads((data_root / "allocations" / f"{generation}.json").read_text())
    )
    if value["generation"] != generation or value["data_root"] != str(data_root):
        raise SandboxSessionError("sandbox allocation generation has different ownership")
    return value


def allocation_blocker(
    data_root: Path,
    *,
    origin: Path,
    session_id: str,
    node_id: str,
    records: list[dict],
    sdk_record: dict | None,
) -> str | None:
    local = [
        value
        for value in records
        if Path(value["data_root"]) == data_root
        and value["session_id"] == session_id
        and value["node_id"] == node_id
    ]
    saved_generation = (
        ((sdk_record or {}).get("control") or {}).get("identity", {}).get("generation")
    )
    for value in local:
        if value["origin"] != str(origin.resolve()):
            raise SandboxSessionError("allocation belongs to a different project origin")
        if (
            value["request_state"] != "deleted"
            and not value["superseded"]
            and value["generation"] != saved_generation
        ):
            return "an allocation survived without matching SDK state; inspect or stop its owned generation, then use /sandbox fresh or explicitly recover the saved snapshot"
    control_path = data_root / "control.json"
    if control_path.exists():
        control = json.loads(control_path.read_text())
        identity = control.get("identity", {})
        if identity.get("session_id") != session_id or identity.get("node_id") != node_id:
            raise SandboxSessionError("control record has different conversation ownership")
        generation = identity.get("generation")
        if (
            not isinstance(generation, str)
            or len(generation) != 32
            or any(char not in "0123456789abcdef" for char in generation)
        ):
            raise SandboxSessionError("control record has an invalid allocation generation")
        if generation != saved_generation and not any(
            value["generation"] == generation for value in local
        ):
            archived = data_root / "allocations" / f"{generation}.json"
            if archived.is_file():
                value = _allocation_record(json.loads(archived.read_text()))
                if (
                    value["generation"] != generation
                    or value["data_root"] != str(data_root)
                    or value["origin"] != str(origin.resolve())
                    or value["session_id"] != session_id
                    or value["node_id"] != node_id
                ):
                    raise SandboxSessionError("archived allocation has different ownership")
                if value["request_state"] == "deleted" and value["creation_settled"]:
                    return None
            if (control.get("stop_result") or {}).get("status") != "confirmed-deleted":
                return "a control record has no matching SDK/allocation state; preserve it and inspect before starting another generation"
    return None


def control_generation(data_root: Path) -> str | None:
    path = data_root / "control.json"
    if not path.exists():
        return None
    value = json.loads(path.read_text())
    generation = value.get("identity", {}).get("generation")
    if (
        not isinstance(generation, str)
        or len(generation) != 32
        or any(char not in "0123456789abcdef" for char in generation)
    ):
        raise SandboxSessionError("control record has an invalid generation")
    return generation


def persist_control_allocation(
    data_root: Path,
    *,
    control: dict,
    allocation: dict,
    initial: bool,
    expected_generation: str | None,
) -> dict:
    """CAS the current generation; late old saves only update their own archive."""
    data_root.mkdir(parents=True, exist_ok=True)
    generation = allocation["generation"]
    with FileLock(str(data_root / "control.lock"), mode=0o600):
        current = control_generation(data_root)
        if initial and current != expected_generation:
            raise SandboxSessionError(
                "workspace generation changed before allocation; reload its control record"
            )
        result = save_allocation(allocation)
        if current is not None and current != generation and initial:
            previous = json.loads((data_root / "control.json").read_text())
            write_json(data_root / "control-history" / f"{current}.json", previous)
        if initial or current == generation:
            write_json(data_root / "control.json", control)
        else:
            write_json(data_root / "control-history" / f"{generation}.json", control)
        if initial:
            remember_workspace(Path(allocation["origin"]), allocation["session_id"], data_root)
        return result


def request_allocation_cleanup(
    *, supersede: bool = False, exclude_generation: str | None = None, **scope
) -> list[dict]:
    records = load_allocations(**scope)
    requested = []
    for record in records:
        if record["generation"] == exclude_generation:
            continue
        record["cleanup_requested"] = True
        record["superseded"] |= supersede
        save_allocation(record)
        requested.append(record)
    return requested


async def cleanup_allocations(
    *,
    requested_only: bool = False,
    generation: str | None = None,
    on_cleanup: Callable[[dict], Awaitable[None]] | None = None,
    **scope,
) -> list[dict]:
    """Stop recorded generations without preparing or creating any compute."""
    import asyncio
    from dataclasses import asdict

    from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

    from .backend_control import BackendControlError, backend_control_for
    from .config import SandboxConfigV1
    from .control import ExecutionPlan, StopResult

    records = await run_sync_owned(load_allocations, **scope)
    results = []
    for record in records:
        if generation is not None and record["generation"] != generation:
            continue
        if requested_only and not record["cleanup_requested"]:
            continue
        record["cleanup_requested"] = True
        await run_sync_owned(save_allocation, record)
        if record["request_state"] == "intent" and record["creation_settled"]:
            result = StopResult("confirmed-deleted", "native-allocation-not-requested")
        else:
            try:
                adapter = backend_control_for(
                    ExecutionPlan(
                        record["backend"],
                        record.get("policy_digest", "allocation"),
                        SandboxConfigV1(),
                        "HostToolsOnly",
                    )
                )
            except BackendControlError:
                result = StopResult("unconfirmed", "saved-backend-owner-cleanup-not-supported")
            else:
                try:
                    result = await adapter.terminate_by_owner(
                        record["generation"],
                        creation_settled=record["creation_settled"],
                        expected_context=record["backend_context"],
                    )
                except Exception:
                    result = StopResult("unconfirmed", "saved-backend-cleanup-failed")
                finally:
                    await adapter.aclose()
        record["stop_result"] = asdict(result)
        record["request_state"] = (
            "deleted" if result.status == "confirmed-deleted" else "unconfirmed"
        )

        async def save_and_notify():
            stored = await run_sync_owned(save_allocation, record)
            if on_cleanup is not None:
                await on_cleanup(stored)

        await await_owned_task(asyncio.create_task(save_and_notify()))
        results.append({"generation": record["generation"], **asdict(result)})
    return results


async def reconcile_allocations(
    *, interval: float = 3, on_cleanup: Callable[[dict], Awaitable[None]] | None = None, **scope
) -> None:
    """Retry explicit cleanup requests while this Koder process owns the task."""
    import asyncio

    from koder_agent.utils.async_tasks import run_sync_owned

    delay = interval
    while True:
        records = await run_sync_owned(load_allocations, **scope)
        if not any(record["cleanup_requested"] for record in records):
            return
        await cleanup_allocations(requested_only=True, on_cleanup=on_cleanup, **scope)
        await asyncio.sleep(delay)
        delay = min(30, delay * 2)


def load_record(
    data_root: Path, *, origin: Path, session_id: str, backend: str, policy_digest: str
) -> dict | None:
    path = data_root / "state.json"
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, dict) or payload.get("version") != 1:
            raise ValueError("unsupported record")
        if (
            payload.get("origin") != str(origin.resolve())
            or payload.get("session_id") != session_id
        ):
            raise ValueError("different conversation")
        if not isinstance(payload.get("sandbox_state"), dict):
            raise ValueError("missing compute state")
    except (ValueError, TypeError, OSError):
        raise SandboxSessionError(
            "sandbox recovery state is invalid for this conversation"
        ) from None
    if payload.get("backend") != backend or payload.get("policy_digest") != policy_digest:
        raise SandboxSessionError(
            "sandbox configuration changed since the saved workspace; use /sandbox fresh to "
            "start with the new settings, or restore the previous configuration to resume"
        )
    return payload


def ephemeral_entries(entries):
    result = {}
    for path, entry in entries.items():
        if entry.ephemeral:
            result[path] = entry
        elif isinstance(entry, Dir):
            children = ephemeral_entries(entry.children)
            if children:
                result[path] = entry.model_copy(update={"children": children})
    return result


def merge_ephemeral_entries(saved, current):
    result = dict(saved)
    for path, entry in current.items():
        previous = result.get(path)
        if isinstance(entry, Dir) and not entry.ephemeral and isinstance(previous, Dir):
            result[path] = previous.model_copy(
                update={"children": merge_ephemeral_entries(previous.children, entry.children)}
            )
        else:
            result[path] = entry
    return result


async def restore_inputs(
    *, record, client, options, origin, data_root, policy, authorize_read, runtime_grants=()
):
    """Rebind runtime authority without importing fresh copies over saved work."""
    raw = policy.raw.get("manifest") or {}
    trusted = Manifest.model_validate(resolve_environment_references(raw))
    fresh = await prepare_manifest(
        origin=origin,
        staging_parent=data_root / "inputs",
        authorize_read=authorize_read,
        manifest_data={
            "root": raw.get("root", record["sandbox_state"]["manifest"]["root"]),
            "entries": ephemeral_entries(trusted.entries),
            "environment": raw.get("environment", {}),
        },
        environment=build_sandbox_env(backend_id=client.backend_id),
        mount_credential_exposure=policy.raw.get("mountCredentialExposure"),
        import_project=False,
    )
    try:
        state = client.deserialize_session_state(deepcopy(record["sandbox_state"]))
        current_runtime_paths = {grant.path for grant in runtime_grants}
        # Path grants in Koder records only refer to previously authorized frozen
        # inputs. New host mappings must come through the current manifest loader.
        for grant in state.manifest.extra_path_grants:
            if (
                grant.host_path is not None
                or not grant.read_only
                or (
                    not Path(grant.path).is_relative_to(data_root / "inputs")
                    and grant.path not in UNIX_RUNTIME_INPUTS
                    and grant.path not in current_runtime_paths
                )
            ):
                raise SandboxSessionError("saved sandbox contains an unrecognized host path grant")
        state.manifest = state.manifest.model_copy(
            update={
                "entries": merge_ephemeral_entries(state.manifest.entries, fresh.manifest.entries),
                "environment": fresh.manifest.environment,
                "extra_path_grants": (
                    *(
                        grant
                        for grant in state.manifest.extra_path_grants
                        if grant.path not in UNIX_RUNTIME_INPUTS | current_runtime_paths
                    ),
                    *fresh.manifest.extra_path_grants,
                    *runtime_grants,
                ),
            }
        )
        state = state.rebind_persisted_path_grants(fresh.manifest)
        state = state.rebind_persisted_mount_authority(
            fresh.manifest,
            provider_backend_id=client.backend_id,
        )
        for option_field, state_field in (
            ("env", "env"),
            ("envs", "base_envs"),
            ("env_vars", "base_env_vars"),
        ):
            if state_field in type(state).model_fields:
                setattr(state, state_field, getattr(options, option_field, None) or {})
        fresh.manifest = state.manifest
        fresh.imported = {
            **{
                path: ImportedFile(
                    Path(item["source"]),
                    item["sha256"],
                    item["mode"],
                    item.get("materialized_mode"),
                )
                for path, item in record.get("imported", {}).items()
            },
            **fresh.imported,
        }
        fresh.source_roots = {
            **{path: Path(source) for path, source in record.get("source_roots", {}).items()},
            **fresh.source_roots,
        }
        return fresh, state
    except BaseException:
        fresh.cleanup()
        raise
