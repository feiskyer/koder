"""Operator views for the active sandbox; no model-facing management tools."""

from __future__ import annotations

from datetime import datetime, timezone


def _bridge_summary(record, files):
    summary = (
        f"MCP bridge {record['id']}: {record['receiver']['public_tool']}\n"
        f"call: {record['call_outcome']}; return_transfer: {record['return_transfer_outcome']}; "
        f"copy_cleanup: {record['cleanup_outcome']}"
    )
    artifacts = [
        item for item in files.content.artifacts if item["id"] in record["returned_artifacts"]
    ]
    return summary + "".join(
        f"\nworkspace file: {files.root / item['path']}; artifact: {item['id']}"
        for item in artifacts
    )


def _bridge_text(result):
    import json

    if isinstance(result, str):
        return result
    if isinstance(result, dict):
        return json.dumps(result, ensure_ascii=False)
    content = result if isinstance(result, list) else result.content
    return "\n".join(
        item["text"] if isinstance(item, dict) else item.text
        for item in content
        if (item.get("type") if isinstance(item, dict) else getattr(item, "type", None)) == "text"
    )


async def bridge_command(sandbox, args, *, agent=None, hooks=None):
    """Run an explicitly selected host MCP adapter or receive its retained result."""
    import json
    from dataclasses import asdict

    from koder_agent.harness.sandbox.mcp_file_bridge import bridge_targets, call_bridge

    usage = (
        "Usage: /sandbox bridge [list | status [call-id] | receive <call-id> | "
        "call <public-tool> <adapter-id> '<sources-json>' '<arguments-json>']"
    )
    if sandbox is None or sandbox.control is None or sandbox.files is None:
        return "MCP file bridge requires an existing prepared version 1 workspace."
    service = sandbox.file_bridge()
    operation = args[0] if args else "list"
    record = None
    try:
        if operation == "list" and len(args) <= 1:
            targets = bridge_targets(sandbox, agent) if agent is not None else ()
            return (
                "MCP file bridge targets:\n"
                + ("\n".join(f"{name}: {adapter}" for name, adapter in targets) or "none")
                + f"\nPrivate copies: {service.data_root / 'copies'}"
                + "\nHost server access must already include these copies; its restrictions are cooperative."
            )
        if operation == "status" and len(args) <= 2:
            records = [
                item
                for item in sandbox.files.content.bridge_calls
                if item["identity"] == asdict(sandbox.control.identity)
                and (len(args) == 1 or item["id"] == args[1])
            ]
            return (
                "\n".join(_bridge_summary(item, sandbox.files) for item in records)
                or "No matching MCP bridge call."
            )
        if operation == "receive" and len(args) == 2:
            result = await service.receive(args[1])
            record = next(
                item for item in sandbox.files.content.bridge_calls if item["id"] == args[1]
            )
        elif operation == "call" and len(args) == 5 and agent is not None:
            sources, arguments = json.loads(args[3]), json.loads(args[4])
            if not isinstance(sources, dict) or not isinstance(arguments, dict):
                return usage
            record, result = await call_bridge(
                sandbox, agent, args[1], args[2], sources, arguments, hooks=hooks
            )
        else:
            return usage
        return _bridge_summary(record, sandbox.files) + "\n" + _bridge_text(result)
    except Exception as error:
        identifier = getattr(
            error,
            "bridge_call_id",
            (record or {}).get("id")
            or (args[1] if operation == "receive" and len(args) == 2 else ""),
        )
        record = next(
            (item for item in sandbox.files.content.bridge_calls if item["id"] == identifier), None
        )
        if record is None:
            return f"MCP file bridge not started: {error}"
        hint = " Do not repeat the MCP call." if record["call_outcome"] != "not_started" else ""
        return _bridge_summary(record, sandbox.files) + f"\nMCP file bridge failed: {error}.{hint}"


def compute_exposure_summary(policy) -> str:
    from koder_agent.harness.sandbox.provider_options import (
        PROVIDER_ENVIRONMENT_FIELDS,
        has_environment_reference,
    )

    raw = getattr(policy, "raw", {})
    configured = dict(((raw.get("manifest") or {}).get("environment") or {}).get("value", {}))
    options = raw.get("clientOptions") or {}
    for section in PROVIDER_ENVIRONMENT_FIELDS:
        configured.update(options.get(section) or {})
    references = sum(has_environment_reference(value) for value in configured.values())
    mounts = raw.get("mountCredentialExposure") or {}
    return (
        f"compute_env: declared literal={len(configured) - references}, $env={references}; values hidden\n"
        f"mount_credential_passthrough: mountScoped={len(mounts.get('mountScoped', []))}, broad={len(mounts.get('broad', []))}\n"
        "Exposure boundary: supplied literal/$env/session environment and mount credentials are visible in compute. "
        "Proxy revocation blocks future managed requests; it does not remove values already copied into compute."
    )


def workspace_details(sandbox) -> str:
    from koder_agent.harness.sandbox.manifest import InputBudget

    if sandbox is None:
        return "Workspace details: not started."
    prepared = getattr(sandbox, "prepared", None)
    files = getattr(sandbox, "files", None)
    content = getattr(files, "content", None)
    record = getattr(sandbox, "recovery_record", None) or {}
    manifest = getattr(prepared, "manifest", None)
    lines = [
        f"project_source: {getattr(sandbox, 'origin', 'unknown')}",
        f"workspace_root: {getattr(manifest, 'root', 'unknown')}; cwd: {getattr(sandbox, 'cwd', 'unknown')}",
        f"content_revision: {getattr(content, 'revision', 'unknown')} (host export baseline)",
    ]
    if prepared is not None:
        summary = (
            {key: getattr(prepared, "input_" + key) for key in ("bytes", "files", "entries")}
            if prepared.input_summary_known
            else None
        )
    else:
        budget = InputBudget()
        budget.restore(record.get("input_summary"))
        summary = budget.summary()
    lines.append(f"input_budget: {'known' if summary is not None else 'unknown'}")
    for key in ("bytes", "files", "entries"):
        value = summary[key] if summary is not None else "unknown"
        lines.append(f"input_{key}: {value}")
    if summary is None:
        lines.append("input_budget_recovery: start a new generation before adding inputs")
    sources = getattr(prepared, "source_roots", None) or record.get("source_roots", {})
    for path, source in sorted(sources.items()):
        lines.append(f"input_binding: {path} <- {source}")
    packages = getattr(sandbox, "capability_packages", None)
    saved_packages = (
        packages.saved_state()
        if packages is not None
        else (record.get("content") or {}).get("packages", {})
    )
    lines.append(f"packages: {len(saved_packages.get('packages', {}))} published records")
    for name, package in sorted(saved_packages.get("packages", {}).items()):
        lines.append(
            f"package {name}: {package.get('root', 'unknown')}; "
            f"source_revision={package.get('revision', 'unknown')}; "
            f"prepared_revision={package.get('preparation_revision', 'not recorded')}"
        )
    servers = {
        (getattr(server, "name", "unnamed"), getattr(server, "_koder_mcp_location", "unknown"))
        for owner in getattr(sandbox, "_mcp_owners", ())
        for server in getattr(owner, "servers", ())
    }
    if servers:
        for name, location in sorted(servers):
            lines.append(f"MCP {name}: {location}")
    else:
        lines.append("MCP locations: no active server location records.")
    lines.extend(
        (
            "Workspace project edits: Host files are unchanged until /sandbox export <paths>.",
            "Host MCP and host hooks run with host authority and can have independent host effects; "
            "workspace MCP operates in the compute workspace. Remote services keep their own file view.",
        )
    )
    return "\n".join(lines)


def preservation_receipts(record, *, stopping=False) -> str:
    if record is None:
        return "workspace_saved: unknown (no readable save receipt)\nartifact_saved: unknown\nhost_exported: unknown"
    state = record.get("sandbox_state") or {}
    descriptor = state.get("snapshot") or {}
    snapshot = record.get("snapshots", {}).get(descriptor.get("id"))
    if snapshot is not None:
        qualification = (
            "latest state unknown; last "
            if stopping or record.get("status") not in {"closed", "checkpoint", "paused"}
            else ""
        )
        workspace = f"{qualification}snapshot receipt {descriptor.get('id')} (checkpoint {snapshot.get('checkpoint', 'unknown')}; restorability not rechecked)"
    else:
        workspace = (
            "unknown (closed status has no snapshot receipt)"
            if record.get("status") == "closed"
            else "unsaved (no snapshot receipt)"
        )
    content = record.get("content") or {}
    artifacts = content.get("artifacts", [])
    outputs = content.get("outputs", [])
    if outputs:
        saved = sum(item.get("save_status") == "saved" for item in outputs)
        artifact = (
            f"{saved}/{len(outputs)} independent save receipts (bytes not rechecked); "
            f"{len(outputs) - saved} outputs without a confirmed save"
        )
    else:
        artifact = (
            f"unknown ({len(artifacts)} workspace transfer receipts; no independent durable artifact save receipt)"
            if artifacts
            else "unsaved (no artifact save receipt)"
        )
    counts = {}
    for batch in content.get("exports", []):
        for item in batch.get("items", []):
            status = item.get("status", "unknown")
            counts[status] = counts.get(status, 0) + 1
    exported = (
        ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
        or "none (no export receipts)"
    )
    return f"workspace_saved: {workspace}\nartifact_saved: {artifact}\nhost_exported: {exported}"


def artifact_transfer_request(args):
    """Parse an explicit target without resolving or preparing a workspace."""
    if args[:1] == ["--generation"]:
        args = args[2:]
    if args[:1] != ["transfer"]:
        return None
    usage = (
        "Usage: /sandbox [node <source-key>] artifacts [--generation <id>] "
        "transfer <artifact-id> --to <target-key|main> [--transfer-id <id>]"
    )
    if len(args) not in {4, 6}:
        raise ValueError(usage)
    options = {}
    for index in range(2, len(args), 2):
        name, value = args[index : index + 2]
        if (
            name not in {"--to", "--transfer-id"}
            or name in options
            or not value
            or value.startswith("--")
        ):
            raise ValueError(usage)
        options[name] = value
    if "--to" not in options:
        raise ValueError(usage)
    return args[1], options["--to"], options.get("--transfer-id")


async def artifact_command(
    sandbox, args, *, target=None, source_context=None, source_transfer=None
):
    """Manage exact output versions without publishing them to the host project."""
    import uuid

    usage = (
        "Usage: /sandbox artifacts [--generation <id>] [list | capture <workspace path> "
        "[--save|--save-on-close] | show <id> | save <id> | save-on-close <id> | reconcile <id> "
        "| transfer <artifact-id> --to <target-key|main> [--transfer-id <id>]]"
    )
    generation = None
    if args and args[0] == "--generation":
        if len(args) < 2:
            return usage
        generation, args = args[1], args[2:]
    operation = args[0] if args else "list"
    if operation == "transfer":
        from koder_agent.harness.sandbox.control import Phase

        try:
            identifier, _, transfer_id = artifact_transfer_request(args)
        except ValueError as error:
            return str(error)
        if (
            target is None
            or target.control is None
            or target.files is None
            or target.control.phase != Phase.RUN
        ):
            return "Output artifact transfer requires a prepared RUN version 1 target workspace."
        if source_transfer is None:
            if sandbox is None or sandbox.control is None or sandbox.files is None:
                return "Output artifacts require a prepared version 1 workspace."
            source_transfer = sandbox.output_artifacts(generation=generation).transfer_to
        record = await source_transfer(
            identifier,
            target.output_artifacts(),
            receiver={"node": target.control.identity.node_id, "purpose": "workspace input"},
            transfer_id=transfer_id,
            source_context=source_context,
        )
        return (
            f"Output artifact transfer: {record['id']}\n"
            f"status: {record['status']}\n"
            f"target generation: {record['identity']['generation']}\n"
            f"workspace path: {record['path']}\n"
            f"sha256: {record['sha256']}"
        )
    if sandbox is None or sandbox.control is None or sandbox.files is None:
        return "Output artifacts require a prepared version 1 workspace."
    service = sandbox.output_artifacts(generation=generation)
    if operation == "list" and len(args) <= 1:
        records = await service.list()
        return "Output artifacts:\n" + (
            "\n".join(_artifact_line(item, service.data_root) for item in records) or "none"
        )
    if operation == "capture" and (
        len(args) == 2 or len(args) == 3 and args[2] in {"--save", "--save-on-close"}
    ):
        record = await service.capture(
            args[1],
            producer={
                "kind": "user",
                "name": "sandbox artifacts capture",
                "operation_id": uuid.uuid4().hex,
            },
        )
        if len(args) == 3:
            record = (
                await service.save(record["id"])
                if args[2] == "--save"
                else await service.queue_save(record["id"])
            )
        return _artifact_line(record, service.data_root)
    if len(args) != 2 or operation not in {"show", "save", "save-on-close", "reconcile"}:
        return usage
    record = (
        service.reference(args[1])
        if operation == "show"
        else await service.save(args[1])
        if operation == "save"
        else await service.queue_save(args[1])
        if operation == "save-on-close"
        else await service.reconcile(args[1])
    )
    return _artifact_line(record, service.data_root)


async def load_archived_artifact_catalog(
    *,
    data_root,
    origin,
    session_id,
    node_id,
    policy,
    allowed_tools,
    action,
    settings_origin=None,
    bounds=None,
    audit=None,
):
    """Bind an owned catalog to the selected source's current permissions."""
    import fnmatch
    import json
    from pathlib import Path

    from koder_agent.harness.sandbox.artifact_catalog import ArtifactCatalog
    from koder_agent.harness.sandbox.authority import BaseAuthorityPolicy
    from koder_agent.tools.permission_context import (
        _ALLOW_ALWAYS_RESULTS,
        _ALLOW_ONCE_RESULTS,
        _ALLOW_SESSION_RESULTS,
        _ask_once_only,
        enforce_tool_permission,
        get_tool_permission_context,
    )
    from koder_agent.tools.plan_mode import _get_plan_service
    from koder_agent.tools.skill_context import (
        get_active_restrictions,
        get_skill_activation_block_message,
    )

    mutation = action in {"save", "reconcile", "transfer"}
    settings_origin = settings_origin or origin
    bounds = bounds or (
        BaseAuthorityPolicy.capture(
            policy, origin=origin, settings_origin=settings_origin, allowed_tools=allowed_tools
        ),
    )

    def check_source(operation, details):
        if "read_file" not in allowed_tools:
            raise PermissionError("read_file is not enabled for this agent")
        context = get_tool_permission_context()
        if context is not None and "read_file" in context.denied_tools:
            raise PermissionError(context.denied_tools["read_file"])
        if reason := get_skill_activation_block_message("read_file", None):
            raise PermissionError(reason)
        if operation == "list":
            return
        path = Path(details["source_path"])
        for bound in bounds() if callable(bounds) else bounds:
            if "read_file" not in bound.allowed_tools:
                raise PermissionError("artifact source read was not delegated")
            for target, policy_root in bound.path_views(
                path, origin=origin, settings_origin=settings_origin
            ):
                for pattern in bound.deny_read:
                    denied = Path(pattern).expanduser()
                    denied = denied if denied.is_absolute() else policy_root / denied
                    if (
                        target == denied
                        or target.is_relative_to(denied)
                        or fnmatch.fnmatchcase(str(target), str(denied))
                    ):
                        raise PermissionError("sandbox denyRead policy blocks this artifact source")
        payload = json.dumps({"path": str(path)})
        restrictions = get_active_restrictions()
        if restrictions and not restrictions.is_tool_allowed("read_file", payload):
            raise PermissionError("artifact source is not permitted by the active skill")

    def check_storage_scope(tool):
        context = get_tool_permission_context()
        if context is None:
            raise PermissionError("artifact storage requires the current permission context")
        if tool in context.denied_tools:
            raise PermissionError(context.denied_tools[tool])
        if action in {"save", "reconcile"} and _get_plan_service().is_plan_mode():
            raise PermissionError(f"{tool} is not permitted in plan mode")
        return context

    async def check_authority(operation, details):
        check_source(operation, details)
        if operation == "list":
            return True
        payload = json.dumps({"path": details["source_path"]})
        if operation == "validate":
            context = get_tool_permission_context()
            if context is not None and context.permission_service is not None:
                decision = await context.permission_service.evaluate_tool_call_async(
                    "read_file", {"path": details["source_path"]}
                )
                if not decision.allowed and not decision.requires_approval:
                    raise PermissionError(decision.reason)
        elif denial := await enforce_tool_permission("read_file", payload):
            raise PermissionError(denial)
        if mutation:
            tool = f"sandbox_artifact_{action if operation == 'validate' else operation}"
            context = check_storage_scope(tool)
            if context.permission_service is not None:
                decision = await context.permission_service.evaluate_tool_call_async(tool, details)
                if not decision.allowed and not decision.requires_approval:
                    raise PermissionError(decision.reason)
            check_storage_scope(tool)
            check_source(operation, details)
        check_source(operation, details)
        return True

    async def authorize(operation, details):
        await check_authority(operation, details)
        if mutation and operation in {"save", "reconcile", "transfer", "read_saved"}:
            from koder_agent.harness.permissions.results import PermissionEvaluationResult

            tool = f"sandbox_artifact_{operation}"
            context = check_storage_scope(tool)
            if context.approver is None:
                return False
            decision = PermissionEvaluationResult.approval_required(
                tool_name=tool,
                reason=(
                    "Authorize this exact output content version and its managed storage operation. "
                    "This does not export to the original host project."
                ),
            )
            verdict = await _ask_once_only(
                context.approver, tool, {**details, "operation": operation}, decision
            )
            if verdict not in (
                _ALLOW_ONCE_RESULTS | _ALLOW_SESSION_RESULTS | _ALLOW_ALWAYS_RESULTS
            ):
                return False
            await check_authority(operation, details)
        return True

    return await ArtifactCatalog.load(
        data_root=data_root,
        origin=origin,
        session_id=session_id,
        node_id=node_id,
        authorize=authorize,
        audit=audit,
    )


async def archived_artifact_command(*, args, **catalog_options):
    """Use frozen output without preparing compute or granting old authority."""
    usage = (
        "Usage: /sandbox artifacts [--generation <id>] "
        "[list | show <artifact id> | save <artifact id> | reconcile <artifact id>]"
    )
    generation = None
    if args and args[0] == "--generation":
        if len(args) < 2:
            return usage
        generation, args = args[1], args[2:]
    action = args[0] if args else "list"
    if not (
        action == "list"
        and len(args) <= 1
        or action in {"show", "save", "reconcile"}
        and len(args) == 2
    ):
        return usage
    policy = catalog_options["policy"]
    if action in {"save", "reconcile"} and (
        not policy.enabled
        or policy.enhancement is None
        or policy.raw.get("executionMode", "workspace") != "workspace"
    ):
        return (
            "Saved artifact inspection supports list and show; mutation needs an active workspace."
        )
    data_root = catalog_options["data_root"]
    if data_root is None:
        return "No saved workspace artifacts for this conversation."
    catalog = await load_archived_artifact_catalog(action=action, **catalog_options)
    if action != "list":
        operation = catalog.reference if action == "show" else getattr(catalog, action)
        record = await operation(args[1], generation=generation)
        return _artifact_line(record, data_root / "output-artifacts")
    records = await catalog.list(generation=generation)
    return "Saved output artifacts:\n" + (
        "\n".join(_artifact_line(record, data_root / "output-artifacts") for record in records)
        or "none"
    )


def _artifact_line(record, store_root):
    text = (
        f"{record['id']}: {record['path']} ({record['size']} bytes; {record['mime']})\n"
        f"  generation: {record['identity']['generation']}; sha256: {record['sha256']}\n"
        f"  content: {record['status']}; independent save: {record['save_status']}"
    )
    if record["save_status"] == "saved":
        text += f"\n  host_saved_path: {store_root / record['saved_location']}"
    return text


def _refresh_summary(batch):
    lines = [
        f"Package refresh {batch['id']}"
        if "packages" in batch
        else f"Input refresh {batch['id']}: checkpoint {batch['checkpoint']}"
    ]
    fetch = batch.get("git_fetch")
    if fetch is not None:
        application = batch.get("git_apply", {}).get("status")
        lines.append(
            f"Git application: {application}"
            if application
            else f"Git candidates: {fetch['status']}; current packages not changed"
        )
        for source_id, source in fetch["sources"].items():
            candidate = source.get("candidate")
            revision = candidate["record"]["git_commit"] if candidate else "not frozen"
            lines.append(f"  {source_id}: {source['git_commit']} -> {revision}")
            lines.append(f"  affected packages: {', '.join(source['views'])}")
    for package_id, package in batch.get("packages", {}).items():
        status = {"complete": "processed", "requires_setup": "requires maintenance"}.get(
            package["status"], package["status"]
        )
        lines.append(f"package {package_id}: {status}")
        if package.get("root_kind") in {"missing", "file"}:
            lines.append(f"  unavailable: workspace root is {package['root_kind']}")
        if package.get("reason"):
            lines.append(f"  {package['reason']}")
    for item in batch["items"]:
        lines.append(f"{item['status']}: {item['path']} ({item['decision']})")
        if item["status"] == "conflict":
            versions = [
                f"{name}={(item[name]['sha256'] or item[name].get('kind', 'absent'))[:12]}"
                for name in ("baseline", "host", "workspace")
            ]
            lines.append("  " + "; ".join(versions))
    lines.extend(f"not inspected: {path}" for path in batch.get("unprepared", ()))
    for package_id, index in batch.get("skill_index", {}).items():
        for path in index["pending_authorization"]:
            lines.append(
                f"skill authorization pending: {package_id} {path}; use --package --continue {batch['id']}"
            )
    return "\n".join(lines)


async def input_refresh_command(sandbox, args):
    """Run or inspect an explicitly selected in-session input refresh."""
    usage = "Usage: /sandbox import [--package] <paths or package IDs> | [--package] --status [batch] | [--package] --continue <batch> | [--package] --reconcile <batch>"
    packages = bool(args and args[0] == "--package")
    if packages:
        args = args[1:]
    if sandbox is None or sandbox.files is None or sandbox.control is None:
        return "Input refresh requires a prepared version 1 workspace."
    records = (
        sandbox.files.content.package_refreshes if packages else sandbox.files.content.refreshes
    )
    if args and args[0] == "--status" and len(args) <= 2:
        selected = (
            records if len(args) == 1 else [item for item in records if item["id"] == args[1]]
        )
        return (
            "\n".join(_refresh_summary(item) for item in selected) or "No input refresh receipts."
        )
    if (
        not args
        or args[0].startswith("--")
        and (args[0] not in {"--continue", "--reconcile"} or len(args) != 2)
    ):
        return usage
    try:
        refresh = sandbox.refresh_packages if packages else sandbox.refresh_inputs
        if args[0] in {"--continue", "--reconcile"}:
            result = await refresh(batch_id=args[1], reconcile=args[0] == "--reconcile")
        else:
            result = await refresh(args)
        return _refresh_summary(result)
    except (PermissionError, ValueError, RuntimeError) as error:
        return f"Input refresh failed: {error}" + (
            "\n" + _refresh_summary(records[-1]) if records else ""
        )


def _maintenance_summary(record, fetches=(), preparations=()):
    if record is None:
        return "No maintenance operation recorded."
    fetch = next(
        (
            item
            for item in reversed(fetches)
            if item["maintenance_operation_id"] == record.operation_id
        ),
        None,
    )
    preparation = next(
        (item for item in reversed(preparations) if item["id"] == record.operation_id), None
    )
    if preparation is not None:
        outcome = (
            f"setup: {record.setup_outcome}; preparation: {preparation['status']}\n"
            f"packages: {', '.join(preparation['packages'])}"
        )
    elif fetch is not None:
        size = (
            "unknown"
            if fetch["status"] in {"downloading", "unknown"} and not fetch["charged"]
            else fetch["size"]
        )
        outcome = f"setup: {record.setup_outcome}; fetch: {fetch['status']}\nfile: {fetch['path']}; bytes: {size}"
    else:
        outcome = f"setup: {record.setup_outcome}; exit_code: {record.exit_code if record.exit_code is not None else 'unknown'}"
    return (
        f"Maintenance {record.operation_id}: {record.stage}\n"
        f"{outcome}\n"
        f"process_cleanup: {record.cleanup_outcome}"
        + (f"\nreason: {record.reason}" if record.reason else "")
        + (
            f"\nconfiguration reload: {record.previous_policy_digest} -> {record.requested_policy_digest}"
            if record.requested_policy_digest is not None
            else ""
        )
    )


async def maintenance_command(sandbox, args):
    usage = "Usage: /sandbox setup --list | --status | --reload [--timeout <seconds>] [--step <number> | -- <command> [args...]] | [--timeout <seconds>] --package <ids...> --batch <id> | [--timeout <seconds>] --step <number> | [--timeout <seconds>] -- <command> [args...]"
    if sandbox is None or sandbox.control is None or sandbox.workspace is None:
        return "Maintenance requires an existing prepared version 1 workspace."

    def summary():
        files = getattr(sandbox, "files", None)
        result = _maintenance_summary(
            sandbox.control.maintenance,
            files.content.fetches if files else (),
            files.content.package_preparations if files else (),
        )
        if files and sandbox.control.maintenance is not None:
            candidate = next(
                (
                    batch
                    for batch in reversed(files.content.package_refreshes)
                    if batch.get("git_fetch", {}).get("id")
                    == sandbox.control.maintenance.operation_id
                ),
                None,
            )
            if candidate is not None:
                result += "\n" + _refresh_summary(candidate)
            packages = getattr(sandbox, "capability_packages", None)
            if packages is not None:
                for package_id, record in packages.retired_packages.items():
                    if record.get("retired_by") == sandbox.control.maintenance.operation_id:
                        result += (
                            f"\nRemoved {package_id}; workspace files retained: {record['root']}"
                        )
                        if record.get("mcp_pending"):
                            result += "\nOptional MCP consumers paused: " + ", ".join(
                                record["mcp_pending"]
                            )
            active_tree = getattr(sandbox, "_active_authority_tree", None)
            for child in active_tree()[1:] if callable(active_tree) else ():
                if "policy_changed" in child.control.lock_reasons:
                    result += (
                        f"\nChild {child.node_id} remains locked; reload its changed settings."
                    )
            pending = getattr(sandbox, "_mcp_migration_pending", ())
            if pending:
                result += "\nMCP OAuth bind required: " + ", ".join(sorted(pending))
            provider = getattr(sandbox, "_provider_auth", None)
            if provider is not None:
                names = [
                    item["provider"]
                    for item in provider.status()
                    if item["owner_admission"] == "revoked"
                ]
                if names:
                    result += "\nProvider OAuth bind required: " + ", ".join(names)
        return result

    if not args or args == ["--status"]:
        return summary()
    if args == ["--list"]:
        import shlex

        steps = sandbox.control.plan.config.bootstrap
        lines = []
        for number, step in enumerate(steps, 1):
            details = (
                shlex.join(step.argv)
                if step.kind == "command"
                else f"rule={step.rule_id}; path={step.path}; query={dict(step.query)}; destination={step.destination}; sha256={step.sha256}; max_bytes={step.max_bytes}"
            )
            lines.append(f"{number}. {step.kind}: {details}; timeout={step.timeout_seconds}s")
        return "Configured SETUP steps:\n" + ("\n".join(lines) or "none")
    timeout = None
    reload_configuration = args[:1] == ["--reload"]
    if reload_configuration:
        args = args[1:]
    if args[:1] == ["--timeout"]:
        if len(args) < 4:
            return usage
        try:
            timeout = float(args[1])
        except ValueError:
            return usage
        args = args[2:]
    bootstrap_step, package_ids, batch_id = None, None, None
    if reload_configuration and not args:
        pass
    elif args[:1] == ["--package"] and "--batch" in args and not reload_configuration:
        split = args.index("--batch")
        if split < 2 or len(args) != split + 2:
            return usage
        package_ids, batch_id = args[1:split], args[-1]
    elif args[:1] == ["--step"] and len(args) == 2:
        try:
            bootstrap_step = int(args[1])
        except ValueError:
            return usage
    elif args[:1] != ["--"] or len(args) < 2:
        return usage
    try:
        if reload_configuration:
            await sandbox.reload_configuration(
                tuple(args[1:]) if args[:1] == ["--"] else None,
                timeout=timeout,
                bootstrap_step=bootstrap_step,
            )
        elif package_ids is not None:
            await sandbox.prepare_packages(batch_id, package_ids, timeout=timeout)
        elif bootstrap_step is None:
            await sandbox.maintain(tuple(args[1:]), timeout=timeout)
        else:
            await sandbox.maintain(bootstrap_step=bootstrap_step, timeout=timeout)
        result = summary()
        if reload_configuration:
            result += (
                f"\nBootstrap step executed: {bootstrap_step}."
                if bootstrap_step is not None
                else "\nConfigured bootstrap steps executed: none."
            )
            result += "\nPreviously bound Vault OAuth grants require explicit rebinding."
            if not sandbox.control.model_allowed:
                result += (
                    "\nModel admission remains blocked until required MCP consumers are ready."
                )
    except (PermissionError, ValueError, RuntimeError) as error:
        result = f"Maintenance failed: {error}\n" + summary()
    return result + "\n" + await preservation_summary(sandbox)


async def preservation_summary(sandbox, *, stopping=False):
    import json

    from koder_agent.utils.async_tasks import run_sync_owned

    def read():
        try:
            return json.loads((sandbox.data_root / "state.json").read_text())
        except (AttributeError, OSError, ValueError):
            return None

    return preservation_receipts(await run_sync_owned(read), stopping=stopping)


async def workspace_summary(sandbox, *, node=None):
    prefix = f"node: {node}\n" if node is not None else ""
    return (
        prefix + f"backend: {sandbox.state.backend}\n"
        f"workspace_started: {str(sandbox.workspace is not None).lower()}\n"
        f"workspace_status: {sandbox.status}\nsaved_state: {sandbox.data_root / 'state.json'}\n"
        + workspace_details(sandbox)
        + "\n"
        + compute_exposure_summary(sandbox.policy)
        + "\n"
        + await preservation_summary(sandbox)
    )


def _time(value):
    return datetime.fromtimestamp(value, timezone.utc).isoformat() if value is not None else "unset"


def _network_layers(config, label):
    lines = [label]
    for name, stage in (("SETUP", config.network.setup), ("RUN", config.network.run)):
        lines.append(
            f"{name}: {stage.mode}; allowed hosts: {', '.join(stage.allowed_hosts) or 'none'}; "
            f"denied hosts: {', '.join(stage.denied_hosts) or 'none'}"
        )
        if stage.subnets is not None:
            lines.append(
                f"  allowed subnets: {', '.join(stage.subnets.allow) or 'none'}; "
                f"denied subnets: {', '.join(stage.subnets.deny) or 'none'}"
            )
            lines.append(
                "  Native host/subnet allows are alternatives; raw subnet traffic bypasses HTTP transforms."
            )
        for rule in stage.rules:
            paths = (
                "exact_paths=" + ",".join(rule.exact_paths)
                if rule.exact_paths is not None
                else "paths=" + ",".join(rule.path_prefixes or ("*",))
            )
            lines.append(
                f"  {rule.id}: {rule.scheme}://{rule.host}:{rule.port} "
                f"methods={','.join(rule.methods or ('*',))} "
                f"{paths} "
                f"query_keys={','.join(rule.query_keys) if rule.query_keys is not None else '*'} "
                f"networks={','.join(rule.allowed_networks) or 'public-only'} "
                f"max_request_bytes={rule.max_request_bytes} max_response_bytes={rule.max_response_bytes} "
                f"timeouts={rule.connect_timeout_seconds}/{rule.read_timeout_seconds}/{rule.request_timeout_seconds}s "
                f"max_concurrent={rule.max_concurrent_requests}"
            )
    return lines


NETWORK_EVENTS_USAGE = "Usage: /sandbox network events [--denied] [--limit 1-500]"


def network_events(sandbox, args) -> str:
    """Recent sanitized egress decisions of the active workspace (in memory only)."""
    import time

    denied, limit, rest = False, 50, list(args)
    while rest:
        option = rest.pop(0)
        if option == "--denied":
            denied = True
        elif option == "--limit" and rest and rest[0].isdigit() and 1 <= int(rest[0]) <= 500:
            limit = int(rest.pop(0))
        else:
            return NETWORK_EVENTS_USAGE
    control = getattr(sandbox, "control", None)
    ring = getattr(control, "egress_events", None)
    if ring is None:
        return "No active version 1 workspace control."
    items = ring.snapshot(denied_only=denied, limit=limit)
    if not items:
        return "No denied egress decisions recorded." if denied else "No egress decisions recorded."
    rows = [("TIME", "PHASE", "DECISION", "METHOD", "DESTINATION", "PATH", "DETAIL", "RULE")]
    for item in items:
        destination = f"{item.scheme or '?'}://{item.host or '?'}" + (
            f":{item.port}" if item.port else ""
        )
        detail = item.reason or (str(item.http_status) if item.http_status else "")
        if item.duration_ms is not None:
            detail = f"{detail} {item.duration_ms}ms".strip()
        if item.credential_injected:
            detail += " credential" + (" (echo masked)" if item.credential_redacted else "")
        rows.append(
            (
                time.strftime("%H:%M:%S", time.localtime(item.timestamp)),
                item.phase,
                item.decision,
                item.method or "?",
                destination,
                item.sanitized_path or "",
                detail,
                item.rule_id or "",
            )
        )
    widths = [max(len(row[index]) for row in rows) for index in range(len(rows[0]))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths)).rstrip() for row in rows
    )


async def network_allow(sandbox, args, *, cwd, resolve_policy) -> str:
    """Add one public HTTP(S) rule to the running workspace, bounded by ancestors."""
    from koder_agent.harness.sandbox.network_allowance import (
        allowance_plan,
        parse_allow_args,
        persist_allowance,
    )

    control = getattr(sandbox, "control", None)
    if control is None:
        return "No active version 1 workspace control."
    try:
        request = parse_allow_args(args)
        plan, rule = allowance_plan(control, request)
        await control.apply_network_allowance(plan)
        if hasattr(sandbox, "execution_plan"):
            sandbox.execution_plan = plan
        if hasattr(sandbox, "_prepare_phase_access"):
            sandbox.phase_access = None
            await sandbox._prepare_phase_access()
    except (ValueError, PermissionError) as error:
        return f"Network allowance refused: {error}"
    saved = None
    save_error = None
    if request.save_project:
        try:
            saved = persist_allowance(cwd, request, rule, resolve=resolve_policy)
        except (OSError, ValueError, PermissionError) as error:
            save_error = str(error)
    methods = ",".join(rule.methods or ())
    paths = ", ".join(rule.path_prefixes) if rule.path_prefixes else "any path"
    suffix = (
        f"Saved to {saved}."
        if saved
        else f"Active for this session, but saving to project settings failed: {save_error}"
        if save_error
        else "Session only; use --save-project to persist."
    )
    return (
        f"Allowed {methods} {request.origin} ({paths}) for {request.phase} as {rule.id} "
        f"(policy revision {control.policy_revision}). Existing proxied connections were closed. "
        + suffix
    )


async def inspector_command(sandbox, args) -> str:
    """Start or stop the opt-in loopback page over this workspace's decisions."""
    from koder_agent.harness.sandbox.egress_inspector import EgressInspectorServer

    control = getattr(sandbox, "control", None)
    if control is None or not hasattr(sandbox, "inspector"):
        return "No active version 1 workspace control."
    action = args[0] if args else "status"
    if action == "start":
        if sandbox.inspector is None:

            async def allow(origin, methods, pathPrefix, phase):  # noqa: N803
                options = [origin, "--methods", methods or "GET,HEAD", "--phase", phase or "run"]
                if pathPrefix:
                    options += ["--path-prefix", pathPrefix]
                # Session only: the page never writes project settings or credentials.
                return await network_allow(sandbox, options, cwd=None, resolve_policy=None)

            sandbox.inspector = EgressInspectorServer(control.egress_events, allow=allow)
        url = await sandbox.inspector.start()
        return f"Sandbox inspector (loopback only; edits public session rules): {url}"
    if action == "stop":
        if sandbox.inspector is not None:
            await sandbox.inspector.aclose()
            sandbox.inspector = None
        return "Sandbox inspector stopped."
    if action == "status":
        inspector = sandbox.inspector
        return f"Sandbox inspector: {inspector.url}" if inspector else "Sandbox inspector is off."
    return "Usage: /sandbox inspector [start|stop|status]"


def network_summary(sandbox=None, *, policy=None) -> str:
    policy = sandbox.policy if sandbox is not None else policy
    config = getattr(policy, "enhancement", None)
    if config is None:
        return "Version 1 controls are not configured for this workspace."
    control = getattr(sandbox, "control", None)
    plan = control.plan if control is not None else None
    config = plan.config if plan is not None else config
    lines = [
        "sandbox_version: 1",
        f"backend: {policy.backend}",
        f"phase: {control.phase if control is not None else 'not-started'}",
        "transport: "
        + (
            plan.network_path
            + (
                (" (stdio-relay)" if getattr(sandbox, "_relay", None) else " (direct-tls)")
                if plan.network_path == "ForcedProxy" and getattr(sandbox, "proxy", None)
                else ""
            )
            if plan
            else config.network.transport + " (not yet verified)"
        ),
        f"tool_coverage: {config.network.tool_coverage}",
        f"enforcement: {config.network.enforcement}",
        f"model_admission: {str(control.model_allowed if control else False).lower()}",
    ]
    if config.network.transport in {"proxy", "proxy_relay"} or (
        plan and plan.network_path == "ForcedProxy"
    ):
        proxy_active = (
            control is not None
            and str(control.phase) in {"SETUP", "RUN"}
            and getattr(sandbox, "proxy", None) is not None
        )
        lines.extend(
            (
                "proxy_protocols: HTTP/1.1 and HTTP/2; inspected CONNECT inner HTTP/1.1 or HTTP/2",
                "connect_transports: HTTP/1.1 and HTTP/2",
                "websocket: gateway and inspected CONNECT; HTTP/1.1 Upgrade or HTTP/2 extended CONNECT",
                "websocket_origins: explicit http or https rules; proxy control uses TLS",
                "trailer_handling: separate metadata; auth, routing and framing overrides denied",
                "proxy_effective: "
                + ("available in current phase" if proxy_active else "inactive"),
                "proxy_location: current Koder process",
            )
        )
    if config.network.tls_inspection == "selective":
        effective = "inactive"
        if (
            control is not None
            and str(control.phase) in {"SETUP", "RUN"}
            and sandbox.proxy is not None
        ):
            effective = (
                "all (required by ancestor)"
                if any(
                    bound.config.network.tls_inspection == "all" for bound in plan.authority_bounds
                )
                else "selective (eligibility checked per CONNECT)"
            )
        lines.extend(
            (
                "tls_inspection: selective (ancestor requirements still apply)",
                "tls_effective: " + effective,
                "tunnel_location: current Koder process, shared HTTPS proxy endpoint",
                "eligible CONNECT: host-tunnel; credentials or HTTP restrictions require inspection",
                "tunnel_observation: CONNECT host, initial SNI/ALPN, pinned IP and TLS wire bytes",
                "tunnel_limits: encrypted HTTP contents and domain fronting are not observable; upstream TLS verification belongs to the client",
            )
        )
    if config.network.gateway_rules:
        stage = (
            config.network.setup
            if control is not None and str(control.phase) == "SETUP"
            else config.network.run
            if control is not None and str(control.phase) == "RUN"
            else None
        )
        available = (
            [rule.id for rule in stage.rules if rule.id in config.network.gateway_rules]
            if stage is not None
            and stage.mode != "disabled"
            and getattr(sandbox, "proxy", None) is not None
            else []
        )
        lines.extend(
            (
                "gateway_rules: " + ", ".join(config.network.gateway_rules),
                "gateway_effective_rules: " + (", ".join(available) or "none in current phase"),
                "gateway_location: current Koder process",
                "gateway_access: KODER_GATEWAY_ROUTES in command environment",
                "gateway_observation: inspected HTTP/1.1 or HTTP/2 over the shared TLS endpoint",
            )
        )
    if control is not None:
        lines.extend(
            (
                f"policy_epoch: {control.epoch}",
                "lock_reasons: " + (", ".join(sorted(control.lock_reasons)) or "none"),
                f"idle_expires_at: {_time(control.idle_expires_at)}",
                f"absolute_expires_at: {_time(control.absolute_expires_at)}",
            )
        )
        if control.stop_result:
            lines.append(
                f"compute_result: {control.stop_result.status} ({control.stop_result.reason})"
            )
    bounds = plan.authority_bounds if plan is not None else ()
    if bounds:
        lines.append(
            "Network authorization: every layer below must allow the request in its phase."
        )
    lines.extend(
        _network_layers(
            config, "Active node layer:" if plan else "Declared policy (not yet verified):"
        )
    )
    for index, bound in enumerate(bounds, 1):
        lines.extend(
            _network_layers(bound.config, f"Inherited layer {index} ({bound.policy_digest[:12]}):")
        )
        lines.append(
            f"  native authority: {bound.native_backend or 'none (broker or unknown provenance)'}"
        )
        if bound.base_policy is not None:
            base = bound.base_policy
            lines.append(
                f"  file mode: {base.mode}; delegated tools: {', '.join(base.allowed_tools) or 'none'}"
            )
            unsupported = [
                name
                for name in ("writable_roots", "allow_read", "allow_write")
                if getattr(base, name)
            ]
            if unsupported:
                lines.append(
                    "  unsupported path controls (not enforced): " + ", ".join(unsupported)
                )
    for item in getattr(sandbox, "enforcement", ()):
        lines.append(f"{item.restriction}: {item.effective} ({item.executor or item.source})")
    for binding in config.credentials:
        from koder_agent.harness.sandbox.authority import credential_grants

        grants = credential_grants(binding, bounds)
        delivery = f"; delivery: {binding.delivery}" if binding.kind == "host_auth" else ""
        lines.append(
            f"credential {binding.id}: {binding.kind}{delivery}; effective grants: "
            + (
                "; ".join(f"{phase}/{host}/{position}" for phase, host, position in sorted(grants))
                or "none"
            )
        )
        if binding.delivery == "provider_native":
            lines.append(
                "  HTTPS on any port; Vercel control plane receives the secret header; "
                "no per-request Koder audit."
            )
        if binding.auth is not None and binding.auth.type == "sigv4":
            lines.append(
                f"  signer: sigv4; service={binding.auth.service}; region={binding.auth.region}"
            )
    lines.append(compute_exposure_summary(policy))
    return "\n".join(lines)


async def audit_summary(sandbox) -> str:
    control = getattr(sandbox, "control", None)
    if control is None:
        return "No active version 1 audit owner; inspect the saved workspace control record."
    events = await control.audit.recent(control.identity.owner_id, control.identity.generation)
    lines = [f"Audit: {control.audit.path}"]
    for event in events:
        detail = " ".join(
            str(event.get(key) or "") for key in ("rule_id", "host", "method", "reason")
        ).strip()
        lines.append(
            f"{_time(event['timestamp'])} {event['phase']}/{event['epoch']} {event['kind']} {event['result']} {detail}"
        )
    return "\n".join(lines + ([] if events else ["No events recorded."]))


async def changes_summary(sandbox, paths=None) -> str:
    await sandbox.check_policy()
    await sandbox.prepare()
    changes = await sandbox.files.changes(paths)
    content = sandbox.files.content
    lines = [f"File changes (host export baseline revision {content.revision}):"]
    lines.extend(f"{item.kind}: {item.path} ({item.size} bytes)" for item in changes)
    if not changes:
        lines.append("No file content changes.")
    if content.reconciliation_required:
        lines.append("Export blocked: the recovered files require baseline reconciliation.")
    for batch in content.exports[-5:]:
        counts = {}
        for item in batch["items"]:
            counts[item["status"]] = counts.get(item["status"], 0) + 1
        lines.append(
            f"Export {batch['id']}: "
            + ", ".join(f"{key}={value}" for key, value in sorted(counts.items()))
        )
    lines.append("Use /sandbox export <paths> to request host writes.")
    return "\n".join(lines)
