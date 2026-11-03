"""SDK skill materialization with Koder's invocation policy and guarded tools."""

from __future__ import annotations

import asyncio
import hashlib
import shlex
import uuid
from dataclasses import dataclass, replace
from pathlib import Path, PurePosixPath
from typing import Any

from agents.sandbox import Manifest
from agents.sandbox.capabilities import Skills as SDKSkills
from agents.sandbox.capabilities.skills import LazySkillSource, SkillMetadata
from agents.sandbox.entries import BaseEntry, Dir, GitRepo, LocalDir
from agents.sandbox.errors import WorkspaceReadNotFoundError
from pydantic import Field

from koder_agent.config import get_config
from koder_agent.harness.execution_context import execution_directory
from koder_agent.harness.hooks.runtime import register_skill_hooks
from koder_agent.tools.skill import (
    Skill,
    SkillLoader,
    _get_merged_skills,
    build_skills_metadata_prompt,
)
from koder_agent.tools.skill_context import add_skill_restrictions
from koder_agent.utils.async_tasks import await_owned_task, run_sync_owned

from .manifest import DEFAULT_EXCLUDES, prepare_manifest, workspace_relative_path
from .provider_options import resolve_environment_references


@dataclass
class LocalSkill:
    skill: Skill
    path: str
    definition: Path
    package: Path
    capability_id: str | None = None


class _AuthorizedLazySource(LazySkillSource):
    adapter: Any = Field(exclude=True)
    entries: Any = Field(exclude=True)

    def list_skill_metadata(self, *, skills_path, source_grants=()):
        return [
            SkillMetadata(name=name, description=entry.skill.description, path=Path(entry.path))
            for name, entry in self.entries.items()
        ]

    async def load_skill(self, *, skill_name, session, skills_path, user=None):
        if skill_name not in self.entries:
            raise ValueError("unknown sandbox skill")
        entry = self.entries[skill_name]
        await self.adapter.materialize_local(entry)
        return {"status": "loaded", "skill_name": skill_name, "path": entry.path}


class SandboxSkills:
    def __init__(self, runtime):
        self.runtime = runtime
        self.capabilities = []
        self.local: dict[str, LocalSkill] = {}
        self.catalog: dict[str, Skill] = {}
        self.paths: dict[str, str] = {}
        self.inputs = []
        self.native = None
        self._locks = {}
        self.saved_policies = dict((runtime.recovery_record or {}).get("skill_policies", {}))
        self.package_skills: dict[str, str] = {}
        self.git_path: str | None = None

    def register_package_skill(self, skill, package_id, path):
        if (
            "get_skill" not in self.runtime.allowed
            or self.runtime.policy.raw.get("skills") is False
        ):
            return
        policy = self.saved_policies.get(path)
        if policy is not None:
            skill = replace(skill, **policy)
        if skill.name in self.local or skill.name in self.catalog:
            raise ValueError("duplicate sandbox capability skill name")
        self.catalog[skill.name] = self._retain_policy(skill, path)
        self.paths[skill.name] = path
        self.package_skills[skill.name] = package_id

    async def refresh_package(self, package_id, *, authorized_definitions=None):
        """Reindex committed package content while retaining host-owned policies.

        The caller owns quiescence, publication and persistence. New paths need
        explicitly authorized metadata from the frozen host input, not workspace
        frontmatter. Missing authorization is reported without creating a policy.
        """
        packages = self.runtime.capability_packages
        package = packages.packages.get(package_id)
        if package is None:
            raise ValueError("capability package was not included in the trusted execution plan")
        if package.record is None or not package.published or package.publication_unknown:
            raise ValueError("capability package refresh requires committed workspace content")
        if (
            "get_skill" not in self.runtime.allowed
            or self.runtime.policy.raw.get("skills") is False
        ):
            return {"indexed": [], "pending_authorization": []}

        previous = {name for name, owner in self.package_skills.items() if owner == package_id} | {
            name for name, entry in self.local.items() if entry.capability_id == package_id
        }
        candidates = {}
        policies = {}
        pending = []
        local_name = package.declaration.skill_source
        if local_name is not None:
            entry = self.local[local_name]
            files = package.record.get("workspace_files", package.record["files"])
            locations = [(package.root, entry.skill)] if "SKILL.md" in files else []
        else:
            locations = [
                (str(PurePosixPath(package.root) / PurePosixPath(relative).parent), None)
                for relative in packages._definition_paths(package)
            ]
        authorized_definitions = authorized_definitions or {}
        for path, local_skill in locations:
            policy = self.saved_policies.get(path)
            authorized = authorized_definitions.get(path)
            if policy is None:
                if local_skill is not None:
                    policy = self._policy(local_skill)
                elif authorized is not None:
                    policy = self._policy(authorized)
                else:
                    pending.append(path)
                    continue
            skill = await self._read_definition(path, original=local_skill)
            if skill is None:
                continue
            if local_skill is not None:
                # Keep the original host hook source and directory. Only content
                # is read from the newly published workspace definition.
                skill = replace(local_skill, content=skill.content, **policy)
            else:
                skill = replace(skill, hooks=None, **policy)
            if skill.name in candidates or (
                skill.name not in previous
                and (skill.name in self.catalog or skill.name in self.local)
            ):
                raise ValueError("duplicate sandbox capability skill name")
            candidates[skill.name] = (skill, path)
            policies[path] = policy

        for name in previous:
            self.catalog.pop(name, None)
            self.paths.pop(name, None)
            self.package_skills.pop(name, None)
        for name, (skill, path) in candidates.items():
            self.catalog[name] = skill
            self.paths[name] = path
            if local_name is None:
                self.package_skills[name] = package_id
        self.saved_policies.update(policies)
        return {"indexed": sorted(candidates), "pending_authorization": sorted(pending)}

    @staticmethod
    def _policy(skill):
        fields = (
            "name",
            "description",
            "allowed_tools",
            "disable_model_invocation",
            "user_invocable",
            "execution_context",
            "agent",
            "model",
            "effort",
            "shell",
            "paths",
        )
        return {field: getattr(skill, field) for field in fields}

    def _retain_policy(self, skill, path):
        policy = self.saved_policies.setdefault(path, self._policy(skill))
        return replace(skill, **policy)

    async def inherited_catalog(self):
        with execution_directory(self.runtime.settings_origin):
            inherited = await run_sync_owned(_get_merged_skills)
        if self.runtime.settings_origin != self.runtime.origin:
            with execution_directory(self.runtime.origin):
                current = await run_sync_owned(_get_merged_skills)
            inherited = {
                **inherited,
                **{
                    name: skill
                    for name, skill in current.items()
                    if skill.source == "project" or name not in inherited
                },
            }
        return inherited

    async def configure(self, raw_manifest, *, restoring=False):
        raw = self.runtime.policy.raw.get("skills")
        if raw is False or "get_skill" not in self.runtime.allowed:
            return raw_manifest
        if raw is None or raw is True:
            inherit, native = get_config().skills.enabled, {}
        elif isinstance(raw, dict):
            native = dict(raw)
            inherit = native.pop("inherit", False)
            if not isinstance(inherit, bool):
                raise ValueError("sandbox.skills.inherit must be a boolean")
        else:
            raise ValueError("sandbox.skills must be a boolean or an SDK Skills configuration")
        if inherit:
            inherited = await self.inherited_catalog()
            for name, skill in inherited.items():
                if skill.skill_path is None or skill.base_dir is None:
                    continue
                try:
                    self.runtime._check_read_path(skill.skill_path.resolve())
                except PermissionError:
                    continue
                slug = hashlib.sha256(name.encode()).hexdigest()[:16]
                self.local[name] = LocalSkill(
                    skill, f".koder/skills/{slug}", skill.skill_path.resolve(), skill.base_dir
                )
            if self.local:
                source = _AuthorizedLazySource(adapter=self, entries=dict(self.local))
                self.capabilities.append(SDKSkills(lazy_from=source, skills_path=".koder/skills"))
        if native:
            unknown = set(native) - {"skills", "from_", "lazy_from", "skills_path"}
            if unknown:
                raise ValueError("unknown sandbox Skills fields: " + ", ".join(sorted(unknown)))
            if "lazy_from" in native:
                lazy = native["lazy_from"]
                if (
                    self.runtime.policy.enhancement is not None
                    and isinstance(lazy, dict)
                    and set(lazy) == {"source"}
                    and isinstance(
                        BaseEntry.parse(resolve_environment_references(lazy["source"])), GitRepo
                    )
                ):
                    if "from_" in native:
                        raise ValueError("sandbox Skills cannot combine from_ with lazy_from")
                    native["from_"] = native.pop("lazy_from")["source"]
            if "lazy_from" in native:
                lazy = native.pop("lazy_from")
                if not isinstance(lazy, dict) or set(lazy) != {"source"}:
                    raise ValueError("sandbox skills lazy_from requires a LocalDir source")
                source = LocalDir.model_validate(resolve_environment_references(lazy["source"]))
                if source.src is None:
                    raise ValueError("lazy skill source requires src")
                directory = (self.runtime.origin / source.src).resolve()
                await self.runtime._read_source(directory)
                root = native.get("skills_path", ".agents")
                workspace_relative_path(root)
                entries = {}
                for child in sorted(directory.iterdir()):
                    definition = child / "SKILL.md"
                    if (
                        child.is_symlink()
                        or not child.is_dir()
                        or definition.is_symlink()
                        or not definition.is_file()
                    ):
                        continue
                    await self.runtime._read_source(definition.resolve())
                    skill = await run_sync_owned(
                        SkillLoader(directory).load_skill, definition, source="sandbox"
                    )
                    if skill is not None:
                        entries[skill.name] = LocalSkill(
                            skill, f"{root}/{child.name}", definition, child
                        )
                if set(entries) & set(self.local):
                    raise ValueError("duplicate sandbox skill name")
                self.local.update(entries)
                native["lazy_from"] = _AuthorizedLazySource(adapter=self, entries=entries)
            self.native = SDKSkills.model_validate(resolve_environment_references(native))
            if self.runtime.policy.enhancement is not None and isinstance(
                self.native.from_, GitRepo
            ):
                self.git_path = str(self.native.skills_path)
                if self.native.skills:
                    raise ValueError("Git Skills sources cannot combine inline skill overlays")
            self.capabilities.append(self.native)
        manifest = Manifest.model_validate(resolve_environment_references(raw_manifest or {}))
        if self.runtime.policy.raw.get("importProject", True):
            for capability in self.capabilities:
                root = PurePosixPath(capability.skills_path)
                if root == PurePosixPath("repo") or root.is_relative_to("repo"):
                    raise ValueError(
                        "skill roots must be outside the automatically imported repo directory"
                    )
        for capability in self.capabilities:
            if not restoring or capability is self.native and self.git_path is not None:
                manifest = capability.process_manifest(manifest)
        if restoring and self.git_path is None:
            return raw_manifest
        return {**dict(raw_manifest or {}), "entries": manifest.entries}

    def adopt(self, skill):
        if self.runtime.policy.raw.get("skills") is False:
            raise PermissionError("sandbox skills are disabled")
        existing = self.local.get(skill.name)
        if skill.name in self.catalog and existing is None:
            raise ValueError("the requested host skill name conflicts with a sandbox skill")
        if existing is None:
            if self.runtime.policy.enhancement is not None:
                raise ValueError("new sandbox skill sources require a new workspace generation")
            if skill.skill_path is None or skill.base_dir is None:
                raise ValueError("the skill has no materializable source directory")
            slug = hashlib.sha256(skill.name.encode()).hexdigest()[:16]
            entry = LocalSkill(
                skill, f".koder/skills/{slug}", skill.skill_path.resolve(), skill.base_dir
            )
            self.local[skill.name] = entry
            self.paths[skill.name] = entry.path
            self.catalog[skill.name] = self._retain_policy(skill, entry.path)
            capability = SDKSkills(
                lazy_from=_AuthorizedLazySource(adapter=self, entries={skill.name: entry}),
                skills_path=".koder/skills",
            )
            capability.bind(self.session)
            self.capabilities.append(capability)

    async def bind(self, session):
        self.session = session
        for capability in self.capabilities:
            capability.bind(session)
        for name, entry in self.local.items():
            if entry.capability_id is not None:
                package = self.runtime.capability_packages.packages[entry.capability_id]
                if (
                    package.record is not None
                    and "workspace_files" in package.record
                    and "SKILL.md" not in package.record["workspace_files"]
                ):
                    continue
            self.catalog[name] = self._retain_policy(entry.skill, entry.path)
            self.paths[name] = entry.path
        if self.git_path is not None:
            return
        if self.native is None or self.native.lazy_from is not None:
            return
        if self.native.skills:
            locations = [
                (skill.name, f"{self.native.skills_path}/{skill.name}", skill.description)
                for skill in self.native.skills
            ]
        else:
            locations = [
                (None, entry.path, None)
                for entry in await session.ls(self.native.skills_path, user=self.runtime.run_as)
                if entry.is_dir()
            ]
        for name, path, description in locations:
            relative = self._relative(path)
            try:
                skill = await self._read_definition(relative)
            except WorkspaceReadNotFoundError:
                continue
            if skill is None:
                continue
            if name is not None:
                skill = replace(skill, name=name, description=description or skill.description)
            skill = self._retain_policy(skill, relative)
            if skill.name in self.catalog:
                raise ValueError("duplicate sandbox skill name")
            self.catalog[skill.name] = skill
            self.paths[skill.name] = relative

    def _relative(self, path):
        parsed = PurePosixPath(str(path))
        root = PurePosixPath(self.session.state.manifest.root)
        return parsed.relative_to(root).as_posix() if parsed.is_absolute() else parsed.as_posix()

    async def _read_definition(self, relative, *, original=None, session=None):
        session = session or self.session
        base = Path(session.state.manifest.root) / relative
        with await session.read(base / "SKILL.md", user=self.runtime.run_as) as stream:
            raw = stream.read(1024 * 1024 + 1)
        if len(raw) > 1024 * 1024:
            raise ValueError("skill definition exceeds 1 MiB")
        skill = SkillLoader(base).parse_skill(
            raw.decode("utf-8"),
            skill_path=base / "SKILL.md",
            base_dir=base,
            source=original.source if original is not None else "sandbox",
            plugin_name=original.plugin_name if original is not None else None,
            sandbox_paths=True,
        )
        if skill is not None and original is not None:
            skill = replace(skill, name=original.name)
        return skill

    async def materialize_local(self, entry):
        lock = self._locks.setdefault(entry.path, asyncio.Lock())
        async with lock:
            await self._materialize_local(entry)

    async def _materialize_local(self, entry):
        if entry.capability_id is not None:
            await self.runtime.capability_packages.path_for(entry.capability_id)
            return
        try:
            with await self.session.read(Path(entry.path) / "SKILL.md", user=self.runtime.run_as):
                return
        except WorkspaceReadNotFoundError:
            pass
        prepared = await prepare_manifest(
            origin=self.runtime.origin,
            staging_parent=self.runtime.data_root / "inputs",
            authorize_read=self.runtime._read_source,
            import_project=False,
            manifest_data={"entries": {entry.path: LocalDir(src=entry.package)}},
            excludes=DEFAULT_EXCLUDES,
        )
        self.inputs.append(prepared)
        directory = prepared.manifest.entries[entry.path]
        if "SKILL.md" not in directory.children:
            definition = directory.children.get(entry.definition.name)
            if definition is None:
                raise ValueError(
                    "the selected skill definition was excluded from its source package"
                )
            directory.children["SKILL.md"] = definition
        if self.runtime.run_as is not None:

            def grant_user(item):
                item.group = self.runtime.run_as
                item.permissions = item.permissions.model_copy(
                    update={"group": item.permissions.owner}
                )
                if isinstance(item, Dir):
                    for child in item.children.values():
                        grant_user(child)

            grant_user(directory)
        self.session.state.manifest.extra_path_grants = (
            *self.session.state.manifest.extra_path_grants,
            *prepared.manifest.extra_path_grants,
        )
        destination = Path(self.session.state.manifest.root) / entry.path
        temporary = destination.with_name(f".loading-{uuid.uuid4().hex}")
        self.session.register_persist_workspace_skip_path(
            temporary.relative_to(self.session.state.manifest.root)
        )
        try:
            await directory.apply(self.session, temporary, base_dir=prepared.staging)
            temporary = self.session.normalize_path(temporary, for_write=True)
            destination = self.session.normalize_path(destination, for_write=True)
            # SDK mv is file-only on Unix-local. Publish the complete directory
            # through the sandbox shell, refusing an existing destination.
            result = await self.session.exec(
                "sh",
                "-c",
                'test ! -e "$2" && mv -- "$1" "$2"',
                "koder-skill-publish",
                str(temporary),
                str(destination),
                shell=False,
            )
            if result.exit_code != 0:
                raise ValueError(
                    "skill package could not be published; its destination may already exist"
                )
        finally:
            await await_owned_task(asyncio.create_task(self.session.rm(temporary, recursive=True)))

    def instructions(self):
        if not self.catalog:
            return "No sandbox skills are configured."
        return build_skills_metadata_prompt(self.catalog) + (
            "\nLoad a skill with get_skill before using it. Skill directories and resources belong "
            "to this sandbox. Resolve scripts, references and assets from the returned skill directory."
        )

    async def get(self, name, *, user_invoked=False, activate=True):
        original = self.catalog.get(name)
        if original is None:
            raise ValueError("unknown sandbox skill; inspect the available skills list")
        if not user_invoked and original.disable_model_invocation:
            raise PermissionError("this skill is user-invocable only")
        if user_invoked and not original.user_invocable:
            raise PermissionError("this skill cannot be invoked by the user")
        if name in self.local:
            for capability in self.capabilities:
                if capability.lazy_from is not None and name in capability.lazy_from.entries:
                    await capability.load_skill(name)
                    break
        elif name in self.package_skills:
            await self.runtime.capability_packages.path_for(self.package_skills[name])
        skill = await self._read_definition(
            self.paths[name], original=original if name in self.local else None
        )
        if skill is None:
            raise ValueError("invalid sandbox skill definition")
        skill = replace(skill, **self._policy(original))
        if not user_invoked and skill.disable_model_invocation:
            raise PermissionError("this skill is user-invocable only")
        if user_invoked and not skill.user_invocable:
            raise PermissionError("this skill cannot be invoked by the user")
        if activate and name in self.local and self.local[name].skill.source != "sandbox":
            self._check_host_hooks(original)
        if activate:
            add_skill_restrictions(skill)
        # Inherited Koder hooks retain their original trusted harness directory.
        # A fetched sandbox definition cannot introduce a host command hook.
        if activate and name in self.local and self.local[name].skill.source != "sandbox":
            register_skill_hooks(name, original.hooks, original.base_dir)
        return replace(skill, hooks=None)

    async def render_prompt(self, skill, args, *, session_id):
        commands = {}

        def reserve(command):
            marker = f"__KODER_INLINE_{uuid.uuid4().hex}__"
            commands[marker] = command
            return marker

        prompt = skill.render_prompt(args, session_id=session_id, inline_renderer=reserve)
        for marker, command in commands.items():
            argv = skill.prepare_inline_command(command)
            if isinstance(argv, str):
                output = argv
            else:
                await self.runtime.check_policy()
                canonical = "run_powershell" if skill.shell == "powershell" else "run_shell"
                await self.runtime._authorize(canonical, {"command": command})
                argv = list(argv)
                if canonical == "run_powershell":
                    argv[0] = Path(argv[0]).name
                if self.runtime.policy.enhancement is not None:
                    result = await self.runtime.execute_owned_argv(
                        argv, timeout=30, tool_name=canonical
                    )
                else:
                    if canonical == "run_powershell":
                        directory = (self.runtime.cwd or ".").replace("'", "''")
                        argv[-1] = f"Set-Location -LiteralPath '{directory}'; {command}"
                    else:
                        argv[-1] = f"cd -- {shlex.quote(self.runtime.cwd or '.')} && {command}"
                    result = await self.session.exec(
                        *argv, timeout=30, shell=False, user=self.runtime.run_as
                    )
                output = (result.stdout or result.stderr).decode("utf-8", errors="replace").strip()
            prompt = prompt.replace(marker, output)
        return f"Sandbox skill directory: {skill.base_dir}\n\n{prompt}"

    async def restore_hooks(self, names):
        for name in names:
            entry = self.local.get(name)
            skill = entry.skill if entry is not None else None
            if skill is None:
                skill = (await self.inherited_catalog()).get(name)
            if skill is None or skill.source == "sandbox":
                raise PermissionError(
                    f"the trusted hook source for skill {name} is no longer available"
                )
            self._check_host_hooks(skill)
            register_skill_hooks(name, skill.hooks, skill.base_dir)

    def _check_host_hooks(self, skill):
        if not skill.hooks:
            return
        control = getattr(self.runtime, "control", None)
        plan = getattr(control, "plan", None)
        config = plan.config if plan is not None else self.runtime.policy.enhancement
        if skill.hooks and config is not None and config.network.tool_coverage == "complete":
            raise PermissionError("complete network coverage cannot activate host skill hooks")

    def cleanup(self):
        for prepared in self.inputs:
            prepared.cleanup()
