"""Owned, asynchronous MCP form elicitation for non-sensitive information."""

from __future__ import annotations

import asyncio
import logging
import math
import weakref
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress
from contextvars import ContextVar, Token
from typing import Any

from jsonschema import Draft202012Validator
from mcp.types import ElicitRequestFormParams, ElicitRequestParams, ElicitResult
from referencing import Registry
from rich.console import Console
from rich.panel import Panel
from rich.text import Text

from koder_agent.harness.execution_context import get_execution_cwd
from koder_agent.ui.interactions import InputPort
from koder_agent.ui.panels.approvals import choice_prompt, confirm_prompt
from koder_agent.utils.async_tasks import await_owned_task

logger = logging.getLogger(__name__)

# Keep simultaneous server requests from reading the same terminal. Weak values
# retain neither idle locks nor closed event loops after the owning calls finish.
_input_locks: weakref.WeakKeyDictionary = weakref.WeakKeyDictionary()


def _input_lock() -> asyncio.Lock:
    loop = asyncio.get_running_loop()
    reference = _input_locks.get(loop)
    lock = reference() if reference is not None else None
    if lock is None:
        lock = asyncio.Lock()
        _input_locks[loop] = weakref.ref(lock)
    return lock


class ElicitationHandler:
    """Collect schema-valid form answers without blocking the MCP event loop.

    User-configured Elicitation hooks can answer in headless mode. Unsupported
    URL requests are declined without opening a browser. EOF dismisses a form;
    task cancellation joins the active input reader before propagating.
    """

    def __init__(
        self, console: Console | None = None, *, input_port: InputPort | None = None
    ) -> None:
        self._console = console or Console()
        self._input_port = input_port
        self._retired = False
        self._reader_override: ContextVar[Callable[..., Awaitable[str]] | None] = ContextVar(
            "mcp_elicitation_reader", default=None
        )

    def bind_input_port(self, port: InputPort) -> None:
        """Bind future calls; in-flight forms retain their entry-time binding."""
        self._check_active()
        if port is None:
            raise TypeError("A bound input port cannot be cleared")
        self._input_port = port

    def _check_active(self) -> None:
        if self._retired:
            raise EOFError("Elicitation handler is retired")

    def retire(self) -> None:
        """Retire this callback identity without borrowing a replacement host."""
        self._retired = True

    async def __call__(self, context: Any, params: ElicitRequestParams) -> ElicitResult:
        # Hooks and lock acquisition may suspend; never borrow a newer binding
        # halfway through a request or fall back when this captured port closes.
        input_port = self._input_port
        source = "client"
        if not isinstance(params, ElicitRequestFormParams):
            result = ElicitResult(action="decline")
        else:
            try:
                schema = params.model_dump(by_alias=True)["requestedSchema"]
                Draft202012Validator.check_schema(schema)
                # An explicit empty registry forbids remote $ref retrieval.
                validator = Draft202012Validator(schema, registry=Registry())
                result = await self._try_hook_auto_response(params)
                if result is not None:
                    source = "hook"
                elif self._retired or (input_port is None and not self._console.is_terminal):
                    result = ElicitResult(action="cancel")
                else:
                    source = "user"
                    async with self._form_input(input_port, context=self._form_context(params)):
                        self._check_active()
                        result = await self._handle_form(params)
                        self._check_active()
                if result.action == "accept":
                    validator.validate(result.content if result.content is not None else {})
                else:
                    result = ElicitResult(action=result.action)
            except (EOFError, KeyboardInterrupt):
                result = ElicitResult(action="cancel")
            except Exception:
                # Do not log submitted values or schema error messages containing
                # them. Unsupported/invalid input is not permission to send data.
                logger.warning("MCP form response cancelled: unsupported or invalid form data")
                result = ElicitResult(action="cancel")
        await self._dispatch_result_hook(params, result, source)
        return result

    @asynccontextmanager
    async def _form_input(
        self, port: InputPort | None, *, context: str = ""
    ) -> AsyncIterator[None]:
        if port is None:
            async with _input_lock():
                yield
        else:
            async with port.session("elicitation") as lease:

                async def read(label: str, *, default: str = "", feedback: str = "") -> str:
                    return await lease.read(
                        label,
                        default=default,
                        context=f"{feedback}\n\n{context}" if feedback else context,
                    )

                token = self._reader_override.set(read)
                try:
                    yield
                finally:
                    self._reader_override.reset(token)

    async def _read_input(self, label: str, *, default: str = "", feedback: str = "") -> str:
        self._check_active()
        reader = self._reader_override.get()
        if reader is not None:
            value = await reader(label, default=default, feedback=feedback)
        elif self._input_port is not None:
            # Even direct/private callers may not turn a retired port binding
            # into an independent terminal reader.
            raise EOFError("Bound input requires an active form session")
        else:
            value = await self._read_terminal_input(label, default=default)
        self._check_active()
        return value

    async def _read_terminal_input(self, label: str, *, default: str = "") -> str:
        from prompt_toolkit import PromptSession

        prompt = PromptSession(
            enable_open_in_editor=False,
            enable_system_prompt=False,
            enable_suspend=False,
        )

        async def read() -> str:
            try:
                return await prompt.prompt_async(label, default=default)
            except KeyboardInterrupt as exc:
                # Convert inside the child task, before KeyboardInterrupt can
                # stop the event loop and unrelated MCP work.
                raise EOFError from exc

        task = asyncio.create_task(read(), name="mcp-elicitation-input")
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            task.cancel()
            with suppress(Exception, asyncio.CancelledError):
                await await_owned_task(task)
            raise

    def _print(self, renderable: Any) -> None:
        """Plain terminal output; a bound host shows the same in its context."""
        if self._input_port is None:
            self._console.print(renderable)

    async def _confirm(self, label: str, *, default: bool = True) -> bool:
        feedback = ""
        prompt = confirm_prompt(f"{label} [y/n]: ", question=label, default=default)
        while True:
            raw = await self._read_input(prompt, default="y" if default else "n", feedback=feedback)
            choice = raw.strip().lower()
            if choice in {"y", "yes"}:
                return True
            if choice in {"n", "no"}:
                return False
            if not choice:
                return default
            feedback = "Enter yes or no."
            self._print(feedback)

    @staticmethod
    def _form_context(params: ElicitRequestFormParams) -> str:
        """A request-owned snapshot, including choices before any consent."""
        schema = params.model_dump(by_alias=True)["requestedSchema"]
        required = schema.get("required", [])
        lines = ["MCP Server Request · Ctrl+O request details", params.message]
        for name, field in schema.get("properties", {}).items():
            lines.extend(("", name + (" * (required)" if name in required else "")))
            for key in ("title", "description"):
                if field.get(key):
                    lines.append(str(field[key]))
            lines.append(f"Type: {field.get('type', 'string')}")
            if "default" in field:
                lines.append(f"Default: {field['default']}")
            for index, value in enumerate(field.get("enum", []), 1):
                lines.append(f"  {index}. {value}")
        return "\n".join(lines)

    async def _handle_form(self, params: ElicitRequestFormParams) -> ElicitResult:
        schema = params.model_dump(by_alias=True)["requestedSchema"]
        if schema.get("type", "object") != "object":
            raise ValueError("form must describe an object")
        properties = schema.get("properties", {})
        required_fields = schema.get("required", [])
        self._print(Panel(Text(params.message), title="MCP Server Request", border_style="cyan"))
        if not properties:
            return ElicitResult(action="accept" if await self._confirm("Accept?") else "decline")

        content: dict[str, Any] = {}
        for name, field_schema in properties.items():
            value = await self._prompt_field(name, field_schema, required=name in required_fields)
            if value is not None:
                content[name] = value
        if not await self._confirm("Submit this response?"):
            return ElicitResult(action="decline")
        return ElicitResult(action="accept", content=content)

    async def _prompt_field(
        self, name: str, schema: dict[str, Any], *, required: bool = False
    ) -> Any:
        field_type = schema.get("type", "string")
        if field_type not in {"string", "integer", "number", "boolean", "array"}:
            raise ValueError("unsupported form field type")
        if schema.get("format") == "password":
            raise ValueError("sensitive input is not supported in form mode")
        default = schema.get("default")
        enum_values = schema.get("enum")
        description = schema.get("description")
        label = name + (f" ({description})" if description else "") + (" *" if required else "")
        if enum_values:
            self._print(Text(label))
            for index, value in enumerate(enum_values, 1):
                self._print(Text(f"  {index}. {value}"))
        elif field_type == "boolean":
            return await self._confirm(
                label, default=bool(default) if default is not None else False
            )

        default_text = (
            ", ".join(default)
            if field_type == "array" and isinstance(default, list)
            else (str(default) if default is not None else "")
        )
        field_label = f"{label}{' (comma-separated)' if field_type == 'array' else ''}: "
        if enum_values:
            # The answer strings are exactly what the parsing below accepts:
            # a string value matches itself, anything else answers by position.
            field_label = choice_prompt(
                field_label,
                question=name + (" *" if required else ""),
                choices=[
                    (str(value), value if isinstance(value, str) else str(index))
                    for index, value in enumerate(enum_values, 1)
                ],
                default_index=enum_values.index(default) if default in enum_values else 0,
            )
        feedback = ""
        while True:
            raw = await self._read_input(field_label, default=default_text, feedback=feedback)
            if not raw:
                raw = default_text
            if not raw and not required:
                return None
            try:
                if enum_values:
                    if raw in enum_values:
                        return raw
                    index = int(raw) - 1
                    if 0 <= index < len(enum_values):
                        return enum_values[index]
                    raise ValueError("invalid selection")
                if field_type == "integer":
                    return int(raw)
                if field_type == "number":
                    value = float(raw)
                    if not math.isfinite(value):
                        raise ValueError("number must be finite")
                    return value
                if field_type == "array":
                    return [item.strip() for item in raw.split(",") if item.strip()]
                if raw:
                    return raw
            except (TypeError, ValueError):
                pass
            feedback = "Enter a valid value for this field."
            self._print(feedback)

    @staticmethod
    async def _dispatch_result_hook(
        params: ElicitRequestParams, result: ElicitResult, source: str
    ) -> None:
        try:
            from koder_agent.harness.hooks.runtime import dispatch_command_hooks_async

            await dispatch_command_hooks_async(
                cwd=get_execution_cwd(),
                event_name="ElicitationResult",
                payload={
                    "event": "ElicitationResult",
                    "message": params.message,
                    "action": result.action,
                    "source": source,
                    "field_names": sorted(result.content) if result.content else [],
                },
            )
        except ImportError:
            pass
        except Exception:
            logger.debug("ElicitationResult hook dispatch failed")

    async def _try_hook_auto_response(self, params: ElicitRequestFormParams) -> ElicitResult | None:
        try:
            from koder_agent.harness.hooks.runtime import dispatch_command_hooks_async

            result = await dispatch_command_hooks_async(
                cwd=get_execution_cwd(),
                event_name="Elicitation",
                payload={
                    "event": "Elicitation",
                    "message": params.message,
                    "mode": "form",
                    "requestedSchema": params.model_dump(by_alias=True)["requestedSchema"],
                },
            )
            if result.elicitation_action in {"accept", "decline", "cancel"}:
                return ElicitResult(
                    action=result.elicitation_action,
                    content=(
                        result.elicitation_content
                        if result.elicitation_action == "accept"
                        else None
                    ),
                )
        except ImportError:
            pass
        except Exception:
            logger.debug("Elicitation hook dispatch failed")
        return None


_handler: ElicitationHandler | None = None
_scoped_handler: ContextVar[ElicitationHandler | None] = ContextVar(
    "mcp_elicitation_handler", default=None
)


def bind_elicitation_handler(handler: ElicitationHandler) -> Token:
    """Bind an explicitly owned callback for child connection creation."""
    handler._check_active()
    return _scoped_handler.set(handler)


def reset_elicitation_handler(token: Token) -> None:
    _scoped_handler.reset(token)


@contextmanager
def elicitation_handler_scope(
    console: Console | None = None, *, input_port: InputPort | None = None
) -> Iterator[ElicitationHandler]:
    """Own a fresh handler without owning the host's input port lifetime.

    Inherited task contexts keep this handler after exit, but it is retired:
    late human requests fail closed instead of borrowing the legacy singleton.
    Hooks may still answer without human input. The host must close its port.
    """
    handler = ElicitationHandler(console=console, input_port=input_port)
    token = _scoped_handler.set(handler)
    try:
        yield handler
    finally:
        handler.retire()
        _scoped_handler.reset(token)


def get_elicitation_handler(console: Console | None = None) -> ElicitationHandler:
    """Prefer the current scope, retaining the legacy fallback outside it."""
    scoped = _scoped_handler.get()
    if scoped is not None:
        return scoped
    global _handler
    if _handler is None:
        _handler = ElicitationHandler(console=console)
    return _handler
