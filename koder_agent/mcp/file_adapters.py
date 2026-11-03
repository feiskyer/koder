"""Trusted, fixed-field MCP file contracts; descriptors never perform host I/O."""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass
from typing import Literal

FieldPath = tuple[str, ...]
InputEncoding = Literal["utf8", "base64", "path"]
ContentEncoding = Literal["utf8", "base64"]

_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,127}\Z")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_-]{0,63}\Z")
_MAX_FIELDS = 16
_MAX_ADAPTERS = 128
BRIDGE_ROOT_ARGUMENT = "@koder:bridge-root"


def validate_adapter_id(value: str) -> str:
    """Validate an ID without resolving it or accepting a field declaration."""
    if not isinstance(value, str) or _ID.fullmatch(value) is None:
        raise ValueError("invalid MCP file adapter ID")
    return value


def _name(value: str) -> None:
    if not isinstance(value, str) or _NAME.fullmatch(value) is None:
        raise ValueError("invalid MCP file field name")


def _field_path(value: FieldPath) -> None:
    if (
        not isinstance(value, tuple)
        or not 1 <= len(value) <= 8
        or any(
            not isinstance(part, str)
            or not 1 <= len(part) <= 128
            or any(ord(char) < 32 for char in part)
            for part in value
        )
    ):
        raise ValueError("MCP file field paths require a bounded tuple of object keys")


def _distinct_paths(paths: list[FieldPath]) -> None:
    for index, left in enumerate(paths):
        for right in paths[index + 1 :]:
            shortest = min(len(left), len(right))
            if left[:shortest] == right[:shortest]:
                raise ValueError("MCP file adapter fields overlap")


@dataclass(frozen=True)
class InputField:
    """One source binding and its exact wire representation."""

    name: str
    parameter: FieldPath
    encoding: InputEncoding
    writable: bool = False
    text_only: bool = False

    def __post_init__(self):
        _name(self.name)
        _field_path(self.parameter)
        if self.encoding not in {"utf8", "base64", "path"}:
            raise ValueError("invalid MCP file input encoding")
        if type(self.writable) is not bool or type(self.text_only) is not bool:
            raise ValueError("MCP file input access flags must be boolean")
        if self.encoding != "path" and (self.writable or self.text_only):
            raise ValueError("MCP file copy access flags require a path input")


@dataclass(frozen=True)
class OutputField:
    """A fixed copy path or explicitly encoded structured result field."""

    name: str
    source_input: str | None = None
    parameter: FieldPath | None = None
    result_field: FieldPath | None = None
    encoding: ContentEncoding | None = None
    mime: str | None = None

    def __post_init__(self):
        _name(self.name)
        if (
            sum(
                value is not None
                for value in (self.source_input, self.parameter, self.result_field)
            )
            != 1
        ):
            raise ValueError("MCP file output requires exactly one source")
        if self.source_input is not None:
            _name(self.source_input)
        for path in (self.parameter, self.result_field):
            if path is not None:
                _field_path(path)
        if self.result_field is not None:
            if self.encoding not in {"utf8", "base64"}:
                raise ValueError("structured MCP file output requires an explicit encoding")
        elif self.encoding is not None:
            raise ValueError("MCP file output encoding applies only to structured results")
        if self.mime is not None and (
            not isinstance(self.mime, str)
            or not 1 <= len(self.mime) <= 128
            or any(ord(char) < 32 for char in self.mime)
        ):
            raise ValueError("invalid MCP file output MIME type")


@dataclass(frozen=True)
class FileAdapter:
    """A host-code contract for one raw MCP tool, selected only by its ID."""

    id: str
    tool_name: str
    inputs: tuple[InputField, ...]
    outputs: tuple[OutputField, ...]

    def __post_init__(self):
        validate_adapter_id(self.id)
        if (
            not isinstance(self.tool_name, str)
            or not 1 <= len(self.tool_name) <= 256
            or any(ord(char) < 32 for char in self.tool_name)
        ):
            raise ValueError("invalid MCP file adapter tool name")
        for fields, kind in ((self.inputs, InputField), (self.outputs, OutputField)):
            if (
                not isinstance(fields, tuple)
                or not 1 <= len(fields) <= _MAX_FIELDS
                or any(not isinstance(item, kind) for item in fields)
                or len({item.name for item in fields}) != len(fields)
            ):
                raise ValueError("MCP file adapter fields must be bounded, immutable and unique")
        inputs = {item.name: item for item in self.inputs}
        paths = [item.parameter for item in self.inputs]
        paths.extend(item.parameter for item in self.outputs if item.parameter is not None)
        _distinct_paths(paths)
        _distinct_paths(
            [item.result_field for item in self.outputs if item.result_field is not None]
        )
        reused = set()
        for output in self.outputs:
            if output.source_input is None:
                continue
            source = inputs.get(output.source_input)
            if source is None or source.encoding != "path" or source.name in reused:
                raise ValueError("MCP file output must reference one distinct path input")
            reused.add(source.name)


class FileAdapterRegistry:
    """Registration is a trusted host-code action, never a model/config parser."""

    def __init__(self, adapters: Iterable[FileAdapter] = ()):
        self._adapters: dict[str, FileAdapter] = {}
        for adapter in adapters:
            self.register(adapter)

    def register(self, adapter: FileAdapter) -> None:
        if not isinstance(adapter, FileAdapter):
            raise TypeError("MCP file adapters must be validated FileAdapter instances")
        if adapter.id in self._adapters:
            raise ValueError(f"MCP file adapter is already registered: {adapter.id}")
        if len(self._adapters) >= _MAX_ADAPTERS:
            raise ValueError("MCP file adapter registry is full")
        self._adapters[adapter.id] = adapter

    def get(self, identifier: str) -> FileAdapter:
        validate_adapter_id(identifier)
        try:
            return self._adapters[identifier]
        except KeyError:
            raise KeyError(f"unknown MCP file adapter: {identifier}") from None


# Official filesystem contract at modelcontextprotocol/servers 36380287ed3b15d1.
# These tools return messages/diffs, so outputs come from the fixed private paths.
FILESYSTEM_ADAPTERS = (
    FileAdapter(
        "filesystem.write_file.utf8",
        "write_file",
        (InputField("file", ("content",), "utf8"),),
        (OutputField("result", parameter=("path",)),),
    ),
    FileAdapter(
        "filesystem.edit_file",
        "edit_file",
        (InputField("file", ("path",), "path", writable=True, text_only=True),),
        (OutputField("result", source_input="file"),),
    ),
    FileAdapter(
        "filesystem.move_file",
        "move_file",
        (InputField("file", ("source",), "path", writable=True),),
        (OutputField("result", parameter=("destination",)),),
    ),
)

FILE_ADAPTERS = FileAdapterRegistry(FILESYSTEM_ADAPTERS)


def register_file_adapter(adapter: FileAdapter) -> None:
    """Register a fixed contract supplied by trusted application/plugin code."""
    FILE_ADAPTERS.register(adapter)


def get_file_adapter(identifier: str) -> FileAdapter:
    """Resolve a selected contract without interpreting configuration as a schema."""
    return FILE_ADAPTERS.get(identifier)
