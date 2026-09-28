"""Unit tests for tool_utils.py."""

import copy
import json

import pytest

from koder_agent.auth.tool_utils import (
    _INLINE_GROWTH_LIMIT,
    _INLINE_MAX_DEPTH,
    _INLINE_MIN_BYTES,
    _RECURSIVE_INLINE_MIN_BYTES,
    CLAUDE_TOOL_SYSTEM_INSTRUCTION,
    apply_tool_pairing_fixes,
    # Tool ID management
    assign_tool_call_ids,
    build_tool_calls_response_message,
    # Schema cleaning
    clean_json_schema,
    convert_tool_calls_to_gemini_parts,
    # Tool message conversion
    convert_tool_message_to_gemini_part,
    convert_tools_to_claude_format,
    convert_tools_to_codex_format,
    # Tool format conversion
    convert_tools_to_gemini_format,
    ensure_tool_has_properties,
    extract_tool_calls_from_codex_response,
    # Tool call extraction
    extract_tool_calls_from_gemini_response,
    inject_tool_hardening_instruction,
    match_tool_response_ids,
)


@pytest.mark.parametrize(
    "instruction",
    [CLAUDE_TOOL_SYSTEM_INSTRUCTION, "Use the supplied tool schema."],
    ids=["default", "custom"],
)
@pytest.mark.parametrize(
    "vendor_prefix", ["", "Vendor routing prefix\n\n"], ids=["plain", "vendor-prefixed"]
)
def test_tool_hardening_is_idempotent(instruction, vendor_prefix):
    payload = {"systemInstruction": "Project instructions"}
    inject_tool_hardening_instruction(payload, instruction)
    parts = payload["systemInstruction"]["parts"]
    parts[0]["text"] = vendor_prefix + parts[0]["text"]
    expected = json.loads(json.dumps(payload))

    inject_tool_hardening_instruction(payload, instruction)

    assert payload == expected
    assert parts[-1] == {"text": "Project instructions"}
    assert sum(instruction in part["text"] for part in parts) == 1


def _cycle_definitions():
    """Definitions A → B → C → A, each with a required field of its own."""
    fields = {
        "A": ("b", "name", "string"),
        "B": ("c", "size", "integer"),
        "C": ("a", "flag", "boolean"),
    }
    return {
        name: {
            "type": "object",
            "properties": {ref: {"$ref": f"#/$defs/{ref.upper()}"}, field: {"type": field_type}},
            "required": [ref, field],
        }
        for name, (ref, field, field_type) in fields.items()
    }


def _shared_ladder(levels):
    """Definitions D0 … D{levels - 1}, each using the next one twice."""
    return {
        "type": "object",
        "$defs": {
            f"D{i}": {
                "type": "object",
                "properties": {
                    side: {"$ref": f"#/$defs/D{i + 1}"} if i + 1 < levels else {"type": "string"}
                    for side in ("left", "right")
                },
            }
            for i in range(levels)
        },
        "properties": {"root": {"$ref": "#/$defs/D0"}},
    }


def _group_hints(node, path):
    """Yield (depth, is_back_reference) for each hint below an inlined group member."""
    for key, child in node["properties"].items():
        if "properties" in child:
            yield from _group_hints(child, (*path, key.upper()))
        else:
            yield len(path) + 1, child["description"].removeprefix("See: ") in path


def _chain(names):
    """Acyclic definitions names[0] → names[1] → …, each requiring an id and the next one."""
    definitions = {}
    for name, child in zip(names, [*names[1:], None]):
        properties = {"id": {"type": "string"}}
        if child:
            properties[child.lower()] = {"$ref": f"#/$defs/{child}"}
        definitions[name] = {"type": "object", "properties": properties, "required": [*properties]}
    return definitions


def _optional_list(schema):
    """The shape pydantic gives an Optional[List[...]] field."""
    return {"anyOf": [{"type": "array", "items": schema}, {"type": "null"}], "default": None}


def _ring(size, link):
    """Definitions A0 → A1 → … → A{size - 1} → A0, each linked to the next through ``link``."""
    return {
        "type": "object",
        "$defs": {
            f"A{i}": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "next": link({"$ref": f"#/$defs/A{(i + 1) % size}"}),
                },
                "required": ["name", "next"],
            }
            for i in range(size)
        },
        "properties": {"root": {"$ref": "#/$defs/A0"}},
    }


def _call_below(frames, function, *args):
    """Call ``function`` from ``frames`` stack frames below the caller."""
    if frames:
        return _call_below(frames - 1, function, *args)
    return function(*args)


class TestCleanJsonSchemaForAntigravity:
    """Tests for clean_json_schema."""

    def test_inlines_refs_and_removes_defs(self):
        """Should inline $ref targets and remove $defs."""
        schema = {
            "type": "object",
            "$defs": {"MyType": {"type": "string", "description": "A custom type"}},
            "properties": {"field": {"$ref": "#/$defs/MyType"}},
        }
        result = clean_json_schema(schema)

        assert "$defs" not in result
        assert result["properties"]["field"] == {"type": "string", "description": "A custom type"}

    def test_inlines_refs_inside_lists(self):
        """$ref in anyOf branches and array items keeps its definition."""
        item = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        schema = {
            "type": "object",
            "$defs": {"Item": item},
            "properties": {
                "tasks": {
                    "anyOf": [
                        {"type": "array", "items": {"$ref": "#/$defs/Item"}},
                        {"$ref": "#/$defs/Item"},
                    ]
                }
            },
        }
        result = clean_json_schema(schema)

        assert result["properties"]["tasks"]["anyOf"] == [{"type": "array", "items": item}, item]

    def test_ref_siblings_override_definition(self):
        """Keywords beside $ref take precedence over the definition's."""
        schema = {
            "type": "object",
            "$defs": {"Mode": {"type": "string", "description": "A mode", "enum": ["a", "b"]}},
            "properties": {"mode": {"$ref": "#/$defs/Mode", "description": "Run mode"}},
        }
        result = clean_json_schema(schema)

        assert result["properties"]["mode"] == {
            "type": "string",
            "description": "Run mode (Allowed: a, b)",
            "enum": ["a", "b"],
        }

    def test_recursive_ref_becomes_hint(self):
        """A recursive $ref is expanded once, then replaced by a hint."""
        node = {
            "type": "object",
            "properties": {"children": {"type": "array", "items": {"$ref": "#/$defs/Node"}}},
        }
        schema = {
            "type": "object",
            "$defs": {"Node": node},
            "properties": {"root": {"$ref": "#/$defs/Node"}},
        }
        result = clean_json_schema(schema)

        children = result["properties"]["root"]["properties"]["children"]
        assert children["items"] == {"type": "object", "description": "See: Node"}

    @pytest.mark.parametrize(
        "entry",
        [
            {"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}}},
            {"$ref": "#/$defs/A"},  # a recursive root model
        ],
        ids=["property", "root"],
    )
    def test_only_the_reference_back_into_a_cycle_becomes_a_hint(self, entry):
        """Along A → B → C → A, C is inlined in full; only its reference back to A is a hint."""
        schema = {**entry, "$defs": _cycle_definitions()}
        original = copy.deepcopy(schema)

        result = clean_json_schema(schema)

        a = result["properties"]["a"] if "properties" in entry else result
        b = a["properties"]["b"]
        assert (a["required"], b["required"]) == (["b", "name"], ["c", "size"])
        assert b["properties"]["c"] == {
            "type": "object",
            "properties": {
                "a": {"type": "object", "description": "See: A"},
                "flag": {"type": "boolean"},
            },
            "required": ["a", "flag"],
        }
        assert json.dumps(result).count("See: ") == 1
        assert schema == original
        assert json.dumps(clean_json_schema(result)) == json.dumps(result)

    def test_mutually_recursive_refs_are_unrolled_only_as_deep_as_the_budget_allows(self):
        """Definitions that all refer to each other are cut where the recursive budget runs out."""
        names = [f"T{i}" for i in range(8)]
        schema = {
            "type": "object",
            "$defs": {
                name: {
                    "type": "object",
                    "properties": {
                        other.lower(): {"$ref": f"#/$defs/{other}"}
                        for other in names
                        if other != name
                    },
                }
                for name in names
            },
            "properties": {"root": {"$ref": "#/$defs/T0"}},
        }
        original = copy.deepcopy(schema)

        result = clean_json_schema(schema)

        # Inlining every path through the group produced about 5 MB here.
        assert len(json.dumps(result)) < 2 * len(json.dumps(schema))
        # Every member keeps its fields under T0. Below it, T1's reference back
        # to T0 is a hint, and so is its reference to T2, which the budget cuts.
        root = result["properties"]["root"]
        for name in names[1:]:
            member = root["properties"][name.lower()]
            assert list(member["properties"]) == [other.lower() for other in names if other != name]
        t1 = root["properties"]["t1"]
        assert t1["properties"]["t0"] == {"type": "object", "description": "See: T0"}
        assert t1["properties"]["t2"] == {"type": "object", "description": "See: T2"}
        # Every path is cut at its third member: T0 and the 7 members it names
        # fit the recursive budget, and the 7 * 6 members those name do not.
        cut_depths = {depth for depth, back in _group_hints(root, ("T0",)) if not back}
        assert cut_depths == {3}
        body = len(json.dumps(schema["$defs"]["T0"]))
        recursive_budget = max(_RECURSIVE_INLINE_MIN_BYTES, len(json.dumps(schema)))
        assert (1 + 7) * body <= recursive_budget < (1 + 7 + 7 * 6) * body
        assert schema == original
        assert json.dumps(clean_json_schema(result)) == json.dumps(result)

    def test_cutting_a_recursive_group_keeps_its_acyclic_references(self):
        """Over budget, only references within the recursive group become hints."""
        names = [f"T{i}" for i in range(8)]
        acyclic = ["Audit", "Actor", "Profile", "Config", "Section", "Group", "Field", "Option"]
        schema = {
            "type": "object",
            "$defs": {
                **{
                    name: {
                        "type": "object",
                        "properties": {
                            "audit": {"$ref": "#/$defs/Audit"},
                            **{
                                other.lower(): {"$ref": f"#/$defs/{other}"}
                                for other in names
                                if other != name
                            },
                        },
                    }
                    for name in names
                },
                **_chain(acyclic[:3]),
                **_chain(acyclic[3:]),
            },
            "properties": {"tree": {"$ref": "#/$defs/T0"}, "config": {"$ref": "#/$defs/Config"}},
        }
        original = copy.deepcopy(schema)

        result = clean_json_schema(schema)

        # The budget cuts the group: T2 is not on the path T0 → T1.
        t1 = result["properties"]["tree"]["properties"]["t1"]
        assert t1["properties"]["t2"] == {"type": "object", "description": "See: T2"}
        # The chain inside each member and the chain beside the group stay whole.
        serialized = json.dumps(result)
        assert [name for name in acyclic if f"See: {name}" in serialized] == []
        leaf = {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}
        assert t1["properties"]["audit"]["properties"]["actor"]["properties"]["profile"] == leaf
        node = result["properties"]["config"]
        for name in acyclic[4:]:
            assert node["required"] == ["id", name.lower()]
            node = node["properties"][name.lower()]
        assert node == leaf
        assert schema == original
        assert json.dumps(clean_json_schema(result)) == json.dumps(result)

    @pytest.mark.parametrize(
        ("link", "follow"),
        [
            (lambda ref: ref, lambda field: field),
            (_optional_list, lambda field: field["anyOf"][0]["items"]),
        ],
        ids=["direct", "optional-list"],
    )
    def test_long_recursive_chain_is_inlined_only_as_deep_as_the_stack_allows(self, link, follow):
        """A ring of 250 definitions is cut at the depth limit, even deep in the call stack."""
        schema = _ring(250, link)

        # Inlining every member of the path recursed past Python's stack limit.
        result = _call_below(200, clean_json_schema, schema)

        node = result["properties"]["root"]
        for _ in range(_INLINE_MAX_DEPTH):
            assert node["required"] == ["name", "next"]
            node = follow(node["properties"]["next"])
        assert node == {"type": "object", "description": f"See: A{_INLINE_MAX_DEPTH}"}
        assert json.dumps(clean_json_schema(result)) == json.dumps(result)

    def test_recursive_union_members_keep_their_fields(self):
        """Each member of a recursive union is inlined once, so its fields stay visible."""
        schema = {
            "type": "object",
            "$defs": {
                "Expr": {"anyOf": [{"$ref": "#/$defs/BinOp"}, {"$ref": "#/$defs/Num"}]},
                "BinOp": {
                    "type": "object",
                    "properties": {
                        "left": {"$ref": "#/$defs/Expr"},
                        "right": {"$ref": "#/$defs/Expr"},
                    },
                },
                "Num": {"type": "number"},
            },
            "properties": {"expression": {"$ref": "#/$defs/Expr"}},
        }

        result = clean_json_schema(schema)

        bin_op, num = result["properties"]["expression"]["anyOf"]
        assert list(bin_op["properties"]) == ["left", "right"]
        assert bin_op["properties"]["left"] == {"type": "object", "description": "See: Expr"}
        assert num == {"type": "number"}

    def test_shared_definitions_within_the_budget_are_inlined_at_every_depth(self):
        """Deep acyclic sharing that fits the budget is inlined down to the leaves."""
        levels = 6
        schema = _shared_ladder(levels)

        result = clean_json_schema(schema)

        serialized = json.dumps(result)
        assert "See: " not in serialized
        # Each of the 2**(levels - 1) copies of the last definition keeps both leaves.
        assert serialized.count('"type": "string"') == 2**levels

    def test_shared_definitions_are_inlined_only_as_deep_as_the_budget_allows(self):
        """Definitions shared at every level would double the inlined schema per level."""
        levels = 16
        schema = _shared_ladder(levels)

        result = clean_json_schema(schema)

        # Inlining every use would copy the last definition 2**15 times (megabytes).
        assert len(json.dumps(result)) < 64 * 1024
        cut_depths = set()

        def walk(node, depth):
            if "properties" not in node:
                assert node == {"type": "object", "description": f"See: D{depth}"}
                cut_depths.add(depth)
                return
            for child in node["properties"].values():
                walk(child, depth + 1)

        walk(result["properties"]["root"], 0)
        # Every branch is cut at the same depth, below several inlined levels.
        assert len(cut_depths) == 1
        cut = cut_depths.pop()
        assert cut > 3
        # That depth is the deepest the budget allows; level d holds 2**d copies of D{d}.
        budget = max(_INLINE_MIN_BYTES, _INLINE_GROWTH_LIMIT * len(json.dumps(schema)))
        level_bytes = [2**d * len(json.dumps(schema["$defs"][f"D{d}"])) for d in range(levels)]
        assert sum(level_bytes[:cut]) <= budget < sum(level_bytes[: cut + 1])
        assert json.dumps(clean_json_schema(result)) == json.dumps(result)

    def test_keeps_properties_named_like_keywords(self):
        """Property names are data, not schema keywords."""
        names = ["pattern", "format", "default", "title", "const", "examples", "$ref"]
        schema = {
            "type": "object",
            "properties": {name: {"type": "string"} for name in names},
            "required": names,
        }
        result = clean_json_schema(schema)

        assert result["properties"] == {name: {"type": "string"} for name in names}
        assert result["required"] == names

    def test_is_idempotent_and_does_not_mutate_input(self):
        """Hints are appended once; a second pass returns the same schema."""
        schema = {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "color": {"type": "string", "enum": ["red", "green"], "description": "Color"},
                "mode": {"type": "string", "enum": ["a", "b"], "minLength": 1},
            },
            "required": ["color", "mode"],
        }
        original = copy.deepcopy(schema)

        once = clean_json_schema(schema)
        twice = clean_json_schema(once)

        assert schema == original
        assert json.dumps(twice) == json.dumps(once)
        assert once["properties"]["color"]["description"] == "Color (Allowed: red, green)"
        assert once["properties"]["mode"]["description"] == "Allowed: a, b (minLength: 1)"

    def test_result_shares_no_values_with_input(self):
        """Mutating a cleaned schema cannot reach the caller's schema."""
        schema = {"type": "object", "properties": {"c": {"type": "string", "enum": ["x", "y"]}}}
        result = clean_json_schema(schema)

        result["properties"]["c"]["enum"].append("z")

        assert schema["properties"]["c"]["enum"] == ["x", "y"]

    def test_merged_all_of_required_keeps_first_seen_order(self):
        """allOf merging deduplicates required without reordering it."""
        schema = {
            "type": "object",
            "properties": {"z": {"type": "string"}},
            "required": ["z"],
            "allOf": [
                {"properties": {"b": {"type": "string"}}, "required": ["b", "z"]},
                {"properties": {"a": {"type": "string"}}, "required": ["a", "b"]},
            ],
        }

        assert clean_json_schema(schema)["required"] == ["z", "b", "a"]

    def test_converts_const_to_enum(self):
        """Should convert const values to enum arrays."""
        schema = {"type": "object", "properties": {"status": {"const": "active"}}}
        result = clean_json_schema(schema)

        assert "const" not in result["properties"]["status"]
        assert result["properties"]["status"].get("enum") == ["active"]

    def test_adds_enum_hints(self):
        """Should add enum hints to descriptions."""
        schema = {
            "type": "object",
            "properties": {"color": {"type": "string", "enum": ["red", "green", "blue"]}},
        }
        result = clean_json_schema(schema)

        description = result["properties"]["color"].get("description", "")
        assert "Allowed: red, green, blue" in description

    def test_removes_unsupported_constraints(self):
        """Should move unsupported constraints to description."""
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string", "minLength": 1, "maxLength": 100}},
        }
        result = clean_json_schema(schema)

        prop = result["properties"]["name"]
        # Constraints should be in description, not as keywords
        assert "minLength" not in prop or "minLength: 1" in prop.get("description", "")
        assert "maxLength" not in prop or "maxLength: 100" in prop.get("description", "")

    def test_removes_schema_keyword(self):
        """Should remove $schema keyword."""
        schema = {
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {},
        }
        result = clean_json_schema(schema)

        assert "$schema" not in result

    def test_fixes_invalid_required_fields(self):
        """Should remove required fields that reference non-existent properties."""
        schema = {
            "type": "object",
            "properties": {"name": {"type": "string"}},
            "required": ["name", "nonexistent"],
        }
        result = clean_json_schema(schema)

        # Only "name" should remain in required
        assert "name" in result.get("required", [])
        assert "nonexistent" not in result.get("required", [])

    def test_handles_empty_schema(self):
        """Should handle empty or None schema."""
        assert clean_json_schema(None) == {"type": "object", "properties": {}}
        assert clean_json_schema({}) == {"type": "object", "properties": {}}


class TestEnsureToolHasProperties:
    """Tests for ensure_tool_has_properties."""

    def test_adds_placeholder_for_empty_properties(self):
        """Should add placeholder for empty properties (uppercase for Gemini/Antigravity)."""
        schema = {"type": "object", "properties": {}}
        result = ensure_tool_has_properties(schema)

        assert "_placeholder" in result["properties"]
        # Default is uppercase_types=True for Gemini/Antigravity compatibility
        assert result["properties"]["_placeholder"]["type"] == "BOOLEAN"

    def test_preserves_existing_properties(self):
        """Should preserve existing properties."""
        schema = {"type": "object", "properties": {"name": {"type": "string"}}}
        result = ensure_tool_has_properties(schema)

        assert result["properties"]["name"]["type"] == "string"
        assert "_placeholder" not in result["properties"]

    def test_handles_none_schema(self):
        """Should handle None schema."""
        result = ensure_tool_has_properties(None)

        assert "_placeholder" in result["properties"]


class TestConvertToolsToGeminiFormat:
    """Tests for convert_tools_to_gemini_format."""

    def test_converts_openai_format(self):
        """Should convert OpenAI-style tools to Gemini format."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get weather for a location",
                    "parameters": {
                        "type": "object",
                        "properties": {"location": {"type": "string"}},
                    },
                },
            }
        ]
        result = convert_tools_to_gemini_format(tools)

        assert len(result) == 1
        assert "functionDeclarations" in result[0]
        decl = result[0]["functionDeclarations"][0]
        assert decl["name"] == "get_weather"
        assert decl["description"] == "Get weather for a location"
        assert "parameters" in decl

    def test_cleans_schemas(self):
        """Should clean schemas during conversion."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "test",
                    "description": "Test",
                    "parameters": {
                        "type": "object",
                        "$schema": "http://...",
                        "properties": {"x": {"type": "string"}},
                    },
                },
            }
        ]
        result = convert_tools_to_gemini_format(tools)

        params = result[0]["functionDeclarations"][0]["parameters"]
        assert "$schema" not in params

    def test_handles_empty_tools(self):
        """Should handle empty tools list."""
        assert convert_tools_to_gemini_format([]) == []
        assert convert_tools_to_gemini_format(None) == []


class TestConvertToolsToClaudeFormat:
    """Tests for convert_tools_to_claude_format."""

    def test_injects_signatures(self):
        """Should inject parameter signatures into description."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add two numbers",
                    "parameters": {
                        "type": "object",
                        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                    },
                },
            }
        ]
        result = convert_tools_to_claude_format(tools, inject_signatures=True)

        decl = result[0]["functionDeclarations"][0]
        assert "(a: number, b: number)" in decl["description"]

    def test_without_signatures(self):
        """Should skip signature injection when disabled."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "add",
                    "description": "Add numbers",
                    "parameters": {"type": "object", "properties": {"a": {"type": "number"}}},
                },
            }
        ]
        result = convert_tools_to_claude_format(tools, inject_signatures=False)

        decl = result[0]["functionDeclarations"][0]
        assert decl["description"] == "Add numbers"


class TestConvertToolsToCodexFormat:
    """Tests for convert_tools_to_codex_format."""

    def test_converts_chat_completions_to_responses(self):
        """Should convert Chat Completions format to Responses format."""
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "read_file",
                    "description": "Read a file",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
                },
            }
        ]
        result = convert_tools_to_codex_format(tools)

        assert len(result) == 1
        # Responses format: name at top level, not nested
        assert result[0]["type"] == "function"
        assert result[0]["name"] == "read_file"
        assert result[0]["description"] == "Read a file"
        assert "function" not in result[0]

    def test_passthrough_responses_format(self):
        """Should pass through already-converted Responses format."""
        tools = [{"type": "function", "name": "test", "parameters": {}}]
        result = convert_tools_to_codex_format(tools)

        assert result == tools

    def test_handles_empty_tools(self):
        """Should handle empty tools list."""
        assert convert_tools_to_codex_format([]) == []
        assert convert_tools_to_codex_format(None) == []


class TestConvertToolMessageToGeminiPart:
    """Tests for convert_tool_message_to_gemini_part."""

    def test_converts_string_content(self):
        """Should convert string content to functionResponse."""
        msg = {
            "role": "tool",
            "tool_call_id": "call_123",
            "name": "get_weather",
            "content": "Sunny, 72F",
        }
        result = convert_tool_message_to_gemini_part(msg)

        assert "functionResponse" in result
        assert result["functionResponse"]["name"] == "get_weather"
        assert result["functionResponse"]["response"] == {"result": "Sunny, 72F"}

    def test_converts_json_content(self):
        """Should parse JSON content."""
        msg = {"role": "tool", "name": "get_data", "content": '{"temperature": 72, "unit": "F"}'}
        result = convert_tool_message_to_gemini_part(msg)

        assert result["functionResponse"]["response"]["temperature"] == 72

    def test_converts_dict_content(self):
        """Should handle dict content directly."""
        msg = {"role": "tool", "name": "test", "content": {"value": 42}}
        result = convert_tool_message_to_gemini_part(msg)

        assert result["functionResponse"]["response"]["value"] == 42


class TestConvertToolCallsToGeminiParts:
    """Tests for convert_tool_calls_to_gemini_parts."""

    def test_converts_tool_calls(self):
        """Should convert OpenAI tool_calls to functionCall parts."""
        tool_calls = [
            {
                "id": "call_123",
                "function": {"name": "get_weather", "arguments": '{"location": "NYC"}'},
            }
        ]
        result = convert_tool_calls_to_gemini_parts(tool_calls)

        assert len(result) == 1
        assert "functionCall" in result[0]
        assert result[0]["functionCall"]["name"] == "get_weather"
        assert result[0]["functionCall"]["args"] == {"location": "NYC"}


class TestToolIdManagement:
    """Tests for tool ID management functions."""

    def test_assign_tool_call_ids(self):
        """Should assign IDs to functionCall parts."""
        contents = [{"role": "model", "parts": [{"functionCall": {"name": "test", "args": {}}}]}]
        result, pending = assign_tool_call_ids(contents)

        call = result[0]["parts"][0]["functionCall"]
        assert "id" in call
        assert call["id"].startswith("tool-call-")
        assert call["id"] in pending["test"]

    def test_match_tool_response_ids(self):
        """Should match functionResponse IDs with pending calls."""
        contents = [
            {"role": "user", "parts": [{"functionResponse": {"name": "test", "response": {}}}]}
        ]
        pending = {"test": ["call-123"]}
        result = match_tool_response_ids(contents, pending)

        resp = result[0]["parts"][0]["functionResponse"]
        assert resp["id"] == "call-123"

    def test_apply_tool_pairing_fixes(self):
        """Should apply all tool pairing fixes."""
        payload = {
            "contents": [
                {"role": "model", "parts": [{"functionCall": {"name": "test", "args": {}}}]},
                {
                    "role": "user",
                    "parts": [{"functionResponse": {"name": "test", "response": {"result": "ok"}}}],
                },
            ]
        }
        result = apply_tool_pairing_fixes(payload)

        call_id = result["contents"][0]["parts"][0]["functionCall"]["id"]
        resp_id = result["contents"][1]["parts"][0]["functionResponse"]["id"]
        assert call_id == resp_id


class TestExtractToolCallsFromGeminiResponse:
    """Tests for extract_tool_calls_from_gemini_response."""

    def test_extracts_function_calls(self):
        """Should extract functionCall parts from Gemini response."""
        data = {
            "candidates": [
                {
                    "content": {
                        "role": "model",
                        "parts": [
                            {"functionCall": {"name": "get_weather", "args": {"location": "Tokyo"}}}
                        ],
                    }
                }
            ]
        }
        result = extract_tool_calls_from_gemini_response(data)

        assert len(result) == 1
        assert result[0]["type"] == "function"
        assert result[0]["function"]["name"] == "get_weather"
        assert json.loads(result[0]["function"]["arguments"]) == {"location": "Tokyo"}

    def test_returns_none_for_no_tool_calls(self):
        """Should return None when no tool calls found."""
        data = {"candidates": [{"content": {"role": "model", "parts": [{"text": "Hello"}]}}]}
        result = extract_tool_calls_from_gemini_response(data)

        assert result is None


class TestExtractToolCallsFromCodexResponse:
    """Tests for extract_tool_calls_from_codex_response."""

    def test_extracts_function_calls(self):
        """Should extract function_call items from Codex response."""
        data = {
            "output": [
                {
                    "type": "function_call",
                    "call_id": "call_abc123",
                    "name": "read_file",
                    "arguments": '{"path": "test.txt"}',
                }
            ]
        }
        result = extract_tool_calls_from_codex_response(data)

        assert len(result) == 1
        assert result[0]["id"] == "call_abc123"
        assert result[0]["function"]["name"] == "read_file"

    def test_returns_none_for_text_only(self):
        """Should return None for text-only output."""
        data = {
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "Hello"}]}]
        }
        result = extract_tool_calls_from_codex_response(data)

        assert result is None


class TestBuildToolCallsResponseMessage:
    """Tests for build_tool_calls_response_message."""

    def test_builds_message(self):
        """Should build assistant message with tool_calls."""
        tool_calls = [
            {"id": "call_123", "type": "function", "function": {"name": "test", "arguments": "{}"}}
        ]
        result = build_tool_calls_response_message(tool_calls)

        assert result["role"] == "assistant"
        assert result["content"] is None
        assert result["tool_calls"] == tool_calls


class TestThoughtSignatureCache:
    """Tests for thought signature caching (Gemini 3 support)."""

    def setup_method(self):
        """Clear cache before each test."""
        from koder_agent.auth.tool_utils import clear_thought_signature_cache

        clear_thought_signature_cache()

    def test_cache_and_retrieve_exact_match(self):
        """Should cache and retrieve signature with exact call_id and function_name."""
        from koder_agent.auth.tool_utils import (
            cache_thought_signature,
            get_cached_thought_signature,
        )

        cache_thought_signature("call_123", "read_file", "sig_abc")
        result = get_cached_thought_signature("call_123", "read_file")

        assert result == "sig_abc"

    def test_retrieve_with_normalized_name(self):
        """Should retrieve signature when function name has prefix."""
        from koder_agent.auth.tool_utils import (
            cache_thought_signature,
            get_cached_thought_signature,
        )

        # Cache with bare name
        cache_thought_signature("call_456", "grep_search", "sig_def")

        # Retrieve with prefix should still work
        result = get_cached_thought_signature("call_456", "default_api:grep_search")
        assert result == "sig_def"

    def test_retrieve_strips_various_prefixes(self):
        """Should handle multiple prefix formats."""
        from koder_agent.auth.tool_utils import (
            cache_thought_signature,
            get_cached_thought_signature,
        )

        cache_thought_signature("call_789", "write_file", "sig_ghi")

        # Should work with various prefixes
        assert get_cached_thought_signature("call_789", "tools:write_file") == "sig_ghi"
        assert get_cached_thought_signature("call_789", "functions:write_file") == "sig_ghi"

    def test_no_per_function_fallback_for_different_call_id(self):
        """Should NOT use fallback for different call_id (Gemini 3 requires exact match)."""
        from koder_agent.auth.tool_utils import (
            cache_thought_signature,
            get_cached_thought_signature,
        )

        # Cache signature for a function
        cache_thought_signature("call_001", "read_file", "sig_parallel")

        # Different call_id - no fallback, signatures must match exact functionCall
        result = get_cached_thought_signature("call_002", "read_file")
        assert result is None  # No fallback - Gemini 3 requires exact match

    def test_no_global_fallback_for_different_function(self):
        """Should NOT use global fallback for different function (Gemini 3 requires exact match)."""
        from koder_agent.auth.tool_utils import (
            cache_thought_signature,
            get_cached_thought_signature,
        )

        # Cache signature
        cache_thought_signature("call_100", "read_file", "sig_global")

        # Different call_id AND different function - no fallback
        result = get_cached_thought_signature("call_101", "grep_search")
        assert result is None  # No fallback - Gemini 3 requires exact match

    def test_batch_window_constant_is_reasonable(self):
        """Verify batch window constant is set correctly."""
        from koder_agent.auth.tool_utils import _BATCH_WINDOW_SECONDS

        # Batch window should be short to prevent cross-request pollution
        assert _BATCH_WINDOW_SECONDS == 2

    def test_cache_ttl_constant(self):
        """Verify TTL constant is set correctly."""
        from koder_agent.auth.tool_utils import _CACHE_TTL_SECONDS

        # TTL should be 5 minutes
        assert _CACHE_TTL_SECONDS == 300

    def test_cache_stores_entries(self):
        """Should store entries in cache."""
        from koder_agent.auth.tool_utils import (
            _thought_signature_cache,
            cache_thought_signature,
        )

        cache_thought_signature("call_300", "test_func", "sig_test")

        # Verify it's in cache
        assert ("call_300", "test_func") in _thought_signature_cache

    def test_max_cache_size_constant(self):
        """Verify max cache size constant is set."""
        from koder_agent.auth.tool_utils import _MAX_CACHE_SIZE

        assert _MAX_CACHE_SIZE == 1000

    def test_normalize_function_name(self):
        """Should normalize function names by stripping prefixes."""
        from koder_agent.auth.tool_utils import _normalize_function_name

        assert _normalize_function_name("grep_search") == "grep_search"
        assert _normalize_function_name("default_api:grep_search") == "grep_search"
        assert _normalize_function_name("tools:read_file") == "read_file"
        assert _normalize_function_name("functions:write_file") == "write_file"
        assert _normalize_function_name("tool:edit_file") == "edit_file"
        # Unknown prefix should be kept
        assert _normalize_function_name("unknown:func") == "unknown:func"

    def test_clear_cache_removes_all_entries(self):
        """Should clear all cache entries."""
        from koder_agent.auth.tool_utils import (
            _last_thought_signature_by_name,
            _thought_signature_cache,
            cache_thought_signature,
            clear_thought_signature_cache,
        )

        # Add some entries
        cache_thought_signature("call_1", "func_1", "sig_1")
        cache_thought_signature("call_2", "func_2", "sig_2")

        # Clear
        clear_thought_signature_cache()

        # Verify all cleared
        assert len(_thought_signature_cache) == 0
        assert len(_last_thought_signature_by_name) == 0
