"""Offline prefix-invariance harness (prompt cache design, section 8 and X01).

``server`` records real request bodies and plays a scripted model, ``prefix``
compares adjacent requests of a lane, and ``scenario`` drives the actual
scheduler against the server.
"""

from .prefix import (
    INPUT_CHANGED,
    SETTINGS_CHANGED,
    SYSTEM_CHANGED,
    TOOLS_CHANGED,
    WIRE_CHANGED,
    Divergence,
    PrefixInvarianceError,
    RequestView,
    assert_prefix_chain,
    default_lane,
    first_divergence,
    lanes,
    request_view,
    strip_cache_markers,
)
from .scenario import (
    COPILOT_ROUTE,
    LARGE_FILE,
    ROUTES,
    SchedulerDriver,
    WireRoute,
    prepare_environment,
)
from .server import (
    FORK_PROMPT,
    CapturedRequest,
    CaptureServer,
    Reply,
    ScriptedModel,
    ToolCall,
    last_turn,
    tool_result_ids,
    tool_results,
)

__all__ = [
    "COPILOT_ROUTE",
    "FORK_PROMPT",
    "INPUT_CHANGED",
    "LARGE_FILE",
    "ROUTES",
    "SETTINGS_CHANGED",
    "SYSTEM_CHANGED",
    "TOOLS_CHANGED",
    "WIRE_CHANGED",
    "CaptureServer",
    "CapturedRequest",
    "Divergence",
    "PrefixInvarianceError",
    "Reply",
    "RequestView",
    "SchedulerDriver",
    "ScriptedModel",
    "ToolCall",
    "WireRoute",
    "assert_prefix_chain",
    "default_lane",
    "first_divergence",
    "lanes",
    "last_turn",
    "prepare_environment",
    "request_view",
    "strip_cache_markers",
    "tool_result_ids",
    "tool_results",
]
