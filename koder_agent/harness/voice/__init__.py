"""Voice dictation exports, without importing providers at package startup."""

from importlib import import_module as _import_module

__all__ = [
    "SUPPORTED_VOICE_PROVIDERS",
    "VoiceDictationController",
    "VoiceDictationError",
    "resolve_voice_credentials",
    "resolve_voice_provider",
    "should_start_voice_shortcut",
]


def __getattr__(name: str):
    if name not in __all__:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(".service", __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
