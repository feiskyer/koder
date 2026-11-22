"""Gateway endpoints beyond the session stream, one module per area.

Every module in this package is wired when the application is built: its
``register(routes)`` adds routes, and its optional ``setup(app)`` may keep
state on the application and add startup or cleanup work. Handlers reach
configuration and state through the same services the command line uses, so
both see one truth.
"""

from __future__ import annotations

import logging
import pkgutil
from importlib import import_module

from aiohttp import web

logger = logging.getLogger(__name__)


def areas() -> list[str]:
    """Module names in this package, in a stable order."""
    return sorted(
        info.name for info in pkgutil.iter_modules(__path__) if not info.name.startswith("_")
    )


def register_all(app: web.Application) -> list[str]:
    """Wire every area; return the names of those that could not be loaded.

    One broken area must not take the session stream down with it, so its
    failure is logged and the rest are served.
    """
    failed: list[str] = []
    for area in areas():
        try:
            module = import_module(f"{__name__}.{area}")
            register = getattr(module, "register", None)
            if callable(register):
                register(app.router)
            setup = getattr(module, "setup", None)
            if callable(setup):
                setup(app)
        except Exception:  # noqa: BLE001 - reported, and asserted empty by the tests
            logger.exception("Could not load the web API area %r", area)
            failed.append(area)
    return failed
