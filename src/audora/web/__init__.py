"""Web UI and API server."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from audora.web.app import app

__all__ = ["app"]


def __getattr__(name: str) -> Any:
    if name == "app":
        from audora.web.app import app

        return app
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
