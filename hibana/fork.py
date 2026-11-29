"""The fork's one switch: HIBANA_FORK=standard (default) serves upstream's behavior exactly; HIBANA_FORK=fast turns on
the community recipe's patch 0004 speed stack and this fork's own changes. Read once at import (through
engine/config.py, where the engine's settings are read); every gated site asks `fast()`, so a process never mixes
the two."""

from __future__ import annotations

from hibana.engine.config import fork_mode, publish_fork_mode

_MODE = fork_mode()
publish_fork_mode(_MODE)


def mode() -> str:
    return _MODE


def fast() -> bool:
    return _MODE == "fast"
