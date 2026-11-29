"""The fork's one switch: HIBANA_FORK=standard (default) serves upstream's behavior exactly; HIBANA_FORK=fast turns on
the community recipe's patch 0004 speed stack and this fork's own changes. Read once at import; every gated site asks
`fast()`, so a process never mixes the two."""

from __future__ import annotations

import os

_MODE = (os.environ.get("HIBANA_FORK", "standard").strip().lower() or "standard")
if _MODE not in ("standard", "fast"):
    raise ValueError(f"HIBANA_FORK must be standard or fast, got {_MODE!r}")
os.environ["HIBANA_FORK"] = _MODE  # the normalized mode, for the CUDA extensions (w3_gemm.cu reads it once)


def mode() -> str:
    return _MODE


def fast() -> bool:
    return _MODE == "fast"
