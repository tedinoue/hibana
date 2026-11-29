"""The fork's switch and its two groups (claude-workspace cal/specs/HIBANA_FORK_OPT_SPEC.md "Profiles: one setting").

HIBANA_FORK=on (default) or off. "off" serves upstream's behavior and exists for A/B arms only. With "on", the served
profile picks what runs: the DRAFT-SIDE group (what the drafts are and how deep: the distilled head, the shortlist,
0005's guided drafting, depth inheritance, the draft model's shared-expert order) and recipe 0006's </think> fix run
in every profile; the MAIN-MODEL ARITHMETIC group (recipe 0004's kernels and settings, the expert-grid stride, the
shared-expert side stream, the fused hyper-connection mix) runs under the fast and throughput profiles only. Read once
at import (through engine/config.py); every gated site asks `draft()` or `arith()`, so a process never mixes them."""

from __future__ import annotations

from hibana.engine.config import fork_groups, fork_mode, publish_fork_mode

_MODE = fork_mode()
_DRAFT, _ARITH = fork_groups()
publish_fork_mode(_ARITH)


def mode() -> str:
    return _MODE


def draft() -> bool:
    """The draft-side group and 0006: HIBANA_FORK=on, any profile."""
    return _DRAFT


def arith() -> bool:
    """The main-model arithmetic group: HIBANA_FORK=on under the fast or throughput profile."""
    return _ARITH
