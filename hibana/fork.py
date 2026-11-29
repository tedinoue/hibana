"""The fork's switch and its two groups (claude-workspace cal/specs/HIBANA_FORK_OPT_SPEC.md "Profiles: one setting").

HIBANA_FORK=on (default) or off. "off" serves upstream's behavior and exists for A/B arms only. With "on", the served
profile picks what runs: the DRAFT-SIDE group (what the drafts are and how deep: the distilled head, the shortlist,
0005's guided drafting, depth inheritance, the draft model's shared-expert order) and recipe 0006's </think> fix run
in every profile; the MAIN-MODEL ARITHMETIC group (recipe 0004's kernels and settings, the expert-grid stride, the
shared-expert side stream, the fused hyper-connection mix) runs under the fast and throughput profiles only. Read once
at FIRST USE, not at import: the in-process harnesses import this through the launcher before they install the
engine's environment (HIBANA_PROFILE among it), so an import-time read would see no profile. Cached after the first
`draft()` / `arith()`, so a process never mixes the groups."""

from __future__ import annotations

import functools

from hibana.engine.config import fork_groups, fork_mode, publish_fork_mode


def mode() -> str:
    """HIBANA_FORK as set now: "on" or "off" (raises on anything else)."""
    return fork_mode()


@functools.cache
def _groups() -> tuple[bool, bool]:
    d, a = fork_groups()
    publish_fork_mode(a)  # the CUDA extensions read HIBANA_FORK_ARITH
    return d, a


def draft() -> bool:
    """The draft-side group and 0006: HIBANA_FORK=on, any profile."""
    return _groups()[0]


def arith() -> bool:
    """The main-model arithmetic group: HIBANA_FORK=on under the fast or throughput profile."""
    return _groups()[1]
