"""Table-driven request-entry router for multi-depth looped Flash-Next serving.

Resolves each request's core loop depth (`loop_passes`), speculative acceptance
policy (`fast` vs `exact`), and response headers from explicit request fields,
model aliases (`<target>-t1`, `<target>-t2`, `<target>-auto`), or the `"auto"`
policy table.
"""

from __future__ import annotations

import dataclasses
import re
from dataclasses import dataclass
from typing import Callable

from hibana.engine.sampler import InvalidRequest, SamplingParams

# Per-depth default acceptance mode when the caller leaves accept_* unset.
# Flip any row to change whether a depth defaults to fast relaxed or exact acceptance.
DEPTH_ACCEPT_MODE: dict[int, str] = {
    1: "fast",
    2: "exact",
    3: "exact",
}

# Declarative "auto" routing table for chat/messages requests:
#   (rule_name, predicate(enable_thinking, has_tools), preferred_depth, accept_mode)
AUTO_RULES: tuple[tuple[str, Callable[[bool, bool], bool], int, str], ...] = (
    ("auto_direct", lambda thinking, has_tools: not thinking, 1, "fast"),
    ("auto_tools", lambda thinking, has_tools: has_tools, 1, "fast"),
    ("auto_think", lambda thinking, has_tools: thinking and not has_tools, 2, "exact"),
)

_ALIAS_RE = re.compile(r"^(?P<stem>.+)-(?P<tag>t(?P<depth>[0-9]+)|auto)$", re.IGNORECASE)
_ACCEPT_KEYS = ("accept_top_k", "accept_margin", "accept_soft")


@dataclass(frozen=True)
class RouteDecision:
    loop_passes: int
    rule: str
    accept_mode: str  # "fast" | "exact" | "explicit"


def model_aliases(target_name: str, available: tuple[int, ...], response_model: str = "") -> list[str]:
    """Depth aliases advertised by /v1/models when more than one depth is loaded."""
    if len(available) <= 1 or not target_name:
        return []
    aliases = [f"{target_name}-t{p}" for p in available] + [f"{target_name}-auto"]
    return [a for a in aliases if a != response_model]


def _explicit_loop_passes(body: dict, available: tuple[int, ...]) -> tuple[int | None, bool]:
    """Extract explicit `loop_passes` from body (or nested extra_body): (depth_or_None, auto_flag)."""
    raw = body.get("loop_passes")
    if raw is None and isinstance(body.get("extra_body"), dict):
        raw = body["extra_body"].get("loop_passes")
    if raw is None:
        return None, False
    if isinstance(raw, str):
        if raw.strip().lower() == "auto":
            return None, True
        raise InvalidRequest(f"loop_passes must be an integer in {available} or 'auto', got {raw!r}")
    if type(raw) is int:
        if raw not in available:
            raise InvalidRequest(f"unsupported loop_passes={raw}; supported: {available}")
        return raw, False
    raise InvalidRequest(f"loop_passes must be an integer in {available} or 'auto', got {raw!r}")


def _alias_loop_passes(body: dict, available: tuple[int, ...], target_name: str, response_model: str) -> tuple[int | None, bool]:
    """Extract depth or 'auto' from a model alias such as flashnext-t1, flashnext-t2 or flashnext-auto."""
    model = body.get("model")
    if not isinstance(model, str) or not model.strip():
        return None, False
    m = _ALIAS_RE.match(model.strip())
    if m is None:
        return None, False
    stems = {s.lower() for s in (target_name, response_model) if s}
    if m.group("stem").lower() not in stems:
        return None, False
    if m.group("tag").lower() == "auto":
        return None, True
    depth = int(m.group("depth"))
    if depth not in available:
        raise InvalidRequest(f"model alias {model!r} requests loop_passes={depth}; supported: {available}")
    return depth, False


def _pick_auto(available: tuple[int, ...], enable_thinking: bool, has_tools: bool) -> tuple[int, str, str]:
    for rule, pred, preferred, accept_mode in AUTO_RULES:
        if pred(enable_thinking, has_tools):
            depth = preferred if preferred in available else max((p for p in available if p <= preferred), default=available[0])
            return depth, rule, accept_mode
    return available[0], "default", DEPTH_ACCEPT_MODE.get(available[0], "fast")


def resolve(
    body: dict,
    params: SamplingParams,
    *,
    available: tuple[int, ...],
    default_passes: int,
    router_mode: str = "auto",
    target_name: str = "",
    response_model: str = "",
    chat: bool = False,
    enable_thinking: bool = True,
    has_tools: bool = False,
) -> tuple[SamplingParams, RouteDecision]:
    """Resolve loop depth and acceptance policy for one incoming HTTP request."""
    explicit_depth, explicit_auto = _explicit_loop_passes(body, available)
    alias_depth, alias_auto = _alias_loop_passes(body, available, target_name, response_model)

    default_accept = DEPTH_ACCEPT_MODE.get(default_passes, "fast") if (len(available) > 1 and router_mode == "auto") else "fast"
    if explicit_depth is not None:
        passes, rule, wanted_accept = explicit_depth, "explicit", DEPTH_ACCEPT_MODE.get(explicit_depth, "exact")
    elif explicit_auto:
        if chat:
            passes, rule, wanted_accept = _pick_auto(available, enable_thinking, has_tools)
        else:
            passes, rule, wanted_accept = default_passes, "default", default_accept
    elif alias_depth is not None:
        passes, rule, wanted_accept = alias_depth, "model_alias", DEPTH_ACCEPT_MODE.get(alias_depth, "exact")
    elif alias_auto or (len(available) > 1 and router_mode == "auto" and chat):
        if chat:
            passes, rule, wanted_accept = _pick_auto(available, enable_thinking, has_tools)
        else:
            passes, rule, wanted_accept = default_passes, "default", default_accept
    else:
        passes = default_passes
        rule = "single" if len(available) == 1 else "default"
        wanted_accept = default_accept

    sp = body.get("sampling_params") if isinstance(body.get("sampling_params"), dict) else {}
    caller_accept = any(k in body or k in sp for k in _ACCEPT_KEYS)
    if caller_accept:
        accept_mode = "explicit"
    elif wanted_accept == "exact":
        params = dataclasses.replace(params, accept_top_k=1, accept_margin=0.0, accept_soft=0.0)
        accept_mode = "exact"
    else:
        accept_mode = "fast"

    return params, RouteDecision(loop_passes=passes, rule=rule, accept_mode=accept_mode)


def route_headers(decision: RouteDecision, params: SamplingParams) -> dict[str, str]:
    """Response headers reporting the resolved depth, rule, and active acceptance mode."""
    if not params.relaxed:
        accept = "exact"
    elif params.greedy:
        accept = f"{params.accept_top_k}:{params.accept_margin}"
    else:
        accept = f"soft:{params.accept_soft}"
    return {
        "X-Hibana-Loop-Passes": str(decision.loop_passes),
        "X-Hibana-Route-Rule": decision.rule,
        "X-Hibana-Accept": accept,
    }
