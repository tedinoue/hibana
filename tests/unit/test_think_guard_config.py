"""The think guard's settings come from the installed EngineConfig at first use, not from the environment at import.

The in-process benchmark harnesses import the engine before they install an arm's environment (hibana/fork.py): as
first ported, think_guard read its HIBANA_* variables and called fork.arith() at import, so importing engine/spec.py
latched "no profile, guard off" for the process (outside review, 2026-12-01, finding 5)."""
import contextlib
import os
import pathlib
import subprocess
import sys
from types import SimpleNamespace
from unittest import mock

import hibana
from hibana import fork
from hibana.engine import accept_graphs, config, spec, think_close as tc, think_guard as tg
from hibana.engine.config import EngineConfig

LOOP = list(range(1000, 1003)) * 80  # the guard stops this visible loop at 72 tokens (test_think_guard.py)


@contextlib.contextmanager
def _installed(cfg, arith=True):
    """`cfg` installed with the fork's arithmetic group on or off; think_guard's constants follow the config back."""
    try:
        with mock.patch.object(fork, "arith", lambda: arith), config.using(cfg):
            yield
    finally:
        tg.close_id()  # resolve again from the restored config: other tests read tg._CLOSE_ID and friends directly


def _stopped_at(ids, eos, chunk=8):
    """Output length at which the guard, as configured (no override), rewrote the stream; None when it never did."""
    req = SimpleNamespace(prompt_ids=[], output_ids=[], params=SimpleNamespace(max_new_tokens=4096, stop_token_ids=(eos,), ignore_eos=False))
    for start in range(0, len(ids), chunk):
        emitted = ids[start:start + chunk]
        revised = tg.apply_think_guard(req, emitted)
        req.output_ids.extend(revised)
        if revised != emitted:
            return len(req.output_ids)
    return None


REPRODUCTION = """
import os
for name in [n for n in os.environ if n.startswith("HIBANA_")]:
    del os.environ[name]
import hibana.engine.spec, hibana.engine.accept_graphs  # the engine, before the arm's environment exists
from hibana import fork
from hibana.engine import config, think_guard as tg
os.environ.update(HIBANA_FORK="on", HIBANA_PROFILE="fast", HIBANA_THINK_GUARD="1", HIBANA_THINK_GUARD_LOG="0")
config.install(config.EngineConfig.from_env())  # as the harness does for each arm
assert fork.arith(), "the import latched the fork's groups before the profile was set"
from types import SimpleNamespace
req = SimpleNamespace(prompt_ids=[], output_ids=[], params=SimpleNamespace(max_new_tokens=4096, stop_token_ids=(7,), ignore_eos=False))
loop, rewritten = list(range(1000, 1003)) * 80, False
for start in range(0, len(loop), 8):
    emitted = loop[start:start + 8]
    revised = tg.apply_think_guard(req, emitted)
    req.output_ids.extend(revised)
    if revised != emitted:
        rewritten = True
        break
assert rewritten and len(req.output_ids) == 72, "HIBANA_THINK_GUARD=1 set after the import left the guard off"
print("guard on")
"""


def test_the_engine_imported_before_the_profile_is_set_still_gets_the_fork_and_the_guard():
    # a fresh process: fork.py caches its groups for the life of one
    root = pathlib.Path(hibana.__file__).resolve().parents[1]
    env = {k: v for k, v in os.environ.items() if not k.startswith("HIBANA_")} | {"CUDA_VISIBLE_DEVICES": ""}
    done = subprocess.run([sys.executable, "-c", REPRODUCTION], cwd=root, env=env, capture_output=True, text=True, timeout=300)
    assert done.returncode == 0 and done.stdout.strip().endswith("guard on"), done.stderr[-2000:]


def test_the_guard_follows_the_config_installed_after_import():
    quiet = dict(think_guard_log=False)
    with _installed(EngineConfig(**quiet)):
        assert _stopped_at(LOOP, eos=7) is None  # HIBANA_THINK_GUARD unset: off
    with _installed(EngineConfig(think_guard=True, **quiet)):
        assert _stopped_at(LOOP, eos=7) == 72
    with _installed(EngineConfig(think_guard=True, **quiet), arith=False):
        assert _stopped_at(LOOP, eos=7) is None  # the fork's arithmetic group only
    slow = list(range(1000, 1030)) * 80  # a 30-token loop: the short-pattern count stops it (7 repeats by default)
    with _installed(EngineConfig(think_guard=True, **quiet)):
        assert _stopped_at(slow, eos=7) == 192
    with _installed(EngineConfig(think_guard=True, tg_short_vis_k=5, **quiet)):
        assert _stopped_at(slow, eos=7) == 136  # the constants are the new config's too
    with _installed(EngineConfig(**quiet)):
        assert _stopped_at(LOOP, eos=7) is None  # and a second engine in the process does not inherit the first's


def test_the_think_token_ids_are_the_installed_configs_wherever_they_are_read():
    with _installed(EngineConfig(think_open_id=6, think_close_id=7)):
        assert (tc.OPEN_ID, tc.CLOSE_ID, tg.think_ids(), tg.close_id()) == (6, 7, (6, 7), 7)
        assert spec._tg_close_id() == accept_graphs._tg_close_id() == 7
        r = SimpleNamespace(prompt_ids=[6], output_ids=[])
        assert tc.think_open(r)
        tc.note(r, 7)
        assert not tc.think_open(r)
    assert (tc.OPEN_ID, tc.CLOSE_ID, tg._OPEN_ID, tg._CLOSE_ID) == (248068, 248069, 248068, 248069)
    assert spec._tg_close_id() == accept_graphs._tg_close_id() == 248069


def test_the_soft_bias_follows_the_config_and_needs_the_arithmetic_group():
    r = SimpleNamespace(prompt_ids=[248068], output_ids=[1] * 6000, params=SimpleNamespace(max_new_tokens=32768, ignore_eos=False))
    with _installed(EngineConfig()):
        assert tg.think_close_bias(r) == 0.0  # HIBANA_THINK_SOFT_BIAS unset: off
    with _installed(EngineConfig(think_soft_bias=4.0)):
        assert tg.think_close_bias(r) == 4.0 * (6000 - 3584) / (8192 - 3584)
    with _installed(EngineConfig(think_soft_bias=4.0), arith=False):
        assert tg.think_close_bias(r) == 0.0
