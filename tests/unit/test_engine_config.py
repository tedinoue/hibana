"""EngineConfig: one value from the environment, installed once, read at construction."""
import pytest
from pathlib import Path

from hibana.engine import config
from hibana.engine.config import EngineConfig


def test_defaults_match_the_old_module_defaults():
    c = EngineConfig.from_env({})
    assert (c.w3_decode, c.w3_checkpoint, c.w3_warning, c.stable_numerics, c.device_accept) == (False, None, None, False, False)
    assert (c.flashnext_trunk, c.draft_head, c.draft_head_rescore, c.draft_vocab) == ("fp8", "fp8", 8, 0)
    assert (c.accept_default, c.qsa_sparse_graphs, c.ssd_gib, c.traces_max_mib) == ("off", True, 200.0, 32768)
    assert not c.ssd and c.max_context is None and c.spec is None and c.cuda_arch == "12.1a"


def test_accept_soft_is_a_finite_number_at_least_zero():
    assert EngineConfig.from_env({}).accept_soft == 0.0 and EngineConfig.from_env({"HIBANA_ACCEPT_SOFT": "0.5"}).accept_soft == 0.5
    for bad in ("inf", "nan", "-1", "x"):
        with pytest.raises(ValueError, match="HIBANA_ACCEPT_SOFT must be a finite number >= 0"):
            EngineConfig.from_env({"HIBANA_ACCEPT_SOFT": bad})
    assert EngineConfig.from_env({}).accept_soft_gate == "off"
    assert EngineConfig.from_env({"HIBANA_ACCEPT_SOFT_GATE": "3:2.0"}).accept_soft_gate == "3:2.0"


def test_environment_names_are_unchanged():
    c = EngineConfig.from_env({"HIBANA_W3_DECODE": "1", "HIBANA_DRAFT_HEAD": "w3", "HIBANA_SPEC": "4", "HIBANA_QSA_SPARSE_GRAPHS": "0",
                               "HIBANA_SSD": "1", "HIBANA_MAX_CONTEXT": "0", "HIBANA_TRACES_MAX_MIB": "",
                               "HIBANA_FLASHNEXT_CACHE": "/fn", "HF_HOME": "/hf"})
    assert c.w3_decode and c.draft_head == "w3" and c.spec == "4" and not c.qsa_sparse_graphs
    assert c.ssd and c.max_context is None and c.traces_max_mib == 32768
    assert c.model_cache("HIBANA_FLASHNEXT_CACHE") == "/fn" and c.hf_cache == "/hf"
    assert EngineConfig.from_env({"HIBANA_HF_CACHE": "/a", "HF_HOME": "/b"}).hf_cache == "/a"


def test_install_and_using_scope_the_process_value(monkeypatch):
    monkeypatch.setenv("HIBANA_W3_DECODE", "1")
    assert config.current().w3_decode
    config.install(config.current().replace(w3_decode=False))
    monkeypatch.setenv("HIBANA_W3_DECODE", "1")
    assert not config.current().w3_decode  # installed values are not re-read from the environment
    with config.using(EngineConfig(w3_decode=True)):
        assert config.current().w3_decode
    assert not config.current().w3_decode


def test_config_is_frozen_and_describable():
    c = EngineConfig()
    with pytest.raises(Exception):
        c.w3_decode = True
    assert c.describe()["draft_head"] == "fp8" and len(c.describe()) == len(EngineConfig.__dataclass_fields__)


def test_gdn_backend_configuration():
    assert EngineConfig.from_env({}).gdn_prefill == "auto"
    assert EngineConfig.from_env({"HIBANA_GDN_PREFILL": "triton"}).gdn_prefill == "triton"


def test_qsa_prefill_is_opt_in():
    assert EngineConfig.from_env({}).qsa_prefill_backend == "original"


@pytest.mark.parametrize("backend", ["original", "auto", "optimized"])
def test_qsa_prefill_backend_configuration(backend):
    cfg = EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend})
    assert cfg.qsa_prefill_backend == backend
    assert cfg.describe()["qsa_prefill_backend"] == backend
    assert "qsa_optimized_prefill" not in cfg.describe()


@pytest.mark.parametrize("backend", ["original", "auto", "optimized"])
@pytest.mark.parametrize("resident", ["auto", "0"])
def test_qsa_backend_preserves_ple_and_moe_settings(backend, resident):
    cfg = EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend,
                                "HIBANA_PLE_RESIDENT": resident,
                                "HIBANA_MOE_KEEP": "4", "HIBANA_MOE_BUDGET": "12:64"})
    assert cfg.qsa_prefill_backend == backend
    assert cfg.ple_resident == resident
    assert cfg.describe()["qsa_prefill_backend"] == backend
    assert cfg.describe()["ple_resident"] == resident
    assert (cfg.moe_keep, cfg.moe_budget, cfg.moe_budget_per_request) == (4, 64, 12)
    assert (cfg.describe()["moe_keep"], cfg.describe()["moe_budget"], cfg.describe()["moe_budget_per_request"]) == (4, 64, 12)
    assert cfg.replace(qsa_prefill_backend="original").ple_resident == resident
    assert (cfg.replace(qsa_prefill_backend="original").moe_keep,
            cfg.replace(qsa_prefill_backend="original").moe_budget) == (4, 64)
    assert cfg.replace(ple_resident="auto").qsa_prefill_backend == backend


@pytest.mark.parametrize("backend", ["eager", "fused", "AUTO", ""])
def test_qsa_prefill_backend_rejects_invalid_values(backend):
    with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
        EngineConfig(qsa_prefill_backend=backend)
    with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
        EngineConfig().replace(qsa_prefill_backend=backend)
    if backend:
        with pytest.raises(ValueError, match="HIBANA_QSA_PREFILL_BACKEND"):
            EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": backend})


def test_empty_qsa_prefill_environment_uses_default():
    assert EngineConfig.from_env({"HIBANA_QSA_PREFILL_BACKEND": ""}).qsa_prefill_backend == "original"


def test_no_module_reads_hibana_variables_at_import():
    import pathlib
    import re
    root = pathlib.Path(__file__).resolve().parents[2] / "hibana"
    offenders = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in ("engine/config.py",) or rel.startswith(("kernels/fla/", "launch/")):
            continue  # launch/: the launcher's own settings (paths, peers, profiles), resolved before the engine starts
        if re.search(r"os\.environ[^\n]*HIBANA_|getenv\(\s*['\"]HIBANA_", path.read_text()):
            offenders.append(rel)
    assert offenders == []


def test_ssd_settings_parse_and_a_bad_block_size_fails_at_startup():
    cfg = EngineConfig.from_env({"HIBANA_SSD": "1", "HIBANA_SSD_BLOCK_TOKENS": "1024", "HIBANA_SSD_TRACE": "1"})
    assert cfg.ssd and cfg.ssd_block_tokens == 1024 and cfg.ssd_trace
    assert EngineConfig.from_env({"HIBANA_SSD_BLOCK_TOKENS": ""}).ssd_block_tokens == 256
    with pytest.raises(ValueError):
        EngineConfig.from_env({"HIBANA_SSD_BLOCK_TOKENS": "300"})
    cfg = EngineConfig.from_env({"HIBANA_SSD_WRITERS": "1", "HIBANA_SSD_STAGING_MIB": "2048", "HIBANA_SSD_CHUNK_MIB": "64"})
    assert cfg.ssd_writers == 1 and cfg.ssd_buffers == {"staging_bytes": 2048 << 20, "chunk_bytes": 64 << 20}
    with pytest.raises(ValueError):
        EngineConfig.from_env({"HIBANA_SSD_WRITERS": "0"})


def test_the_ssd_tier_stores_in_the_users_data_directory_unless_moved():
    default = str(Path.home() / ".local" / "share" / "hibana" / "ssd")  # the launcher passes $HIBANA_RESULTS/ssd/<target>
    assert EngineConfig.from_env({}).ssd_dir == EngineConfig().ssd_dir == default
    cfg = EngineConfig.from_env({"HIBANA_SSD_DIR": "/nvme/ssd", "HIBANA_SSD_GIB": "50"})
    assert cfg.ssd_dir == "/nvme/ssd" and cfg.ssd_gib == 50.0


def test_model_alias_reads_the_environment():
    assert EngineConfig.from_env({}).model_alias == ""
    assert EngineConfig.from_env({"HIBANA_MODEL_ALIAS": "qwen3-coder"}).model_alias == "qwen3-coder"


def test_max_queued_reads_the_environment():
    assert EngineConfig.from_env({}).max_queued == 0
    assert EngineConfig.from_env({"HIBANA_MAX_QUEUED": "4096"}).max_queued == 4096
    with pytest.raises(ValueError, match="HIBANA_MAX_QUEUED"):
        EngineConfig(max_queued=-1)


def test_guided_drafting_needs_the_fork():
    assert EngineConfig.from_env({"HIBANA_MTP_QSA_GUIDE": "1"}).mtp_qsa_guide  # HIBANA_FORK defaults to on
    assert EngineConfig.from_env({"HIBANA_MTP_QSA_GUIDE": "1", "HIBANA_FORK": "on", "HIBANA_PROFILE": "exact"}).mtp_qsa_guide
    assert not EngineConfig.from_env({"HIBANA_MTP_QSA_GUIDE": "1", "HIBANA_FORK": "off"}).mtp_qsa_guide
    assert not EngineConfig.from_env({"HIBANA_FORK": "on"}).mtp_qsa_guide


# The settings that modules used to read from the environment themselves (the fork's, and the request log's): each
# variable, its field, and its default with an empty environment.
MOVED = [
    ("HIBANA_RESULTS", "results_dir", "/data"), ("HIBANA_LOG_REQUESTS", "log_requests", True), ("HIBANA_LOG_IGNORE", "log_ignore", ""),
    ("HIBANA_HYPER_MIX_CUDA", "hyper_mix_cuda", 0), ("HIBANA_ROUTE_CANDIDATES", "route_candidates", None),
    ("HIBANA_ROUTE_PARSEVAL", "route_parseval", False), ("HIBANA_ROUTE_BETA", "route_beta", 0.0),
    ("HIBANA_W3_SKIP_REGEX", "w3_skip_regex", ""), ("HIBANA_WARMUP_PREFILL_TOKENS", "warmup_prefill_tokens", 4096),
    ("HIBANA_MTP_WEIGHTS", "mtp_weights", ""), ("HIBANA_MTP_W3_EXPERTS", "mtp_w3_experts", False),
    ("HIBANA_MTP_W3_EXPERTS_PATH", "mtp_w3_experts_path", ""), ("HIBANA_MTP_KV_FP8", "mtp_kv_fp8", False),
    ("HIBANA_THINK_GUARD", "think_guard", False), ("HIBANA_THINK_OPEN_ID", "think_open_id", 248068),
    ("HIBANA_THINK_CLOSE_ID", "think_close_id", 248069), ("HIBANA_THINK_EOS_ID", "think_eos_id", 248046),
    ("HIBANA_TOOL_OPEN_ID", "tool_open_id", 248058), ("HIBANA_TOOL_CLOSE_ID", "tool_close_id", 248059),
    ("HIBANA_CODE_FENCE_IDS", "code_fence_ids", (71093, 52451)), ("HIBANA_THINK_BUDGET_FRAC", "think_budget_frac", 0.75),
    ("HIBANA_THINK_MAX_TOKENS", "think_max_tokens", 24576), ("HIBANA_THINK_BUDGET_GRACE", "think_budget_grace", 48),
    ("HIBANA_THINK_GUARD_LOG", "think_guard_log", True), ("HIBANA_THINK_SOFT_BIAS", "think_soft_bias", 0.0),
    ("HIBANA_THINK_SOFT_FIRM_BIAS", "think_soft_firm_bias", 16.0), ("HIBANA_THINK_SOFT_START", "think_soft_start", 3584),
    ("HIBANA_THINK_SOFT_END", "think_soft_end", 8192), ("HIBANA_THINK_SOFT_FIRM_END", "think_soft_firm_end", 12288),
    ("HIBANA_THINK_SOFT_START_FRAC", "think_soft_start_frac", 0.25), ("HIBANA_THINK_SOFT_END_FRAC", "think_soft_end_frac", 0.50),
    ("HIBANA_THINK_SOFT_FIRM_FRAC", "think_soft_firm_frac", 0.68),
    ("HIBANA_TG_LONG_N", "tg_long_n", 24), ("HIBANA_TG_LONG_WIN", "tg_long_win", 4096), ("HIBANA_TG_LONG_THINK_K", "tg_long_think_k", 4),
    ("HIBANA_TG_LONG_THINK_HARD_K", "tg_long_think_hard_k", 6), ("HIBANA_TG_LONG_THINK_NOV_MAX", "tg_long_think_nov_max", 0.58),
    ("HIBANA_TG_LONG_VIS_N", "tg_long_vis_n", 64), ("HIBANA_TG_LONG_VIS_K", "tg_long_vis_k", 8),
    ("HIBANA_TG_LONG_VIS_HARD_K", "tg_long_vis_hard_k", 12), ("HIBANA_TG_LONG_VIS_NOV_MAX", "tg_long_vis_nov_max", 0.30),
    ("HIBANA_TG_SHORT_N", "tg_short_n", 10), ("HIBANA_TG_SHORT_WIN", "tg_short_win", 512), ("HIBANA_TG_SHORT_VIS_WIN", "tg_short_vis_win", 256),
    ("HIBANA_TG_SHORT_THINK_K", "tg_short_think_k", 8), ("HIBANA_TG_SHORT_VIS_K", "tg_short_vis_k", 7),
    ("HIBANA_TG_NOVELTY_MAX", "tg_novelty_max", 0.45), ("HIBANA_TG_SHORT_HARD_K", "tg_short_hard_k", 12),
    ("HIBANA_TG_SHORT_HARD_NOV_MAX", "tg_short_hard_nov_max", 0.65),
    ("HIBANA_TG_CODE_LONG_N", "tg_code_long_n", 64), ("HIBANA_TG_CODE_LONG_WIN", "tg_code_long_win", 2048),
    ("HIBANA_TG_CODE_LONG_K", "tg_code_long_k", 6), ("HIBANA_TG_CODE_NOVELTY_MAX", "tg_code_novelty_max", 0.25),
    ("HIBANA_TG_CODE_PERIODIC_REPS", "tg_code_periodic_reps", 12), ("HIBANA_TG_CODE_PERIODIC_P1_REPS", "tg_code_periodic_p1_reps", 64),
]


@pytest.mark.parametrize("name,field,default", MOVED)
def test_each_moved_setting_keeps_its_default_and_its_variable(name, field, default):
    import inspect
    for c in (EngineConfig.from_env({}), EngineConfig()):
        assert getattr(c, field) == default and type(getattr(c, field)) is type(default)
    # the field's line names its variable, and from_env reads that variable for it
    source = inspect.getsource(config)
    assert any(line.lstrip().startswith(f"{field}:") and f"# {name}" in line for line in source.splitlines())
    assert any(line.lstrip().startswith(f"{field}=") and f'"{name}"' in line for line in source.splitlines())


def test_the_moved_settings_parse_as_their_modules_parsed_them():
    assert len(MOVED) == 55 and len({f for _, f, _ in MOVED}) == 55
    env = lambda **kw: EngineConfig.from_env(kw)  # noqa: E731
    # numbers written "x or default": an empty value is the default
    c = env(HIBANA_THINK_SOFT_BIAS="", HIBANA_THINK_SOFT_START="", HIBANA_THINK_SOFT_FIRM_FRAC="", HIBANA_ROUTE_BETA="", HIBANA_ROUTE_CANDIDATES="")
    assert (c.think_soft_bias, c.think_soft_start, c.think_soft_firm_frac, c.route_beta, c.route_candidates) == (0.0, 3584, 0.68, 0.0, None)
    c = env(HIBANA_THINK_SOFT_BIAS="2.5", HIBANA_THINK_SOFT_START="100", HIBANA_ROUTE_BETA="0.5", HIBANA_ROUTE_CANDIDATES="24", HIBANA_ROUTE_PARSEVAL="1")
    assert (c.think_soft_bias, c.think_soft_start, c.route_beta, c.route_candidates, c.route_parseval) == (2.5, 100, 0.5, 24, True)
    # the warmup's long prefill: unset 4096, empty none
    assert (env(HIBANA_WARMUP_PREFILL_TOKENS="").warmup_prefill_tokens, env(HIBANA_WARMUP_PREFILL_TOKENS="8192").warmup_prefill_tokens) == (0, 8192)
    # the visible-text windows fall back to the thinking ones' variables, with their own defaults
    assert (env(HIBANA_TG_LONG_N="30").tg_long_n, env(HIBANA_TG_LONG_N="30").tg_long_vis_n) == (30, 30)
    assert env(HIBANA_TG_LONG_N="30", HIBANA_TG_LONG_VIS_N="48").tg_long_vis_n == 48
    assert (env(HIBANA_TG_SHORT_WIN="300").tg_short_win, env(HIBANA_TG_SHORT_WIN="300").tg_short_vis_win) == (300, 300)
    assert env(HIBANA_TG_SHORT_WIN="300", HIBANA_TG_SHORT_VIS_WIN="128").tg_short_vis_win == 128
    # token ids: comma-separated, blanks skipped, an empty value no ids at all
    assert env(HIBANA_CODE_FENCE_IDS="5, 6,,7").code_fence_ids == (5, 6, 7) and env(HIBANA_CODE_FENCE_IDS="").code_fence_ids == ()
    assert (env(HIBANA_THINK_CLOSE_ID="7").think_close_id, env(HIBANA_THINK_GUARD="1").think_guard, env(HIBANA_THINK_GUARD="true").think_guard) == (7, True, False)
    assert not env(HIBANA_THINK_GUARD_LOG="0").think_guard_log and env(HIBANA_THINK_GUARD_LOG="").think_guard_log
    # the request log: off for 0/false/no/off and for an empty value, any case
    assert [env(HIBANA_LOG_REQUESTS=v).log_requests for v in ("0", " False ", "NO", "off", "", "1", "yes")] == [False] * 5 + [True] * 2
    assert env(HIBANA_LOG_IGNORE="/a, /b").log_ignore == "/a, /b"
    # the head's settings and the skip list are stripped; the experts' switch is exactly "1"
    c = env(HIBANA_MTP_WEIGHTS=" /w.pt ", HIBANA_MTP_W3_EXPERTS=" 1 ", HIBANA_MTP_W3_EXPERTS_PATH=" /e.pt", HIBANA_W3_SKIP_REGEX=r" _hc\. ")
    assert (c.mtp_weights, c.mtp_w3_experts, c.mtp_w3_experts_path, c.w3_skip_regex) == ("/w.pt", True, "/e.pt", r"_hc\.")
    assert not env(HIBANA_MTP_W3_EXPERTS="true").mtp_w3_experts
    assert env(HIBANA_MTP_KV_FP8="1").mtp_kv_fp8 and not env(HIBANA_MTP_KV_FP8="true").mtp_kv_fp8
    assert (env(HIBANA_HYPER_MIX_CUDA="64").hyper_mix_cuda, env(HIBANA_RESULTS="/r").results_dir, env(HIBANA_RESULTS="").results_dir) == (64, "/r", "")
    # the fork's gates are not here: each setting is gated where it is used (fork.arith(), fork.draft())
    off = env(HIBANA_FORK="off", HIBANA_THINK_GUARD="1", HIBANA_HYPER_MIX_CUDA="16", HIBANA_MTP_KV_FP8="1")
    assert (off.think_guard, off.hyper_mix_cuda, off.mtp_kv_fp8) == (True, 16, True)
