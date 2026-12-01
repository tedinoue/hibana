"""The fork's own settings are inert with HIBANA_FORK=off, even when they are in the environment: the "off" arm is
upstream's behavior. Each is gated where it is read. The kernels and pools are stubbed: this runs on a CPU."""
from types import SimpleNamespace

import flashinfer
import pytest
import torch

from hibana import fork
from hibana.engine import config
from hibana.kernels import attention_plan, ops
from hibana.model import mtp_layer
from hibana.model.flashnext import attention


@pytest.mark.parametrize("draft,setting,dtype", [(True, "1", torch.float8_e4m3fn), (True, None, torch.bfloat16),
                                                 (False, "1", torch.bfloat16)])
def test_the_fp8_draft_kv_needs_the_fork(monkeypatch, capsys, draft, setting, dtype):
    monkeypatch.setattr(fork, "draft", lambda: draft)
    if setting is None:
        monkeypatch.delenv("HIBANA_MTP_KV_FP8", raising=False)
    else:
        monkeypatch.setenv("HIBANA_MTP_KV_FP8", setting)
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()
    stub = lambda *a, **k: SimpleNamespace(a=a, k=k)  # noqa: E731
    monkeypatch.setattr(ops, "RaggedAttention", stub)
    monkeypatch.setattr(attention, "FlashNextAttention", stub)
    monkeypatch.setattr(mtp_layer, "KvPool", stub)
    monkeypatch.setattr(flashinfer, "BatchPrefillWithPagedKVCacheWrapper", stub)
    monkeypatch.setattr(attention_plan, "AttentionPlanner", stub)
    monkeypatch.setattr(attention_plan.AttentionGeometry, "of_target", staticmethod(lambda target, page, dtype: dtype))
    monkeypatch.setattr(torch, "empty", lambda *a, **k: None)
    layer = mtp_layer.MtpLayer()
    target = SimpleNamespace(num_attention_heads=1, num_kv_heads=1, head_dim=1)
    layer._attention_setup(None, "mtp", torch.device("cpu"), target, None, "fp8", 4, 0)
    assert layer.kv.k["dtype"] is dtype and layer.attention.a[0] is dtype
    assert ("mtp draft kv: fp8" in capsys.readouterr().out) == (dtype is torch.float8_e4m3fn)


@pytest.mark.parametrize("arith,setting,kept_fp8", [(True, r"_hc\.", 2), (True, None, 0), (False, r"_hc\.", 0)])
def test_the_3bit_skip_list_needs_the_forks_arithmetic(monkeypatch, arith, setting, kept_fp8):
    from hibana.model.flashnext.model import FlashNext
    monkeypatch.setattr(fork, "arith", lambda: arith)
    if setting is None:
        monkeypatch.delenv("HIBANA_W3_SKIP_REGEX", raising=False)
    else:
        monkeypatch.setenv("HIBANA_W3_SKIP_REGEX", setting)
    monkeypatch.setattr(config, "_installed", None)  # the engine reads the environment once: here, at the first current()
    linears = {name: SimpleNamespace(shard=None, in_features=128, w3=None)
               for name in ("layers.0.mixer.qkv", "layers.0.attn_hc.down", "layers.0.attn_hc.up")}
    model = SimpleNamespace(precision="fp8", linears=lambda: linears.items())
    calibrated = SimpleNamespace(weights=dict.fromkeys(linears), directory="w3", identity="id",
                                 load_many=lambda loads: ["w3"] * len(loads))
    assert FlashNext.attach_calibrated(model, calibrated, log=None) == "id"
    assert sum(lin.w3 is None for lin in linears.values()) == kept_fp8
