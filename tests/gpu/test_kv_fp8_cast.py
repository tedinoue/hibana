"""The FP8 draft KV cast (`flashnext_fused._kv_fp8`) equals torch's `.to(float8_e4m3fn)`, which the target's FP8 KV pool
uses (`KvPool.write`), over every BF16 bit pattern, and `qkv_epilogue` writes FP8 k/v equal to torch's cast of its own
BF16 k/v. NaN inputs are compared as NaN-ness (both sides give a NaN; its payload is not asserted)."""
import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def test_kv_fp8_cast_matches_torch_on_all_bf16():
    from hibana.kernels.flashnext_fused import kv_fp8_cast
    x = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).cuda()
    ours = kv_fp8_cast(x)
    ref = x.to(torch.float8_e4m3fn)
    nan = torch.isnan(x.float())
    same = ours.view(torch.uint8) == ref.view(torch.uint8)
    both_nan = torch.isnan(ours.float()) & torch.isnan(ref.float())
    bad = ~(same | both_nan)
    assert int(bad.sum()) == 0, (f"{int(bad.sum())} of 65536 differ; first inputs: "
                                 f"{x[bad][:8].float().tolist()} ours {ours[bad][:8].float().tolist()} torch {ref[bad][:8].float().tolist()}")
    assert bool(torch.isnan(ours.float())[nan].all())


@pytest.mark.parametrize("shape", [(3, 4, 2, 128, 64), (7, 16, 2, 256, 64)])
def test_qkv_epilogue_fp8_cache_equals_cast_of_bf16(shape):
    from hibana.kernels.flashnext_fused import qkv_epilogue
    T, HQ, HKV, D, R = shape
    g = torch.Generator().manual_seed(0)
    qkv = (torch.randn(T, HQ * 2 * D + 2 * HKV * D, generator=g) * 2).to(torch.bfloat16).cuda()
    pos = torch.randint(0, 500, (T,), generator=g).cuda()
    cs = torch.randn(512, R, generator=g).to(torch.bfloat16).cuda()
    qw = (torch.randn(D, generator=g) * 0.1).to(torch.bfloat16).cuda()
    kw = (torch.randn(D, generator=g) * 0.1).to(torch.bfloat16).cuda()
    pages = torch.randperm(10, generator=g)[:T].to(torch.int32).cuda()
    kb = torch.zeros(10, 1, HKV, D, dtype=torch.bfloat16, device="cuda")
    vb = torch.zeros_like(kb)
    k8 = torch.zeros(10, 1, HKV, D, dtype=torch.float8_e4m3fn, device="cuda")
    v8 = torch.zeros_like(k8)
    qb = qkv_epilogue(qkv, pos, cs, qw, kw, kb, vb, pages, HQ, HKV, D, R, 1e-6)
    q8 = qkv_epilogue(qkv, pos, cs, qw, kw, k8, v8, pages, HQ, HKV, D, R, 1e-6)
    assert torch.equal(qb, q8)
    assert torch.equal(k8.view(torch.uint8), kb.to(torch.float8_e4m3fn).view(torch.uint8))
    assert torch.equal(v8.view(torch.uint8), vb.to(torch.float8_e4m3fn).view(torch.uint8))
