"""The three side-stream overlaps of the fork's arithmetic group (recipe patches 0012, 0014 and 0016 of prestonlogan's
Flash-Next v1.4.0) give the bits of running the same work in order: each with its switch on against its switch off
(HIBANA_MOE_OVERLAP, HIBANA_QSA_QKV_OVERLAP, HIBANA_GDN_CONV_OVERLAP; EngineConfig's moe_overlap, qsa_qkv_overlap,
gdn_conv_overlap).

Run on the GPU 2026-12-01. As first written it also compared the ids of a batch of 4 and failed on all three switches;
a control showed the batch differs between two runs of the same arm with every overlap off, so that comparison was
removed (see run_arm). What is compared is repeatable: single-request ids and the stored K/V bytes.

Two levels:
- MoeLayer alone on random weights (the style of test_w3_moe.py): the layer output's bits, eager and graph-captured, one row
  to prefill-sized calls, with the shared expert's FP8 projections and with their 3-bit copies.
- The pinned Flash-Next checkpoint through the executor, one executor (and its captured graphs) per arm: every switch on,
  then each one off. The switches are read when a graph is captured, so an arm cannot be changed by replaying. Compared:
  the generated ids, and the FP8 bytes every attention layer stored for the prompt and the reply (they depend on every
  earlier layer's output). The trunk projections the overlaps run get nearest-level 3-bit copies (`w3.attach`): the GDN
  overlap only runs where in_qkv and in_z take theirs. One prompt is past the indexer's budget, so its graphs select."""
import gc
import types

import pytest
import torch

from hibana import fork
from hibana import target as targets
from hibana.engine import config
from hibana.engine.sampler import SamplingParams
from hibana.kernels import w3, w3_moe

E = 16  # the kernel reads only the experts the ids name
SWITCHES = ("moe_overlap", "qsa_qkv_overlap", "gdn_conv_overlap")


@pytest.fixture(scope="module")
def arithmetic():
    """The arithmetic group on for the whole module, as under the fast profile (a test process has no profile)."""
    patch = pytest.MonkeyPatch()
    patch.setattr(fork, "arith", lambda: True)
    patch.setenv("HIBANA_FORK_ARITH", "1")  # what `fork._groups` publishes for the CUDA extensions
    yield
    patch.undo()


def using(**switches):
    return config.using(config.current().replace(**switches))


# ------------------------------------------------------------------ the MoE layer alone

@pytest.fixture(scope="module")
def experts():
    g = torch.Generator(device="cuda").manual_seed(5)

    def nvfp4(rows, k):
        packed = torch.randint(0, 256, (E, rows, k // 2), generator=g, device="cuda", dtype=torch.uint8)
        scales = (torch.rand(E, rows, k // 16, generator=g, device="cuda") * 0.02 + 0.001).to(torch.float8_e4m3fn)
        return packed, scales

    w13, s13 = nvfp4(2 * w3_moe.INTER, w3_moe.HIDDEN)
    w2, s2 = nvfp4(w3_moe.HIDDEN, w3_moe.INTER)
    scale2 = torch.rand(E, generator=g, device="cuda") * 0.5 + 0.25
    return w3_moe.calibrate(w13, s13, scale2, w2, s2, scale2.flip(0))[0]


def moe_layer(experts, three_bit: bool):
    from hibana.model.flashnext.linear import TrunkLinear
    from hibana.model.flashnext.moe import MoeLayer
    torch.manual_seed(11)
    h, inter = w3_moe.HIDDEN, w3_moe.INTER
    layer = object.__new__(MoeLayer)
    layer.w3, layer.experts, layer.topk, layer.keep, layer.budget, layer.per_request = experts, E, w3_moe.TOPK, 0, 0, 0
    layer.router = torch.randn(E, h, device="cuda", dtype=torch.bfloat16)
    layer.shared_gate_up = TrunkLinear.from_bf16((torch.randn(2 * inter, h, device="cuda") * 0.02).to(torch.bfloat16), "fp8")
    layer.shared_down = TrunkLinear.from_bf16((torch.randn(h, inter, device="cuda") * 0.02).to(torch.bfloat16), "fp8")
    layer.shared_gate_vec = (torch.randn(h, device="cuda") * 0.02).contiguous()
    if three_bit:
        w3.attach([("shared_gate_up", layer.shared_gate_up), ("shared_down", layer.shared_down)])
    return layer


@pytest.mark.parametrize("three_bit", [False, True])
@pytest.mark.parametrize("m", [1, 4, 16, 64, 200, 1500])  # 1,500: past w3_moe.WIDE_ROWS, the BF16 pairs
def test_moe_layer_output_is_the_same_bits_with_the_shared_expert_on_its_side_stream(arithmetic, experts, three_bit, m):
    from hibana.model.flashnext.moe import MoeLayer
    layer = moe_layer(experts, three_bit)
    torch.manual_seed(100 + m)
    x = torch.randn(m, w3_moe.HIDDEN, device="cuda", dtype=torch.bfloat16)
    ctx = types.SimpleNamespace(mode="prefill")  # routes every row in full, whatever the row count
    with using(moe_overlap=False):
        MoeLayer._side.clear()
        in_order = layer(x, ctx)
        assert not MoeLayer._side  # no side stream: upstream's order
    with using(moe_overlap=True):
        overlapped = layer(x, ctx)
        assert MoeLayer._side
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = layer(x, ctx)
        graph.replay()
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(overlapped.view(torch.int16), in_order.view(torch.int16))
    assert torch.equal(captured.view(torch.int16), in_order.view(torch.int16))


# ------------------------------------------------------------------ the served model, one executor per arm

def chat(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def run_arm(model, tok, off: str | None) -> dict:
    """Every overlap on, or `off` switched off: capture this arm's graphs, decode three requests one at a time (the bytes
    their attention layers stored, read before release) and four together (run, not compared)."""
    from hibana.cache.spec_budget import SpecConfig
    from hibana.engine.executor import Executor
    from hibana.engine.prompts import random_ids
    from hibana.model.flashnext.attention import FlashNextAttention
    from hibana.model.flashnext.gdn import FlashNextGdn
    from hibana.model.flashnext.moe import MoeLayer
    streams = {"moe_overlap": MoeLayer._side, "qsa_qkv_overlap": FlashNextAttention._qkv_stream, "gdn_conv_overlap": FlashNextGdn._side}
    for made in streams.values():
        made.clear()
    target = model.target
    text = (target.first_text_token, target.vocab_size)
    prompts = [chat(tok, "Write a Python function that returns the n-th Fibonacci number iteratively."),
               random_ids(300, 31, *text),
               random_ids(target.indexer_budget + 900, 32, *text)]  # past the budget: the selecting graphs and sparse attention
    attention_layers = [layer.index for layer in model.layers if isinstance(layer.mixer, FlashNextAttention)]
    out = {"ids": [], "kv": []}
    with using(**({off: False} if off else {})):
        ex = Executor(model, log=print, max_batch=4, max_context=32768, spec_config=SpecConfig("mtp", 4, "reconstruct", "bf16", None))
        try:
            ex.capture_graphs(log=print)
            ex.warmup(log=print)
            emitted = ex.spec.emitted
            for ids in prompts:
                req = ex.admit(ids, SamplingParams(max_new_tokens=24))
                ex.prefill(req)
                while not req.finished:
                    ex.decode_step([req])
                torch.cuda.synchronize()
                pages = req.pages[:len(req.prompt_ids) + len(req.output_ids) - 1].long()
                out["ids"].append(list(req.output_ids))
                out["kv"].append([pool.view(torch.uint8)[pages].cpu() for i in attention_layers for pool in ex.kv_pool.cache(i)])
                ex.release(req)
            ex.flush_cache()
            batch = ex.generate_batch([(ids, SamplingParams(max_new_tokens=32)) for ids in prompts + [random_ids(120, 33, *text)]])
            # The batch is run so the batched verify and draft graphs execute under each arm, and only its two repeatable requests are compared (items 0 and 2, in the test below):
            # on this tree a batch of 4 does not repeat run to run for the SAME arm, overlaps on or off (measured 2026-12-01,
            # one process: all-off against all-off and all-on against all-on each differ in the two random-token requests,
            # while single requests and the stored K/V are identical in every arm). An assertion on it fails for no overlap.
            out["batch_ids"] = [list(r.output_ids) for r in batch]
            assert ex.spec.emitted > emitted  # speculative rounds ran: the verify forwards are in the comparison
            ex.flush_cache()
        finally:
            del ex
            gc.collect()
            torch.cuda.empty_cache()
    out["streams"] = {name: bool(made) for name, made in streams.items()}
    return out


@pytest.fixture(scope="module")
def arms(arithmetic):
    from hibana.tokenizer import SnapshotTokenizer
    target = targets.get("flashnext")
    try:
        snap = target.snapshot_dir()
    except FileNotFoundError as exc:
        pytest.skip(str(exc))
    gc.collect()
    torch.cuda.empty_cache()
    # The FP8 trunk as the checkpoint gives it, without the calibrated copies (tests/conftest.py points those at the 27B's).
    with config.using(config.current().replace(target="flashnext", w3_decode=False, w3_checkpoint=None, ssd=False)):
        model = targets.load_model(target, snap)
        # nearest-level 3-bit copies for the projections the overlaps run: GDN in_qkv / in_z, attention qkv, the shared expert
        ours = (".in_qkv", ".in_z", ".qkv", ".shared_gate_up", ".shared_down")
        w3.attach([(name, lin) for name, lin in model.linears() if name.endswith(ours)])
        torch.cuda.empty_cache()
        tok = SnapshotTokenizer(snap)
        results = {off: run_arm(model, tok, off) for off in (None,) + SWITCHES}
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return results


def test_every_overlap_ran_in_the_arm_with_all_switches_on(arms):
    """Each layer made its side stream: the comparison below is against runs that did overlap."""
    assert arms[None]["streams"] == {name: True for name in SWITCHES}


@pytest.mark.parametrize("off", SWITCHES)
def test_a_switch_off_gives_the_same_ids_and_the_same_stored_kv(arms, off):
    on, arm = arms[None], arms[off]
    assert arm["streams"] == {name: name != off for name in SWITCHES}  # only this overlap was off
    assert arm["ids"] == on["ids"]
    # Batched decode: the two batch requests that repeat run to run (the chat prompt and the one past the indexer's budget;
    # items 0 and 2 in every control of 2026-12-01). The two short random-token requests do not repeat and are not compared.
    for k in (0, 2):
        assert arm["batch_ids"][k] == on["batch_ids"][k], f"batch request {k} differs with {off} off"
    for request, (a, b) in enumerate(zip(arm["kv"], on["kv"], strict=True)):
        differ = [i for i, (x, y) in enumerate(zip(a, b, strict=True)) if not torch.equal(x, y)]
        assert not differ, f"request {request}: attention K/V tensors {differ[:8]} differ with {off} off"
