"""Looped Flash-Next trial, spec chunk C3 (cal/specs/HIBANA_LOOPED_SPEC.md): one stand-alone prefill (no pools: `FlashNext.prefill`, dense attention,
so keep the text under the 2,048-token indexer budget) on the pinned checkpoint with the exact profile (FP8 trunk, NVFP4 experts, no 3-bit copies).

    python tools/looped_c3.py --label t1 --save /path/t1.pt                     # the checkpoint as shipped (HIBANA_LOOP_PASSES unset)
    python tools/looped_c3.py --label t2 --passes 2 --adapter DIR --ref /path/t1.pt --save /path/t2.pt

Prints the resolved snapshot and the loop settings first (a missing cache variable falls back to stock weights silently, memory #15836).
One model per process. Nothing here touches the serving engine."""

import argparse
import gc
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("CUDA_HOME", "/usr/local/cuda")
os.environ["PATH"] = f"/usr/local/cuda/bin:{os.environ.get('PATH', '')}"

import torch  # noqa: E402

CACHE = Path.home() / ".cache" / "huggingface"
PROMPT = "Return only JSON with keys city and country for the capital of France."


def chat(tok, text: str) -> list[int]:
    return tok.encode(f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--passes", type=int, default=1)
    ap.add_argument("--adapter", default=None, help="the MLX sidecar directory (mlx/default_t2)")
    ap.add_argument("--text", default=None, help="a text file: teacher-forced next-token statistics over its tokens (<= 2000)")
    ap.add_argument("--ablate", default="", help="comma list of adapter parts to switch off after load: lora_core, lora_coda, mixer (diagnosis only)")
    ap.add_argument("--save", default=None)
    ap.add_argument("--ref", default=None, help="a saved run to compare against")
    args = ap.parse_args()

    os.environ["HIBANA_FLASHNEXT_CACHE"] = str(CACHE)
    from hibana import target as targets
    from hibana.engine import config
    from hibana.tokenizer import SnapshotTokenizer

    import hibana
    print(f"[{args.label}] hibana imported from: {hibana.__file__} (loop-capable code: {hasattr(targets.get('flashnext'), 'loop')})", flush=True)
    target = targets.get("flashnext")
    snap = target.snapshot_dir()
    print(f"[{args.label}] snapshot: {snap}", flush=True)
    print(f"[{args.label}] pinned revision: {target.model_revision}; snapshot dir name matches: {snap.name == target.model_revision}", flush=True)
    assert snap.name == target.model_revision, "not the pinned checkpoint"
    fields = dict(target="flashnext", w3_decode=False, w3_checkpoint=None, flashnext_cache=str(CACHE))
    if args.passes > 1 or args.adapter:
        fields.update(loop_passes=args.passes, loop_adapter=args.adapter)
    print(f"[{args.label}] config: {fields}", flush=True)
    tok = SnapshotTokenizer(snap)
    if args.text:
        ids = tok.encode(Path(args.text).read_text())[:2000]
    else:
        ids = chat(tok, PROMPT)
    print(f"[{args.label}] {len(ids)} tokens", flush=True)

    gc.collect()
    torch.cuda.empty_cache()
    with config.using(config.current().replace(**fields)):
        started = time.perf_counter()
        model = targets.load_model(target, snap)
        torch.cuda.synchronize()
        print(f"[{args.label}] loaded in {time.perf_counter() - started:.0f}s; target.loop={model.target.loop}; loop_passes={getattr(model, 'loop_passes', 1)}; "
              f"GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB allocated", flush=True)
        ablate = {p for p in args.ablate.split(",") if p}
        if ablate - {"lora_core", "lora_coda", "mixer"}:
            raise SystemExit(f"unknown --ablate parts: {ablate}")
        if ablate and getattr(model, "loop_passes", 1) == 1:
            raise SystemExit("--ablate needs --passes 2 --adapter")
        if "lora_core" in ablate:
            for layer in model.visit_layers[len(model.layers):]:
                layer.mixer.lora = layer.moe.lora = None
        if "lora_coda" in ablate:
            for layer in model.layers[32:40]:
                layer.mixer.lora = layer.moe.lora = None
        if "mixer" in ablate:
            model.loop_adapter.mixer = lambda p, layer, h, s_prev: h
        if ablate:
            print(f"[{args.label}] ABLATED: {sorted(ablate)}", flush=True)
        x = torch.tensor(ids, dtype=torch.long, device="cuda")
        started = time.perf_counter()
        out = model.prefill(x)
        logits = model.logits(out["norm"]).float()
        torch.cuda.synchronize()
        print(f"[{args.label}] prefill+logits {time.perf_counter() - started:.2f}s; logits {tuple(logits.shape)}; finite: {bool(torch.isfinite(logits).all())}", flush=True)

    last = logits[-1]
    top = torch.topk(torch.log_softmax(last, -1), 5)
    print(f"[{args.label}] last-row top-5: " + " | ".join(f"{tok.decode([int(i)])!r} {float(v):.3f}" for v, i in zip(top.values, top.indices)), flush=True)
    stats = {}
    if args.text:
        lp = torch.log_softmax(logits[:-1], -1)
        nll = -lp.gather(1, x[1:, None]).squeeze(1)
        stats["nll_mean"] = float(nll.mean())
        stats["top1_matches_text"] = float((logits[:-1].argmax(-1) == x[1:]).float().mean())
        print(f"[{args.label}] teacher-forced over {len(ids) - 1} tokens: NLL {stats['nll_mean']:.4f}, top-1 equals the text's next token {stats['top1_matches_text']:.3f}", flush=True)
    if args.save:
        torch.save({"ids": ids, "logits": logits.to(torch.bfloat16).cpu(), "stats": stats, "label": args.label}, args.save)
        print(f"[{args.label}] saved {args.save}", flush=True)
    if args.ref:
        ref = torch.load(args.ref)
        assert ref["ids"] == ids, "the reference run used different tokens"
        r = ref["logits"].float().cuda()
        same = bool(torch.equal(r, logits.to(torch.bfloat16).float()))
        cos = torch.nn.functional.cosine_similarity(r, logits, dim=-1)
        lr, lq = torch.log_softmax(r, -1), torch.log_softmax(logits, -1)
        kl = (lr.exp() * (lr - lq)).sum(-1)
        agree = (r.argmax(-1) == logits.argmax(-1)).float()
        print(f"[{args.label}] vs {ref['label']}: bit-identical {same}; cosine per row min {float(cos.min()):.6f} mean {float(cos.mean()):.6f}; "
              f"KL({ref['label']}||{args.label}) mean {float(kl.mean()):.5f} max {float(kl.max()):.5f}; top-1 agreement {float(agree.mean()):.3f}; "
              f"last-row top-1 {int(r[-1].argmax())} vs {int(logits[-1].argmax())}", flush=True)
        if ref["stats"] and stats:
            print(f"[{args.label}] NLL {stats['nll_mean']:.4f} vs {ref['label']} {ref['stats']['nll_mean']:.4f}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
