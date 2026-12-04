"""The looped Flash-Next adapter's math (trial; cal/specs/HIBANA_LOOPED_SPEC.md): the workspace entry, the cross-pass mixers
and the LoRA deltas of `sliderforthewin/Looped-Qwen3.8-Flash-Next`, as pure torch functions on the [..., hc * H] hyper stream.

The numbers follow `mlx/default_t2/loop_adapter_mlx.safetensors` (the sidecar's `apply_workspace_entry`, `apply_mixer`,
`lora_delta`): FP32 arithmetic, one RMS norm per stream with a multiplier, results cast back to the stream's dtype.
The sidecar stores every norm weight zero-centred, so the multiplier is `1 + w` (the full checkpoint stores `w` raw: from
it pass `w` itself, never `1 + w`)."""

from __future__ import annotations

import json
from pathlib import Path

import torch

EPS = 1e-6


def streams(x: torch.Tensor, hc: int, hidden: int) -> torch.Tensor:
    """[..., hc * hidden] -> [..., hc, hidden] (stream-major, as `FlashNext.forward` builds `hyper`)."""
    return x.reshape(*x.shape[:-1], hc, hidden)


def rms_norm_mult(x4: torch.Tensor, mult: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """FP32 per-stream RMS norm: x * rsqrt(mean(x^2) + eps) * mult, `mult` [hc, hidden]."""
    xf = x4.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps) * mult


def rms_match(src: torch.Tensor, ref: torch.Tensor, eps: float = EPS) -> torch.Tensor:
    """Match FP32 RMS of `src` to `ref` along the last axis."""
    src_rms = torch.sqrt(src.pow(2).mean(-1, keepdim=True) + eps)
    ref_rms = torch.sqrt(ref.pow(2).mean(-1, keepdim=True) + eps)
    return src * (ref_rms / src_rms)


class LoopAdapter:
    """The adapter's tensors (a sidecar-format weights dict) on one device; `mult` tensors are `1 + w`, computed once."""

    def __init__(self, weights: dict[str, torch.Tensor], meta: dict, device: torch.device | str = "cpu"):
        self.meta = meta
        self.num_passes = int(meta["num_passes"])
        self.core_start, self.core_end = int(meta.get("core_start", 16)), int(meta.get("core_end", 32))
        self.hc, self.hidden = int(meta.get("hc_count", 4)), int(meta.get("hidden_size", 2560))
        self.mixer_layers = {int(i) for i in meta.get("mixer_layers", ())}
        if meta.get("mixer_source", "core_exit") != "core_exit":
            raise ValueError("only the core_exit mixer source is implemented")
        self.s_hat_mode = str(meta.get("s_hat_mode", "mul_ref_rms"))
        if self.s_hat_mode not in ("mul_ref_rms", "rms_match"):
            raise ValueError(f"unsupported s_hat_mode: {self.s_hat_mode!r}")
        self.delta_rms_match = bool(meta.get("delta_rms_match", False))
        self.loop_cd_omega = float(meta.get("loop_cd_omega", 0.0))
        self.loop_cd_ref = str(meta.get("loop_cd_ref", "prev"))
        self.loop_cd_rms_mode = str(meta.get("loop_cd_rms_mode", "global"))
        if self.loop_cd_ref not in ("prev", "first"):
            raise ValueError(f"unsupported loop_cd_ref: {self.loop_cd_ref!r}")
        if self.loop_cd_rms_mode not in ("global", "per_stream"):
            raise ValueError(f"unsupported loop_cd_rms_mode: {self.loop_cd_rms_mode!r}")
        self.w = {k: v.to(device) for k, v in weights.items()}
        self.device = torch.device(device)
        # Pre-fold `1 + w` norm multipliers on device once at load so graph capture never allocates or mutates `_mult`.
        self._mult: dict[str, torch.Tensor] = {
            k: 1.0 + v.float().reshape(self.hc, self.hidden)
            for k, v in self.w.items()
            if k.endswith(".weight") and v.numel() == self.hc * self.hidden
        }

    @classmethod
    def from_sidecar(cls, directory: str | Path, device: torch.device | str = "cpu") -> LoopAdapter:
        from safetensors.torch import load_file
        d = Path(directory)
        return cls(load_file(str(d / "loop_adapter_mlx.safetensors")), json.loads((d / "loop_adapter_mlx.json").read_text()), device)

    def mult(self, key: str) -> torch.Tensor:
        """`1 + w` of a zero-centred norm weight, FP32 [hc, hidden], cached."""
        m = self._mult.get(key)
        if m is None:
            m = self._mult[key] = 1.0 + self.w[key].float().reshape(self.hc, self.hidden)
        return m

    def entry(self, p: int, anchor: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        """The hyper stream entering extra pass p (1..T-1): anchor = the stream after layer 15, s_prev = the previous pass's output."""
        af, sf = (streams(t.float(), self.hc, self.hidden) for t in (anchor, s_prev))
        ns = rms_norm_mult(sf, self.mult("workspace_entry.norm_s.weight"))
        na = rms_norm_mult(af, self.mult("workspace_entry.norm_a.weight"))
        if self.s_hat_mode == "rms_match":
            s_hat = rms_match(ns, af)
        else:
            s_hat = ns * torch.sqrt(af.pow(2).mean(-1, keepdim=True) + EPS)
        a_t, b_t = self.w["workspace_entry.entry_a_t"], self.w["workspace_entry.entry_b_t"]
        cat = torch.cat([ns.flatten(-2), na.flatten(-2)], dim=-1).to(a_t.dtype)
        delta = streams(((cat @ a_t) @ b_t).float(), self.hc, self.hidden)
        gs = self.w[f"pass.{p}.workspace_entry.gs_tanh"].float()
        if self.delta_rms_match:
            delta = rms_match(delta, af)
            gm_t = self.w.get(f"pass.{p}.workspace_entry.gm_tanh")
            gm = gm_t.float() if gm_t is not None else torch.tanh(self.w[f"pass.{p}.workspace_entry.gm"].float())
        else:
            gm = self.w[f"pass.{p}.workspace_entry.gm"].float()
        return (af + gs * (s_hat - af) + gm * delta).flatten(-2).to(anchor.dtype)

    def has_mixer(self, layer: int) -> bool:
        return layer in self.mixer_layers

    def mixer(self, p: int, layer: int, h: torch.Tensor, s_prev: torch.Tensor) -> torch.Tensor:
        """The stream before `layer` (16..31) on extra pass p; the source is the previous pass's output, the same for every layer."""
        if layer not in self.mixer_layers:
            return h
        u = rms_norm_mult(streams(s_prev.float(), self.hc, self.hidden), self.mult(f"mixer.{layer}.norm.weight")).flatten(-2)
        a_t, b_t = self.w[f"mixer.{layer}.mix_a_t"], self.w[f"mixer.{layer}.mix_b_t"]
        delta = streams(((u.to(a_t.dtype) @ a_t) @ b_t).float(), self.hc, self.hidden)
        hf = streams(h.float(), self.hc, self.hidden)
        if self.delta_rms_match:
            delta = rms_match(delta, hf)
            opd_t = self.w.get(f"pass.{p}.mixer.{layer}.one_plus_dkappa_tanh")
            opd = opd_t.float() if opd_t is not None else 1.0 + torch.tanh(self.w[f"pass.{p}.mixer.{layer}.one_plus_dkappa"].float() - 1.0)
            gamma_t = self.w.get(f"pass.{p}.mixer.{layer}.gamma_tanh")
            gamma = gamma_t.float() if gamma_t is not None else torch.tanh(self.w[f"pass.{p}.mixer.{layer}.gamma"].float())
        else:
            opd = self.w[f"pass.{p}.mixer.{layer}.one_plus_dkappa"].float()
            gamma = self.w[f"pass.{p}.mixer.{layer}.gamma"].float()
        return (opd * hf + gamma * delta).flatten(-2).to(h.dtype)

    def has_prefix(self, prefix: str) -> bool:
        return any(k.startswith(prefix + ".") for k in self.w)

    def loop_cd(self, s_final: torch.Tensor, s_ref: torch.Tensor, omega: float | None = None) -> torch.Tensor:
        """Optional inference-time LoopCD-Hidden right before Coda L32: RMS-matched extrapolation in FP32, cast back to stream dtype."""
        w = self.loop_cd_omega if omega is None else float(omega)
        if w == 0.0 or self.num_passes < 2:
            return s_final
        mf, rf = s_final.float(), s_ref.float()
        if self.loop_cd_rms_mode == "global":
            ext = mf + w * (mf - rf)
            s_rms = torch.sqrt(ext.pow(2).mean(-1, keepdim=True) + EPS)
            r_rms = torch.sqrt(mf.pow(2).mean(-1, keepdim=True) + EPS)
            return (ext * (r_rms / s_rms)).to(s_final.dtype)
        mf4 = streams(mf, self.hc, self.hidden)
        rf4 = streams(rf, self.hc, self.hidden)
        ext4 = mf4 + w * (mf4 - rf4)
        s_rms = torch.sqrt(ext4.pow(2).mean(-1, keepdim=True) + EPS)
        r_rms = torch.sqrt(mf4.pow(2).mean(-1, keepdim=True) + EPS)
        return (ext4 * (r_rms / s_rms)).flatten(-2).to(s_final.dtype)

    def lora(self, key_prefix: str, x: torch.Tensor) -> torch.Tensor | None:
        """(x @ a_t) @ b_eff_t for `pass.{p}.layers.{L}.{sub}` (core, p >= 1) or `coda.layers.{L}.{sub}`; None when absent."""
        a_t, b_t = self.w.get(f"{key_prefix}.a_t"), self.w.get(f"{key_prefix}.b_eff_t")
        if a_t is None or b_t is None:
            return None
        return ((x.to(a_t.dtype) @ a_t) @ b_t).to(x.dtype)


class LayerLora:
    """The LoRA deltas of one visit's layer: keys `{prefix}.{sub}.{a_t,b_eff_t}` with prefix `pass.{p}.layers.{L}` (an extra core visit)
    or `coda.layers.{L}`. Each hook adds `(x @ a_t) @ b_eff_t` to the output of the wrapped projection, x being that projection's own input;
    `None` from `delta` means the sidecar has no LoRA there."""

    def __init__(self, adapter: LoopAdapter, prefix: str):
        self.adapter, self.prefix = adapter, prefix

    def delta(self, sub: str, x: torch.Tensor) -> torch.Tensor | None:
        return self.adapter.lora(f"{self.prefix}.{sub}", x)

    def add(self, sub: str, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        d = self.delta(sub, x)
        return y if d is None else y + d

    def add_fused(self, subs: tuple[str, ...], x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        """y is the output of a projection that fuses the parts `subs` in order ([q | k | v], [gate | up]): each part's delta goes onto its slice.
        A part without a LoRA would make the later offsets unknowable, so all of them must be present."""
        deltas = [self.delta(s, x) for s in subs]
        if any(d is None for d in deltas):
            if all(d is None for d in deltas):
                return y
            raise KeyError(f"{self.prefix}: LoRA present for only some of {subs}")
        y, off = y.clone(), 0
        for d in deltas:
            y[..., off:off + d.shape[-1]] += d
            off += d.shape[-1]
        if off != y.shape[-1]:
            raise ValueError(f"{self.prefix}: LoRA slices cover {off} of {y.shape[-1]} output columns of {subs}")
        return y
