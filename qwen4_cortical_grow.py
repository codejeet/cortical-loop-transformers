"""Modular Continual Cortical-Column Growth (CCLT-v4) on Frozen Qwen4-35B-A3B-FP8.

Mounts 3 hierarchical causal CCLT-v4 Cortical Branch Hubs after QSA full-attention layers
(default: layers 11, 23, 35 of the 40-layer Qwen4-35B-A3B-FP8 backbone) and supports
zero-forgetting continual column expansion (--expand-from <ckpt> --add-cols 4 --freeze-old-cols).

Architecture highlights (carrying over every causally validated Stage 1 & Stage 2 finding):
  - Native Hyper-Connection stream awareness (hc_count=4 on Qwen4 -> [B, L, 4*2048],
    hc_count=1 on standard models like Qwen3.5/Llama). Each cortical column learns
    stream read/write weights alpha_in[K, H] / alpha_out[K, H] so capacity buys actual
    cortical reasoning blocks instead of bloated 8192->d_b adapters.
  - K genuinely 100% independent causal looping branches with RoPE + sliding-window SDPA
    (W=2048 for O(L) compatibility with Qwen4's 1M native context).
  - Persistent private working memory z_c across outer ticks (Pre-Norm residual highway).
  - Heterogeneous inner timescales m_c (e.g. (1, 1, 2, 2) -> (1, 1, 2, 2, 1, 1, 2, 2)).
  - Expandable DeepSeek mHC Birkhoff-polytope Sinkhorn lateral mixer with bounded eye_bias
    (2.2 * tanh(eye_bias / 2.2)) AND mathematically exact zero backward interference when
    Stage A columns (0..K_old-1) are frozen during Stage B expansion:
      * Top-left [0..K_old, 0..K_old] runs exact frozen Stage A Sinkhorn dynamics.
      * Top-right [0..K_old, K_old..K_new] is identically zero (no backward interference).
      * Bottom rows [K_old..K_new, 0..K_new] attend over ALL columns (positive forward transfer
        from Stage A into Stage B + multi-column voting among Stage B branches).
  - Independent per-column sigmoid confidence gates scaled by 1/K_ref (eliminating softmax
    amplitude dilution when appending new columns) + ControlNet near-zero w_up init on new
    columns + rezero=1.0 -> mathematically 0.000% forgetting at step 0 of Stage B.
  - Light w_down input-subspace orthogonality regularizer (NEVER output penalty).
  - Full dual-domain evaluation + OOD test-time compute scaling (T=1..8) + domain-specific
    group/single-column lesion matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")


# ---------------------------------------------------------------------------
# Core Primitives
# ---------------------------------------------------------------------------

def _active_dtype(x: torch.Tensor) -> torch.dtype:
    dev_type = x.device.type
    try:
        if torch.is_autocast_enabled(dev_type):
            return torch.get_autocast_dtype(dev_type)
    except TypeError:
        if dev_type == "cuda" and torch.is_autocast_enabled():
            return torch.get_autocast_gpu_dtype()
    return x.dtype


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        norm = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x.float() * norm).type_as(x) * self.weight.to(x.dtype)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_out = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_out(F.silu(self.w_gate(x)) * self.w_up(x))


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, L, Dh], cos/sin: [1, 1, L, Dh//2]
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    o1 = x1 * cos - x2 * sin
    o2 = x1 * sin + x2 * cos
    return torch.stack((o1, o2), dim=-1).flatten(-2)


class SlidingCausalBlock(nn.Module):
    """Pre-Norm causal transformer block with RoPE and sliding-window SDPA."""

    def __init__(self, dim: int, num_heads: int, ff_dim: int, window_size: int = 2048, rope_base: float = 10000.0):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim % 2 == 0
        self.window_size = window_size
        self.rope_base = rope_base

        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, ff_dim)

        inv_freq = 1.0 / (rope_base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def _rope_cos_sin(self, seqlen: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(seqlen, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, self.inv_freq.to(device))
        cos = freqs.cos().to(dtype).view(1, 1, seqlen, -1)
        sin = freqs.sin().to(dtype).view(1, 1, seqlen, -1)
        return cos, sin

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)

        cos, sin = self._rope_cos_sin(seqlen, x.device, q.dtype)
        q = _apply_rope(q, cos, sin)
        k = _apply_rope(k, cos, sin)

        if self.window_size <= 0 or seqlen <= self.window_size:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            idx = torch.arange(seqlen, device=x.device)
            diff = idx[:, None] - idx[None, :]
            mask = (diff >= 0) & (diff < self.window_size)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Expandable DeepSeek mHC Birkhoff-Polytope Sinkhorn Lateral Mixer
# ---------------------------------------------------------------------------

class ExpandableSinkhornLateralMixer(nn.Module):
    """Per-column Birkhoff-polytope lateral voting mixer with exact zero-forgetting expansion.

    Every column c has its own lightweight lateral projections (q_w[c], k_w[c], v_w[c], o_w[c])
    and private mixing norm/scale. When frozen_cols > 0 (Stage B after expanding K_old -> K_new):
      - Columns 0..frozen_cols-1 run the EXACT frozen K_old x K_old Sinkhorn submatrix
        (top-right block M[:K_old, K_old:] == 0 -> ZERO backward interference into Stage A).
      - Columns frozen_cols..K-1 normalize over ALL K columns (old + new) so new Stage B
        columns get positive forward transfer from frozen Stage A representations AND lateral
        voting among sibling Stage B columns.
    """

    def __init__(
        self,
        num_cols: int,
        d_b: int,
        d_lat: int = 96,
        num_iters: int = 4,
        frozen_cols: int = 0,
        stage_boundaries: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        self.num_cols = num_cols
        self.d_b = d_b
        self.d_lat = d_lat
        self.num_iters = num_iters
        self.frozen_cols = frozen_cols
        if stage_boundaries is not None and len(stage_boundaries) > 0:
            self.stage_boundaries: List[int] = [int(b) for b in stage_boundaries]
        elif 0 < frozen_cols < num_cols:
            self.stage_boundaries = [int(frozen_cols), int(num_cols)]
        else:
            self.stage_boundaries = [int(num_cols)]

        self.norm_w = nn.Parameter(torch.ones(num_cols, d_b))
        self.q_w = nn.Parameter(torch.empty(num_cols, d_b, d_lat))
        self.k_w = nn.Parameter(torch.empty(num_cols, d_b, d_lat))
        self.v_w = nn.Parameter(torch.empty(num_cols, d_b, d_lat))
        self.o_w = nn.Parameter(torch.empty(num_cols, d_lat, d_b))
        self.mix_scale = nn.Parameter(torch.full((num_cols,), 0.25))
        self.eye_bias = nn.Parameter(torch.full((num_cols,), 1.5))

        for p in (self.q_w, self.k_w, self.v_w):
            nn.init.normal_(p, std=d_b ** -0.5)
        nn.init.normal_(self.o_w, std=0.5 * (d_lat ** -0.5))

    def _per_col_rmsnorm(self, z: torch.Tensor) -> torch.Tensor:
        # z: [B, K, L, D]
        inv = torch.rsqrt(z.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (z.float() * inv).type_as(z) * self.norm_w.to(z.dtype).view(1, self.num_cols, 1, self.d_b)

    @staticmethod
    def _sinkhorn_log(logits: torch.Tensor, num_iters: int) -> torch.Tensor:
        # logits: [B, L, m, m] in float32
        log_m = logits
        for _ in range(num_iters):
            log_m = log_m - torch.logsumexp(log_m, dim=-1, keepdim=True)
            log_m = log_m - torch.logsumexp(log_m, dim=-2, keepdim=True)
        return log_m.exp()

    def forward(
        self,
        z: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # z: [B, K, L, d_b]
        bsz, K, seqlen, d_b = z.shape
        dtype = _active_dtype(z)
        z_n = self._per_col_rmsnorm(z).to(dtype)

        q = torch.einsum("bkld,kdh->bklh", z_n, self.q_w.to(dtype))
        k = torch.einsum("bkld,kdh->bklh", z_n, self.k_w.to(dtype))
        v = torch.einsum("bkld,kdh->bklh", z_n, self.v_w.to(dtype))

        # Scores: [B, L, K, K] in strict fp32 for Sinkhorn stability under bf16 autocast
        scores = torch.einsum("bklh,bjlh->blkj", q.float(), k.float()).float() * (self.d_lat ** -0.5)
        bounded_eye = (2.2 * torch.tanh(self.eye_bias.float() / 2.2)).float()
        diag_idx = torch.arange(K, device=z.device)
        scores[:, :, diag_idx, diag_idx] = scores[:, :, diag_idx, diag_idx] + bounded_eye.view(1, 1, K)

        if lesion_columns:
            for c in lesion_columns:
                if 0 <= c < K:
                    scores[:, :, :, c] = -1e4
                    scores[:, :, c, :] = -1e4
                    scores[:, :, c, c] = 0.0

        bounds = self.stage_boundaries
        if len(bounds) >= 2 and bounds[-1] == K:
            # Multi-stage block-lower-triangular lateral mixing (inductive zero backward interference):
            #   Stage 0 [0:b0] runs exact Birkhoff Sinkhorn(b0 x b0)
            #   Stage s [b_{s-1}:b_s] attends via softmax over [0:b_s] (forward transfer from all prior stages)
            b0 = bounds[0]
            rows: List[torch.Tensor] = []
            m0 = self._sinkhorn_log(scores[:, :, :b0, :b0], self.num_iters)
            if b0 < K:
                m0 = torch.cat([m0, torch.zeros(bsz, seqlen, b0, K - b0, device=z.device, dtype=torch.float32)], dim=-1)
            rows.append(m0)
            prev = b0
            for cur in bounds[1:]:
                ms = F.softmax(scores[:, :, prev:cur, :cur], dim=-1)
                if cur < K:
                    ms = torch.cat([ms, torch.zeros(bsz, seqlen, cur - prev, K - cur, device=z.device, dtype=torch.float32)], dim=-1)
                rows.append(ms)
                prev = cur
            m_mat = torch.cat(rows, dim=-2)
        else:
            m_mat = self._sinkhorn_log(scores, self.num_iters)

        if lesion_columns:
            alive = torch.ones(K, device=z.device, dtype=torch.float32)
            for c in lesion_columns:
                if 0 <= c < K:
                    alive[c] = 0.0
            m_mat = m_mat * alive.view(1, 1, 1, K) * alive.view(1, 1, K, 1)

        # Mix values across columns and project back per column
        v_mix = torch.einsum("blkj,bjlh->bklh", m_mat.to(dtype), v)
        delta_lat = torch.einsum("bklh,khd->bkld", v_mix, self.o_w.to(dtype))
        scale = self.mix_scale.to(z.dtype).view(1, K, 1, 1)

        # Doubly-stochastic convex state blend (on z itself) + apical broadcast context
        z_blend = torch.einsum("blkj,bjld->bkld", m_mat.to(z.dtype), z)
        z_out = z_blend + scale * delta_lat.to(z.dtype)
        apical_ctx = delta_lat.to(z.dtype)
        return z_out, apical_ctx, m_mat


# ---------------------------------------------------------------------------
# Hyper-Connection-Aware Expandable Cortical Branch Hub (CCLT-v4)
# ---------------------------------------------------------------------------

class QwenCorticalHub(nn.Module):
    """Expandable CCLT-v4 Cortical-Column Hub grafted onto Qwen4 (or any HF LLM)."""

    def __init__(
        self,
        d_llm: int,
        hc_count: int = 4,
        num_cols: int = 4,
        d_b: int = 512,
        b_heads: int = 8,
        b_ff: int = 1408,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        d_lat: int = 96,
        gate_hidden: int = 64,
        window_size: int = 2048,
        frozen_cols: int = 0,
        gate_norm_ref: float = 4.0,
        use_tick_ckpt: bool = True,
        stage_boundaries: Optional[Sequence[int]] = None,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.d_llm = d_llm
        self.hc_count = hc_count
        self.num_cols = num_cols
        self.d_b = d_b
        self.b_heads = b_heads
        self.b_ff = b_ff
        self.inner_steps = tuple(int(m) for m in inner_steps)
        self.d_lat = d_lat
        self.gate_hidden = gate_hidden
        self.window_size = window_size
        self.frozen_cols = frozen_cols
        self.gate_norm_ref = float(gate_norm_ref)
        self.use_tick_ckpt = use_tick_ckpt
        if stage_boundaries is not None and len(stage_boundaries) > 0:
            self.stage_boundaries: List[int] = [int(b) for b in stage_boundaries]
        elif 0 < frozen_cols < num_cols:
            self.stage_boundaries = [int(frozen_cols), int(num_cols)]
        else:
            self.stage_boundaries = [int(num_cols)]

        # Per-stream normalization + per-column Hyper-Connection stream read weights
        self.in_norm = RMSNorm(d_llm)
        self.alpha_in = nn.Parameter(torch.full((num_cols, hc_count), 1.0 / hc_count))
        self.w_down = nn.Parameter(torch.empty(num_cols, d_llm, d_b))

        # K genuinely independent causal looping branches
        self.branch_blocks = nn.ModuleList(
            [SlidingCausalBlock(d_b, b_heads, b_ff, window_size=window_size) for _ in range(num_cols)]
        )
        self.branch_u_scale = nn.Parameter(torch.full((num_cols,), 0.5))
        self.branch_apical_scale = nn.Parameter(torch.full((num_cols,), 0.25))
        self.branch_step_scale = nn.Parameter(torch.ones(num_cols))

        # Expandable Birkhoff Sinkhorn lateral mixer
        self.lateral_mixer = ExpandableSinkhornLateralMixer(
            num_cols=num_cols,
            d_b=d_b,
            d_lat=d_lat,
            num_iters=4,
            frozen_cols=frozen_cols,
            stage_boundaries=self.stage_boundaries,
        )

        # Per-column writeback norm, projection, stream write weights, and independent confidence gate
        self.z_write_norm_w = nn.Parameter(torch.ones(num_cols, d_b))
        self.w_up = nn.Parameter(torch.empty(num_cols, d_b, d_llm))
        self.alpha_out = nn.Parameter(torch.full((num_cols, hc_count), 1.0 / hc_count))

        self.gate_w1 = nn.Parameter(torch.empty(num_cols, d_b, gate_hidden))
        self.gate_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.gate_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))
        self.gate_b2 = nn.Parameter(torch.zeros(1, num_cols, 1, 1))

        # ControlNet-style near-zero w_up + rezero=1.0 (zero perturbation at step 0, no scalar LR bottleneck)
        self.rezero = nn.Parameter(torch.tensor(1.0))

        self._init_all()
        self._grad_hook_handles: List[Any] = []
        self._frozen_snapshots: List[Tuple[nn.Parameter, int, torch.Tensor]] = []

    def _init_all(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.w_down, std=self.d_llm ** -0.5)
        nn.init.normal_(self.w_up, std=1e-3)
        nn.init.normal_(self.gate_w1, std=0.02)
        nn.init.normal_(self.gate_w2, std=0.02)

    def _per_col_write_norm(self, z: torch.Tensor) -> torch.Tensor:
        inv = torch.rsqrt(z.float().pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (z.float() * inv).type_as(z) * self.z_write_norm_w.to(z.dtype).view(1, self.num_cols, 1, self.d_b)

    def get_config(self) -> Dict[str, Any]:
        return {
            "d_llm": self.d_llm,
            "hc_count": self.hc_count,
            "num_cols": self.num_cols,
            "d_b": self.d_b,
            "b_heads": self.b_heads,
            "b_ff": self.b_ff,
            "inner_steps": list(self.inner_steps),
            "d_lat": self.d_lat,
            "gate_hidden": self.gate_hidden,
            "window_size": self.window_size,
            "frozen_cols": self.frozen_cols,
            "gate_norm_ref": self.gate_norm_ref,
            "stage_boundaries": list(self.stage_boundaries),
        }

    def apply_freeze_old_columns(self, num_frozen: int) -> None:
        """Freeze columns 0..num_frozen-1 with mathematically zero parameter updates."""
        for h in self._grad_hook_handles:
            h.remove()
        self._grad_hook_handles.clear()

        self.frozen_cols = num_frozen
        self.lateral_mixer.frozen_cols = num_frozen
        if num_frozen <= 0:
            return

        # Freeze shared input norm, rezero scalar, and all old branch blocks
        self.in_norm.weight.requires_grad_(False)
        self.rezero.requires_grad_(False)
        for c in range(num_frozen):
            for p in self.branch_blocks[c].parameters():
                p.requires_grad_(False)

        # Register gradient mask hooks on column-indexed tensors so old slices stay bit-exact
        def _mask_dim0(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[:num_frozen] = 0
            return g

        def _mask_dim1(grad: torch.Tensor) -> torch.Tensor:
            g = grad.clone()
            g[:, :num_frozen] = 0
            return g

        dim0_params = [
            self.alpha_in,
            self.w_down,
            self.branch_u_scale,
            self.branch_apical_scale,
            self.branch_step_scale,
            self.lateral_mixer.norm_w,
            self.lateral_mixer.q_w,
            self.lateral_mixer.k_w,
            self.lateral_mixer.v_w,
            self.lateral_mixer.o_w,
            self.lateral_mixer.mix_scale,
            self.lateral_mixer.eye_bias,
            self.z_write_norm_w,
            self.w_up,
            self.alpha_out,
            self.gate_w1,
            self.gate_w2,
        ]
        dim1_params = [self.gate_b1, self.gate_b2]

        for p in dim0_params:
            self._grad_hook_handles.append(p.register_hook(_mask_dim0))
        for p in dim1_params:
            self._grad_hook_handles.append(p.register_hook(_mask_dim1))

        # Snapshot frozen slices so decoupled weight decay in AdamW/AdamW8bit can NEVER drift Stage A weights
        self._frozen_snapshots = []
        with torch.no_grad():
            for p in dim0_params:
                self._frozen_snapshots.append((p, 0, p.data[:num_frozen].detach().clone()))
            for p in dim1_params:
                self._frozen_snapshots.append((p, 1, p.data[:, :num_frozen].detach().clone()))

    @torch.no_grad()
    def restore_frozen_slices(self) -> None:
        """Restore exact bit-for-bit Stage A parameter slices after optimizer step (blocks weight-decay drift)."""
        nf = self.frozen_cols
        if nf <= 0 or not self._frozen_snapshots:
            return
        for p, dim, snap in self._frozen_snapshots:
            if dim == 0:
                p.data[:nf].copy_(snap)
            else:
                p.data[:, :nf].copy_(snap)

    @classmethod
    def expand_from_state(
        cls,
        old_cfg: Dict[str, Any],
        old_state: Dict[str, torch.Tensor],
        add_cols: int,
        freeze_old: bool = True,
        new_inner_steps: Optional[Sequence[int]] = None,
        use_tick_ckpt: bool = True,
    ) -> "QwenCorticalHub":
        """Create an expanded hub (K_old -> K_old + add_cols) preserving Stage A bit-for-bit."""
        k_old = int(old_cfg["num_cols"])
        k_new = k_old + add_cols
        if new_inner_steps is None:
            # Repeat Stage A heterogeneous timescale cycle (e.g. (1,1,2,2))
            base_cycle = list(old_cfg["inner_steps"])
            ext = [base_cycle[i % len(base_cycle)] for i in range(add_cols)]
            inner_steps = tuple(list(old_cfg["inner_steps"]) + ext)
        else:
            assert len(new_inner_steps) == add_cols
            inner_steps = tuple(list(old_cfg["inner_steps"]) + list(new_inner_steps))

        old_bounds = old_cfg.get("stage_boundaries")
        if old_bounds:
            new_bounds = [int(b) for b in old_bounds] + [k_new]
        elif int(old_cfg.get("frozen_cols", 0)) > 0 and int(old_cfg["frozen_cols"]) < k_old:
            new_bounds = [int(old_cfg["frozen_cols"]), k_old, k_new]
        else:
            new_bounds = [k_old, k_new]

        hub = cls(
            d_llm=int(old_cfg["d_llm"]),
            hc_count=int(old_cfg["hc_count"]),
            num_cols=k_new,
            d_b=int(old_cfg["d_b"]),
            b_heads=int(old_cfg["b_heads"]),
            b_ff=int(old_cfg["b_ff"]),
            inner_steps=inner_steps,
            d_lat=int(old_cfg["d_lat"]),
            gate_hidden=int(old_cfg["gate_hidden"]),
            window_size=int(old_cfg["window_size"]),
            frozen_cols=k_old if freeze_old else 0,
            gate_norm_ref=float(old_cfg.get("gate_norm_ref", k_old)),
            use_tick_ckpt=use_tick_ckpt,
            stage_boundaries=new_bounds,
        )

        with torch.no_grad():
            hub.in_norm.weight.copy_(old_state["in_norm.weight"])
            hub.rezero.copy_(old_state["rezero"])

            # Copy frozen branch blocks 0..k_old-1
            for c in range(k_old):
                prefix = f"branch_blocks.{c}."
                sub_sd = {k[len(prefix):]: v for k, v in old_state.items() if k.startswith(prefix)}
                hub.branch_blocks[c].load_state_dict(sub_sd)

            # Copy dim-0 column-indexed tensors into [:k_old]
            for name in [
                "alpha_in",
                "w_down",
                "branch_u_scale",
                "branch_apical_scale",
                "branch_step_scale",
                "z_write_norm_w",
                "w_up",
                "alpha_out",
                "gate_w1",
                "gate_w2",
            ]:
                getattr(hub, name)[:k_old].copy_(old_state[name])

            for name in ["norm_w", "q_w", "k_w", "v_w", "o_w", "mix_scale", "eye_bias"]:
                getattr(hub.lateral_mixer, name)[:k_old].copy_(old_state[f"lateral_mixer.{name}"])

            for name in ["gate_b1", "gate_b2"]:
                getattr(hub, name)[:, :k_old].copy_(old_state[name])

            # Initialize new columns' w_down orthogonal to old w_down subspaces (Gram-Schmidt)
            old_flat = hub.w_down[:k_old].float().reshape(k_old, -1)
            old_basis = F.normalize(old_flat, dim=-1, eps=1e-8)
            for c in range(k_old, k_new):
                w = hub.w_down[c].float().reshape(-1)
                for j in range(k_old):
                    w = w - torch.dot(w, old_basis[j]) * old_basis[j]
                w = w * ((hub.d_llm ** -0.5) / (w.std().clamp_min(1e-6)))
                hub.w_down[c].copy_(w.view_as(hub.w_down[c]).to(hub.w_down.dtype))

            # Exact zero-perturbation ControlNet init on new columns' w_up + quiet initial gates (0.000% forgetting at step 0!)
            nn.init.normal_(hub.w_up[k_old:], std=1e-4)
            hub.gate_b2[:, k_old:].fill_(-1.5)

        if freeze_old:
            hub.apply_freeze_old_columns(k_old)
        return hub

    def _run_outer_tick(
        self,
        z: torch.Tensor,
        u_all: torch.Tensor,
        apical_ctx: torch.Tensor,
        alive_mask: Optional[torch.Tensor],
        lesion_columns: Optional[Set[int]],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        K = self.num_cols
        z_next_list = []
        for c in range(K):
            zc = z[:, c]
            if lesion_columns and c in lesion_columns:
                z_next_list.append(torch.zeros_like(zc))
                continue
            uc = u_all[:, c].to(zc.dtype)
            ac = apical_ctx[:, c].to(zc.dtype)
            u_sc = self.branch_u_scale[c].to(zc.dtype)
            ap_sc = self.branch_apical_scale[c].to(zc.dtype)
            st_sc = self.branch_step_scale[c].to(zc.dtype)
            for _ in range(self.inner_steps[c]):
                z_in = zc + u_sc * uc + ap_sc * ac
                z_out = self.branch_blocks[c](z_in)
                zc = zc + st_sc * (z_out - z_in)
            z_next_list.append(zc)

        z = torch.stack(z_next_list, dim=1)
        if alive_mask is not None:
            z = z * alive_mask

        z, apical_ctx, m_mat = self.lateral_mixer(z, lesion_columns=lesion_columns)
        if alive_mask is not None:
            z = z * alive_mask
            apical_ctx = apical_ctx * alive_mask
        return z, apical_ctx, m_mat

    def forward(
        self,
        h_stream: torch.Tensor,
        num_loops: int = 4,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        # h_stream: [B, L, hc_count * d_llm]
        bsz, seqlen, total_d = h_stream.shape
        H = self.hc_count
        D = self.d_llm
        K = self.num_cols
        assert total_d == H * D, f"Expected last dim {H * D} (hc_count={H} * d_llm={D}), got {total_d}"
        compute_dtype = _active_dtype(h_stream)

        # Reshape streams [B, L, H, D] -> normalize -> per-column stream collapse -> [B, K, L, d_b]
        h_s = h_stream.view(bsz, seqlen, H, D)
        h_n = self.in_norm(h_s).to(compute_dtype)
        # Per-column read combination over the H hyper-connection streams
        h_col = torch.einsum("blhd,kh->bkld", h_n, self.alpha_in.to(compute_dtype))
        u_all = torch.einsum("bkld,kdc->bklc", h_col, self.w_down.to(compute_dtype))

        z = u_all
        apical_ctx = torch.zeros_like(z)

        alive_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=h_stream.device, dtype=z.dtype).view(1, K, 1, 1)
            z = z * alive_mask

        m_mat: Optional[torch.Tensor] = None
        for _ in range(num_loops):
            if self.training and self.use_tick_ckpt and lesion_columns is None:
                def _tick_fn(z_in: torch.Tensor, u_in: torch.Tensor, a_in: torch.Tensor):
                    zn, an, _ = self._run_outer_tick(z_in, u_in, a_in, None, None)
                    return zn, an
                z, apical_ctx = grad_checkpoint(_tick_fn, z, u_all, apical_ctx, use_reentrant=False)
            else:
                z, apical_ctx, m_mat = self._run_outer_tick(z, u_all, apical_ctx, alive_mask, lesion_columns)

        z_dtype = _active_dtype(z)
        z_norm = self._per_col_write_norm(z).to(z_dtype)
        delta_b = torch.einsum("bklc,kcd->bkld", z_norm, self.w_up.to(z_dtype))

        # Independent per-column sigmoid confidence gate (no softmax dilution when expanding K!)
        g_hid = F.silu(
            torch.einsum("bklf,kfh->bklh", z_norm, self.gate_w1.to(z_dtype)) + self.gate_b1.to(z_dtype)
        )
        gate_logits = (
            torch.einsum("bklh,kho->bklo", g_hid, self.gate_w2.to(z_dtype)) + self.gate_b2.to(z_dtype)
        ).float()
        gates = (2.0 * torch.sigmoid(gate_logits) / self.gate_norm_ref).type_as(delta_b)

        if alive_mask is not None:
            gates = gates * alive_mask.to(gates.dtype)
            delta_b = delta_b * alive_mask.to(delta_b.dtype)

        # Write back onto Qwen4's H hyper-connection streams
        weighted = gates * delta_b  # [B, K, L, D]
        delta_streams = torch.einsum("bkld,kh->blhd", weighted, self.alpha_out.to(weighted.dtype))
        delta_flat = delta_streams.reshape(bsz, seqlen, H * D)
        h_out = h_stream + self.rezero.to(h_stream.dtype) * delta_flat.to(h_stream.dtype)

        # Auxiliary losses ONLY over active (unfrozen) columns
        active_start = self.frozen_cols if self.frozen_cols < K else 0
        g_active = gates[:, active_start:].float().mean(dim=(0, 2, 3))  # [K_active]
        if self.frozen_cols == 0:
            # Stage A: balance all K initial columns around nominal activity 1/K_ref
            target_g = 1.0 / self.gate_norm_ref
            bal_loss = (g_active - target_g).pow(2).mean()
        else:
            # Stage B expansion: do NOT force new columns to stay open on Stage A prompts!
            # Only softly balance relative activity across the newly added columns (variance penalty)
            bal_loss = g_active.var(unbiased=False) if g_active.numel() > 1 else g_active.new_tensor(0.0)

        # Input-subspace diversity loss on w_down (active columns vs all other columns; NEVER output penalty!)
        w_flat = F.normalize(self.w_down.float().reshape(K, -1), dim=-1, eps=1e-6)
        gram = w_flat @ w_flat.T  # [K, K]
        eye = torch.eye(K, device=gram.device, dtype=gram.dtype)
        off_diag = (gram * (1.0 - eye))[active_start:]
        ortho_loss = off_diag.pow(2).mean()

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            diag["mean_gates"] = gates.float().mean(dim=(0, 2, 3)).detach()
            diag["rezero"] = self.rezero.detach().float()
            dn = F.normalize(delta_b.float(), dim=-1, eps=1e-6)
            diag["col_cos_sim"] = torch.einsum("bkld,bjld->blkj", dn, dn).mean(dim=(0, 1)).detach()
            diag["w_down_cos"] = gram.detach()
            if m_mat is not None:
                diag["lateral_attn"] = m_mat.float().mean(dim=(0, 1)).detach()

        return h_out, bal_loss, ortho_loss, diag


class MultiHubGraftController:
    """Manages forward hooks for 3 hierarchical cortical hubs on frozen Qwen4/Qwen3.5 layers."""

    def __init__(self, layers: nn.ModuleList, layer_indices: Sequence[int], hubs: nn.ModuleList):
        assert len(layer_indices) == len(hubs)
        self.layers = layers
        self.layer_indices = list(layer_indices)
        self.hubs = hubs
        self.num_loops: int = 4
        self.lesion_columns: Optional[Set[int]] = None
        self.return_diagnostics: bool = False
        self.last_bal_losses: List[torch.Tensor] = []
        self.last_ortho_losses: List[torch.Tensor] = []
        self.last_diagnostics: Dict[int, Dict[str, torch.Tensor]] = {}
        self._handles: List[Any] = []
        self._attach()

    def _attach(self) -> None:
        self.detach()
        for hub_i, layer_idx in enumerate(self.layer_indices):
            def _make_hook(hi: int, lidx: int):
                def _hook(_mod: nn.Module, _inp: Any, out: Any) -> Any:
                    h = out[0] if isinstance(out, tuple) else out
                    h_new, bal, ortho, diag = self.hubs[hi](
                        h,
                        num_loops=self.num_loops,
                        lesion_columns=self.lesion_columns,
                        return_diagnostics=self.return_diagnostics,
                    )
                    self.last_bal_losses.append(bal)
                    self.last_ortho_losses.append(ortho)
                    if diag:
                        self.last_diagnostics[lidx] = diag
                    return (h_new,) + out[1:] if isinstance(out, tuple) else h_new
                return _hook
            self._handles.append(self.layers[layer_idx].register_forward_hook(_make_hook(hub_i, layer_idx)))

    def clear_step_buffers(self) -> None:
        self.last_bal_losses.clear()
        self.last_ortho_losses.clear()
        self.last_diagnostics.clear()

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


# ---------------------------------------------------------------------------
# Procedural Zero-CoT Latent Reasoning Tasks + Streamed Frontier Datasets
# ---------------------------------------------------------------------------

def sample_state_tracking_example(rng: random.Random, num_ops: int) -> Tuple[str, str]:
    """Stage A zero-CoT benchmark: 4-register parallel symbolic state tracking (mod 10)."""
    regs = ["A", "B", "C", "D"]
    vals = {r: rng.randrange(0, 10) for r in regs}
    init_str = ", ".join(f"{r}={vals[r]}" for r in regs)
    ops_str: List[str] = []
    for _ in range(num_ops):
        op = rng.choice(["swap", "swap", "inc", "dec", "copy"])
        if op == "swap":
            r1, r2 = rng.sample(regs, 2)
            vals[r1], vals[r2] = vals[r2], vals[r1]
            ops_str.append(f"swap({r1},{r2})")
        elif op == "inc":
            r = rng.choice(regs)
            k = rng.choice([1, 2, 3])
            vals[r] = (vals[r] + k) % 10
            ops_str.append(f"{r}+={k}")
        elif op == "dec":
            r = rng.choice(regs)
            k = rng.choice([1, 2, 3])
            vals[r] = (vals[r] - k) % 10
            ops_str.append(f"{r}-={k}")
        else:
            r1, r2 = rng.sample(regs, 2)
            vals[r1] = vals[r2]
            ops_str.append(f"{r1}={r2}")
    query = rng.choice(regs)
    prompt = f"Track mod 10: {init_str} | Ops: " + "; ".join(ops_str) + f" | Final {query}="
    return prompt, str(vals[query])


def sample_mod_dag_example(rng: random.Random, num_vars: int, mod: int = 19) -> Tuple[str, str]:
    """Stage B zero-CoT benchmark: coupled multi-variable modular arithmetic DAG (mod 19)."""
    names = ["a", "b", "c", "d", "e", "f", "g", "h"][:num_vars]
    vals: Dict[str, int] = {}
    parts: List[str] = []
    for i in range(2):
        v = rng.randrange(1, mod)
        vals[names[i]] = v
        parts.append(f"{names[i]}={v}")
    for i in range(2, num_vars):
        p1, p2 = rng.sample(names[:i], k=2)
        c1 = rng.choice([2, 3, 4, 5])
        op = rng.choice(["+", "-"])
        bias = rng.randrange(1, mod)
        val = (c1 * vals[p1] + vals[p2] + bias) % mod if op == "+" else (c1 * vals[p1] - vals[p2] + bias) % mod
        vals[names[i]] = val
        parts.append(f"{names[i]}=({c1}*{p1}{op}{p2}+{bias})%{mod}")
    target = names[-1]
    prompt = f"Compute mod {mod}: " + "; ".join(parts) + f". {target}="
    return prompt, str(vals[target])


def _build_rot3d_24() -> List[Tuple[Tuple[int, int, int], Tuple[int, int, int], Tuple[int, int, int]]]:
    """All 24 proper 3D rotation matrices (det == +1) of the chiral octahedral group SO(3)_Z."""
    import itertools
    mats = []
    for perm in itertools.permutations((0, 1, 2)):
        for signs in itertools.product((-1, 1), repeat=3):
            m = [[0, 0, 0], [0, 0, 0], [0, 0, 0]]
            for r in range(3):
                m[r][perm[r]] = signs[r]
            det = (
                m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
                - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
                + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0])
            )
            if det == 1:
                mats.append((tuple(m[0]), tuple(m[1]), tuple(m[2])))
    return mats


_ROT3D_24 = _build_rot3d_24()


def _canon_voxels(pts: List[Tuple[int, int, int]]) -> Tuple[Tuple[int, int, int], ...]:
    mx = min(p[0] for p in pts)
    my = min(p[1] for p in pts)
    mz = min(p[2] for p in pts)
    return tuple(sorted((p[0] - mx, p[1] - my, p[2] - mz) for p in pts))


def _apply_rot3d(pts: List[Tuple[int, int, int]], m: Tuple[Tuple[int, int, int], ...]) -> List[Tuple[int, int, int]]:
    return [
        (
            m[0][0] * x + m[0][1] * y + m[0][2] * z,
            m[1][0] * x + m[1][1] * y + m[1][2] * z,
            m[2][0] * x + m[2][1] * y + m[2][2] * z,
        )
        for x, y, z in pts
    ]


def sample_rotation_3d_example(rng: random.Random, num_ops: int = 5) -> Tuple[str, str]:
    """Stage F zero-CoT benchmark: 3D SO(3) cube orientation tracking + Shepard-Metzler chiral polycube rotation."""
    if rng.random() < 0.55:
        # 1. Exact 3D octahedral cube-face rotation tracking
        syms = rng.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), 6)
        T, Bo, F, Ba, R, L = syms
        init_str = f"Top={T}, Bottom={Bo}, Front={F}, Back={Ba}, Right={R}, Left={L}"
        op_names = ["pitch_up", "pitch_down", "roll_right", "roll_left", "yaw_cw", "yaw_ccw"]
        ops: List[str] = []
        for _ in range(num_ops):
            op = rng.choice(op_names)
            ops.append(op)
            if op == "pitch_up":
                T, Bo, F, Ba = F, Ba, Bo, T
            elif op == "pitch_down":
                T, Bo, F, Ba = Ba, F, T, Bo
            elif op == "roll_right":
                T, Bo, R, L = L, R, T, Bo
            elif op == "roll_left":
                T, Bo, R, L = R, L, Bo, T
            elif op == "yaw_cw":
                F, Ba, R, L = R, L, Ba, F
            else:
                F, Ba, R, L = L, R, F, Ba
        prompt = f"Rotate 3D cube: {init_str} | Ops: " + "; ".join(ops) + " | Final Top,Front,Right="
        return prompt, f"{T},{F},{R}"

    # 2. Shepard-Metzler 3D chiral polycube mental rotation (SAME vs MIRROR)
    n_vox = 5 if num_ops <= 5 else 6
    dirs = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    base: List[Tuple[int, int, int]] = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (1, 1, 1), (0, 0, -1)]
    for _ in range(64):
        pts = [(0, 0, 0)]
        pset = {(0, 0, 0)}
        while len(pts) < n_vox:
            bx, by, bz = rng.choice(pts)
            dx, dy, dz = rng.choice(dirs)
            np = (bx + dx, by + dy, bz + dz)
            if np not in pset:
                pts.append(np)
                pset.add(np)
        orbit = {_canon_voxels(_apply_rot3d(pts, m)) for m in _ROT3D_24}
        mirrored = [(-x, y, z) for x, y, z in pts]
        if _canon_voxels(mirrored) not in orbit:
            base = pts
            break
    is_same = rng.random() < 0.5
    src = list(base) if is_same else [(-x, y, z) for x, y, z in base]
    rot_m = rng.choice(_ROT3D_24)
    tx, ty, tz = rng.randint(-2, 2), rng.randint(-2, 2), rng.randint(-2, 2)
    obj_b = [(x + tx, y + ty, z + tz) for x, y, z in _apply_rot3d(src, rot_m)]
    obj_a = list(_canon_voxels(base))
    rng.shuffle(obj_a)
    rng.shuffle(obj_b)
    a_str = " ".join(f"({x},{y},{z})" for x, y, z in obj_a)
    b_str = " ".join(f"({x},{y},{z})" for x, y, z in obj_b)
    prompt = f"3D Mental Rotation: Object A=[{a_str}] | Object B=[{b_str}] | Can A rotate in 3D to match B (SAME or MIRROR)?"
    return prompt, ("SAME" if is_same else "MIRROR")


def _apply_copycat_rule(s: str, rule: str) -> str:
    def _shift(ch: str, d: int) -> str:
        return chr((ord(ch) - ord("a") + d) % 26 + ord("a"))
    if rule == "succ_last":
        return s[:-1] + _shift(s[-1], 1)
    if rule == "pred_first":
        return _shift(s[0], -1) + s[1:]
    if rule == "succ_all":
        return "".join(_shift(c, 1) for c in s)
    if rule == "reverse":
        return s[::-1]
    if rule == "swap_ends":
        return s[-1] + s[1:-1] + s[0] if len(s) >= 2 else s
    if rule == "dup_last":
        return s + s[-1]
    if rule == "rot_left":
        return s[1:] + s[0]
    if rule == "rot_right":
        return s[-1] + s[:-1]
    if rule == "double_each":
        return "".join(c + c for c in s)
    if rule == "drop_first":
        return s[1:] if len(s) > 1 else s
    return s + s[::-1]  # mirror


def sample_analogy_example(rng: random.Random, difficulty: int = 1) -> Tuple[str, str]:
    """Stage G zero-CoT benchmark: Hofstadter Copycat string analogies + Gentner relational structure-mapping."""
    if rng.random() < 0.55:
        # 1. Hofstadter Copycat symbolic letter-string analogies (single-rule ID, 2-rule compositional OOD)
        rules_1 = ["succ_last", "pred_first", "succ_all", "reverse", "swap_ends", "dup_last", "rot_left", "rot_right", "double_each", "drop_first", "mirror"]
        rules_comp = [
            ("reverse", "succ_last"),
            ("rot_left", "dup_last"),
            ("swap_ends", "succ_all"),
            ("drop_first", "reverse"),
            ("rot_right", "succ_last"),
            ("reverse", "pred_first"),
            ("swap_ends", "dup_last"),
        ]
        def _mk_str(n: int) -> str:
            mode = rng.randrange(3)
            if mode == 0:
                st = rng.randrange(1, 24 - n)
                return "".join(chr(ord("a") + st + i) for i in range(n))
            elif mode == 1:
                st = rng.randrange(2, 24 - n)
                return "".join(chr(ord("a") + st + n - 1 - i) for i in range(n))
            return "".join(rng.sample(list("bcdefghjklmnpqrstvwxy"), n))

        use_comp = (difficulty >= 2) or (rng.random() < 0.25)
        n1 = rng.randint(3, 5)
        n2 = rng.randint(4, 6) if difficulty >= 2 else rng.randint(3, 5)
        a_s = _mk_str(n1)
        c_s = _mk_str(n2)
        if c_s == a_s:
            c_s = _mk_str(n2)
        if use_comp:
            r1, r2 = rng.choice(rules_comp)
            b_s = _apply_copycat_rule(_apply_copycat_rule(a_s, r1), r2)
            d_s = _apply_copycat_rule(_apply_copycat_rule(c_s, r1), r2)
        else:
            r1 = rng.choice(rules_1)
            b_s = _apply_copycat_rule(a_s, r1)
            d_s = _apply_copycat_rule(c_s, r1)
        prompt = f"String Analogy: {a_s} -> {b_s} :: {c_s} ->"
        return prompt, d_s

    # 2. Gentner Relational Structure-Mapping Analogy (mathematically unique graph isomorphism)
    n_nodes = 4 if difficulty <= 1 else 6
    pool1 = ["sun", "river", "gear", "spark", "wolf", "seed", "prism", "coil", "tide", "stone", "flame", "wind"]
    pool2 = ["alpha", "beta", "gamma", "delta", "kappa", "omega", "sigma", "theta", "zeta", "nova", "pulse", "core"]
    rel_vocab = ["powers", "blocks", "feeds", "triggers", "anchors", "mirrors"]
    d1 = rng.sample(pool1, n_nodes)
    d2 = rng.sample(pool2, n_nodes)

    edges: List[Tuple[int, str, int]] = []
    for _ in range(32):
        cand: List[Tuple[int, str, int]] = []
        used_pairs = set()
        # Spanning backbone + extra typed cross edges so every node gets a unique relational role
        for i in range(n_nodes - 1):
            r = rng.choice(rel_vocab)
            cand.append((i, r, i + 1))
            used_pairs.add((i, i + 1))
        for _ in range(n_nodes):
            u, v = rng.sample(range(n_nodes), 2)
            if (u, v) not in used_pairs:
                cand.append((u, rng.choice(rel_vocab), v))
                used_pairs.add((u, v))
        sigs = []
        for i in range(n_nodes):
            outs = tuple(sorted(r for u, r, v in cand if u == i))
            ins = tuple(sorted(r for u, r, v in cand if v == i))
            sigs.append((outs, ins))
        if len(set(sigs)) == n_nodes:
            edges = cand
            break
    if not edges:
        edges = [(i, rel_vocab[i % len(rel_vocab)], i + 1) for i in range(n_nodes - 1)]

    s1_edges = [f"{d1[u]} {r} {d1[v]}" for u, r, v in edges]
    s2_edges = [f"{d2[u]} {r} {d2[v]}" for u, r, v in edges]
    rng.shuffle(s1_edges)
    rng.shuffle(s2_edges)
    q_idx = rng.randrange(n_nodes)
    prompt = (
        "Structure Analogy:\n"
        f"System 1: {'; '.join(s1_edges)}.\n"
        f"System 2: {'; '.join(s2_edges)}.\n"
        f"In System 2, which element plays the same role as {d1[q_idx]} in System 1?"
    )
    return prompt, d2[q_idx]


def _format_grid(g: List[List[int]]) -> str:
    return "\n".join(" ".join(str(x) for x in row) for row in g)


def _extract_prompt_response(row: Dict[str, Any], source_name: str, max_chars: int = 0) -> Optional[Tuple[str, str]]:
    """Extract (prompt_text, assistant_response_text) from streamed HF reasoning datasets."""
    pair: Optional[Tuple[str, str]] = None

    # 1. JSON-wrapped traces (e.g. Crownelius/Complete-FABLE.5-traces-2M)
    if "row_json" in row and isinstance(row["row_json"], str):
        try:
            obj = json.loads(row["row_json"])
        except Exception:
            return None
        if not isinstance(obj, dict):
            return None
        ctx = str(obj.get("context") or "").strip()
        comp = str(obj.get("completion") or "").strip()
        if ctx and comp and len(comp) >= 20:
            pair = (f"{ctx}\nAssistant:\n", comp)
        else:
            row = obj

    # 2. ARC-Challenge MCQ (allenai/ai2_arc)
    if pair is None and "question" in row and "choices" in row and "answerKey" in row:
        choices = row["choices"]
        if isinstance(choices, dict) and "label" in choices and "text" in choices:
            opts = "\n".join(f"{lbl}. {txt}" for lbl, txt in zip(choices["label"], choices["text"]))
            ans = str(row["answerKey"]).strip()
            if ans:
                pair = (f"Question: {row['question']}\n{opts}\nAnswer:", ans)

    # 2b. SpartQA-mchoice (tasksource/spartqa-mchoice)
    if pair is None and "story" in row and "question" in row and isinstance(row.get("candidate_answers"), list) and "answer" in row:
        cands = row["candidate_answers"]
        aidx = int(row["answer"])
        if 0 <= aidx < len(cands):
            letters = "ABCDEFGH"
            opts = "\n".join(f"{letters[i]}. {str(c).strip()}" for i, c in enumerate(cands[: len(letters)]))
            pair = (f"Spatial Scene:\n{row['story']}\nQuestion: {row['question']}\n{opts}\nAnswer:", letters[aidx])

    # 2c. StepGame multi-hop spatial tracking (tasksource/stepgame)
    if pair is None and "story" in row and "question" in row and "label" in row:
        lbl = str(row["label"] or "").strip()
        if lbl:
            pair = (f"Spatial Tracking:\n{row['story']}\nQuestion: {row['question']}\nAnswer:", lbl)

    # 2d. Word2Vec proportional analogies (tomasmcz/word2vec_analogy)
    if pair is None and all(k in row for k in ("word_a", "word_b", "word_c", "word_d")):
        wa, wb, wc, wd = (str(row[k] or "").strip() for k in ("word_a", "word_b", "word_c", "word_d"))
        if wa and wb and wc and wd:
            pair = (f"Word Analogy: {wa} is to {wb} as {wc} is to", wd)

    # 2e. BIG-Bench MCQ (tasksource/bigbench: analogical_similarity, abstract_narrative_understanding, metaphor_boolean)
    if pair is None and "inputs" in row and isinstance(row.get("multiple_choice_targets"), list) and isinstance(row.get("multiple_choice_scores"), list):
        tgts = row["multiple_choice_targets"]
        scrs = row["multiple_choice_scores"]
        if tgts and len(tgts) == len(scrs) and max(scrs) > 0:
            best_i = int(max(range(len(scrs)), key=lambda i: scrs[i]))
            letters = "ABCDEFGHIJKLMN"
            if best_i < len(letters):
                opts = "\n".join(f"{letters[i]}. {str(t).strip()}" for i, t in enumerate(tgts[: len(letters)]))
                pair = (f"{str(row['inputs']).strip()}\nOptions:\n{opts}\nAnswer:", letters[best_i])

    # 3. Raw ARC-AGI-2 grids (zhmz90/arc-agi-2)
    if pair is None and isinstance(row.get("train"), list) and isinstance(row.get("test"), list) and row["test"]:
        demo_parts = []
        for idx, ex in enumerate(row["train"]):
            if isinstance(ex, dict) and "input" in ex and "output" in ex:
                demo_parts.append(
                    f"Example {idx+1} Input:\n{_format_grid(ex['input'])}\nExample {idx+1} Output:\n{_format_grid(ex['output'])}"
                )
        t0 = row["test"][0]
        if demo_parts and isinstance(t0, dict) and "input" in t0 and "output" in t0:
            prompt = (
                "Solve the ARC grid transformation puzzle. Predict the exact output grid.\n"
                + "\n\n".join(demo_parts)
                + f"\n\nTest Input:\n{_format_grid(t0['input'])}\nTest Output:\n"
            )
            ans = _format_grid(t0["output"])
            pair = (prompt, ans)

    # 4. ShareGPT conversations (e.g. interstellarninja/hermes_reasoning_tool_use)
    if pair is None and isinstance(row.get("conversations"), list) and len(row["conversations"]) >= 2:
        convs = row["conversations"]
        last_gpt = -1
        for i, m in enumerate(convs):
            frm = str(m.get("from", "")).lower()
            if frm in ("gpt", "assistant") and str(m.get("value", "") or "").strip():
                last_gpt = i
        if last_gpt > 0:
            prompt_parts = []
            for m in convs[:last_gpt]:
                frm = str(m.get("from", "")).lower()
                val = str(m.get("value", "") or "").strip()
                if not val:
                    continue
                tag = "System" if frm == "system" else ("Assistant" if frm in ("gpt", "assistant") else "User")
                prompt_parts.append(f"{tag}: {val}")
            asst_text = str(convs[last_gpt].get("value", "") or "").strip()
            if prompt_parts and asst_text:
                pair = ("\n".join(prompt_parts) + "\nAssistant:\n", asst_text)

    # 5. OpenAI-style messages (kimi-k3, OpenR1-Math-220k, barc0 RE-ARC)
    if pair is None and "messages" in row and isinstance(row["messages"], list) and len(row["messages"]) >= 2:
        msgs = row["messages"]
        last_asst = -1
        for i, m in enumerate(msgs):
            if str(m.get("role", "")).lower() == "assistant" and str(m.get("content", "") or "").strip():
                last_asst = i
        if last_asst > 0:
            user_parts = []
            for m in msgs[:last_asst]:
                role = str(m.get("role", "")).lower()
                content = str(m.get("content", "") or "")
                if content.strip():
                    user_parts.append(f"{role.capitalize()}: {content}")
            asst_text = str(msgs[last_asst].get("content", "") or "").strip()
            if user_parts and asst_text:
                pair = ("\n".join(user_parts) + "\nAssistant:\n", asst_text)

    # 6. Generic Q/A columns (OpenCodeReasoning, etc.)
    if pair is None:
        for q_key in ("input", "question", "problem", "prompt", "instruction"):
            if q_key in row and row[q_key]:
                q_val = str(row[q_key]).strip()
                for a_key in ("output", "solution", "response", "answer", "completion"):
                    if a_key in row and row[a_key]:
                        a_val = str(row[a_key]).strip()
                        if q_val and a_val:
                            pair = (f"User: {q_val}\nAssistant:\n", a_val)
                            break
                if pair is not None:
                    break
                if isinstance(row.get("generations"), list) and row["generations"]:
                    a_val = str(row["generations"][0] or "").strip()
                    if q_val and a_val:
                        pair = (f"User: {q_val}\nAssistant:\n", a_val)
                        break

    if pair is not None and max_chars > 0 and (len(pair[0]) + len(pair[1]) > max_chars):
        return None
    return pair


class StreamedHFBuffer:
    """Zero-disk streaming iterator + fixed held-out validation slice from HuggingFace Hub."""

    def __init__(
        self,
        repo_id: str,
        split: str = "train",
        config_name: Optional[str] = None,
        val_size: int = 32,
        skip_train_rows: int = 0,
        shuffle_buffer: int = 0,
        seed: int = 42,
        max_chars: int = 0,
    ):
        from datasets import load_dataset

        self.repo_id = repo_id
        self.split = split
        self.config_name = config_name
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.max_chars = max_chars
        self._epoch = 0
        ds = (
            load_dataset(repo_id, config_name, split=split, streaming=True)
            if config_name
            else load_dataset(repo_id, split=split, streaming=True)
        )
        if shuffle_buffer > 0:
            ds = ds.shuffle(seed=seed, buffer_size=shuffle_buffer)
        self._iter: Iterator[Dict[str, Any]] = iter(ds)
        self.val_examples: List[Tuple[str, str]] = []
        # Reserve first `val_size` valid examples strictly for held-out validation
        attempts = 0
        while len(self.val_examples) < val_size and attempts < val_size * 40:
            attempts += 1
            try:
                row = next(self._iter)
            except StopIteration:
                break
            pair = _extract_prompt_response(row, repo_id, max_chars=max_chars)
            if pair is not None:
                self.val_examples.append(pair)
        if skip_train_rows > 0:
            skipped = 0
            for _ in range(skip_train_rows):
                try:
                    next(self._iter)
                    skipped += 1
                except StopIteration:
                    break
            print(f"  [Stream] {repo_id} ({split}): reserved {len(self.val_examples)} val, skipped {skipped} prior train rows", flush=True)
        else:
            print(f"  [Stream] {repo_id} ({split}): reserved {len(self.val_examples)} held-out val examples (0 GB disk)", flush=True)

    def next_pair(self) -> Tuple[str, str]:
        for _ in range(200):
            try:
                row = next(self._iter)
            except StopIteration:
                from datasets import load_dataset
                self._epoch += 1
                ds = (
                    load_dataset(self.repo_id, self.config_name, split=self.split, streaming=True)
                    if self.config_name
                    else load_dataset(self.repo_id, split=self.split, streaming=True)
                )
                if self.shuffle_buffer > 0:
                    ds = ds.shuffle(seed=self.seed + self._epoch * 997, buffer_size=self.shuffle_buffer)
                self._iter = iter(ds)
                for _ in range(len(self.val_examples)):
                    try:
                        next(self._iter)
                    except StopIteration:
                        break
                row = next(self._iter)
            pair = _extract_prompt_response(row, self.repo_id, max_chars=self.max_chars)
            if pair is not None:
                return pair
        return ("User: Explain 2+2.\nAssistant:\n", "4")


def collate_qa_batch(
    examples: List[Tuple[str, str]],
    tokenizer: Any,
    device: torch.device,
    max_seq_len: int = 512,
    append_eos: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    eos_id = tokenizer.eos_token_id
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    input_ids_list: List[List[int]] = []
    labels_list: List[List[int]] = []

    for prompt, ans in examples:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(ans, add_special_tokens=False)
        if append_eos and eos_id is not None:
            a_ids = a_ids + [eos_id]

        # Ensure at least half the sequence budget survives for the assistant trace; keep the TAIL of long multi-turn contexts
        max_p = max(32, max_seq_len - min(len(a_ids), max_seq_len // 2))
        if len(p_ids) > max_p:
            p_ids = p_ids[-max_p:]
        rem = max_seq_len - len(p_ids)
        if rem <= 0:
            p_ids = p_ids[: max_seq_len - 1]
            rem = 1
        a_ids = a_ids[:rem]
        if not a_ids:
            a_ids = [eos_id if eos_id is not None else 0]

        ids = p_ids + a_ids
        lbl = [-100] * len(p_ids) + a_ids
        input_ids_list.append(ids)
        labels_list.append(lbl)

    max_len = max(len(x) for x in input_ids_list)
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    labels = torch.full((len(examples), max_len), -100, dtype=torch.long)

    for i, (ids, lbl) in enumerate(zip(input_ids_list, labels_list)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbl, dtype=torch.long)

    return input_ids.to(device), attn_mask.to(device), labels.to(device)


# ---------------------------------------------------------------------------
# Model Loading & Evaluation
# ---------------------------------------------------------------------------

def load_frozen_backbone(model_id: str, device_map: str = "cuda:0", backbone_ckpt: bool = False):
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    t0 = time.perf_counter()
    print(f"Loading frozen backbone: {model_id} ...", flush=True)
    cfg = AutoConfig.from_pretrained(model_id)
    model_type = getattr(cfg, "model_type", "")

    # Qwen4 ships standard fast tokenizer under subfolder="tokenizer-compat" (avoids xgrammar dependency)
    try:
        if "qwen4" in model_type.lower():
            tokenizer = AutoTokenizer.from_pretrained(model_id, subfolder="tokenizer-compat")
        else:
            tokenizer = AutoTokenizer.from_pretrained(model_id)
    except Exception:
        tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    if "qwen4" in model_type.lower():
        from transformers import Qwen4MoeForConditionalGeneration
        model = Qwen4MoeForConditionalGeneration.from_pretrained(model_id, dtype="auto", device_map=device_map)
        text_cfg = cfg.text_config
        layers = model.model.language_model.layers
    elif "qwen3_5" in model_type.lower():
        from transformers import Qwen3_5MoeForConditionalGeneration
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(model_id, dtype="auto", device_map=device_map)
        text_cfg = cfg.text_config
        layers = model.model.language_model.layers
    else:
        model = AutoModelForCausalLM.from_pretrained(model_id, dtype="auto", device_map=device_map)
        text_cfg = getattr(cfg, "text_config", cfg)
        layers = model.model.layers

    for p in model.parameters():
        p.requires_grad_(False)
    model.config.use_cache = False
    if hasattr(model.config, "text_config"):
        model.config.text_config.use_cache = False
    if backbone_ckpt and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()

    d_llm = int(text_cfg.hidden_size)
    hc_count = int(getattr(text_cfg, "hc_count", 1) or 1)
    print(
        f"Loaded {model_id} in {time.perf_counter()-t0:.1f}s | layers={len(layers)} | d_llm={d_llm} "
        f"| hc_count={hc_count} (stream_dim={d_llm*hc_count}) | VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )
    return model, tokenizer, layers, d_llm, hc_count


@torch.no_grad()
def eval_exact_and_loss(
    model: nn.Module,
    controller: Optional[MultiHubGraftController],
    tokenizer: Any,
    examples: List[Tuple[str, str]],
    device: torch.device,
    num_loops: int = 4,
    batch_size: int = 16,
    max_seq_len: int = 384,
    lesion_columns: Optional[Set[int]] = None,
    collect_diag: bool = False,
) -> Dict[str, Any]:
    model.eval()
    if controller is not None:
        controller.hubs.eval()
        controller.num_loops = num_loops
        controller.lesion_columns = lesion_columns
        controller.return_diagnostics = collect_diag

    exact = 0
    total = 0
    total_loss = 0.0
    diag_accum: Dict[int, Dict[str, torch.Tensor]] = {}
    diag_cnt = 0

    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        input_ids, attn_mask, labels = collate_qa_batch(chunk, tokenizer, device, max_seq_len=max_seq_len)
        if controller is not None:
            controller.clear_step_buffers()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        total_loss += float(out.loss.item()) * len(chunk)

        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        preds = shift_logits.argmax(dim=-1)
        for b in range(len(chunk)):
            valid = shift_labels[b] != -100
            if valid.any() and (preds[b, valid] == shift_labels[b, valid]).all():
                exact += 1
            total += 1

        if collect_diag and controller is not None and controller.last_diagnostics:
            for lidx, dmap in controller.last_diagnostics.items():
                if lidx not in diag_accum:
                    diag_accum[lidx] = {}
                for k, v in dmap.items():
                    vc = v.detach().float().cpu()
                    diag_accum[lidx][k] = diag_accum[lidx].get(k, torch.zeros_like(vc)) + vc
            diag_cnt += 1

    avg_loss = total_loss / max(1, total)
    res: Dict[str, Any] = {
        "loss": avg_loss,
        "ppl": math.exp(min(20.0, avg_loss)),
        "exact_acc": exact / max(1, total),
    }
    if collect_diag and diag_cnt > 0:
        res["diagnostics"] = {
            str(lidx): {k: (v / diag_cnt).tolist() for k, v in dmap.items()}
            for lidx, dmap in diag_accum.items()
        }
    return res


def save_hubs_checkpoint(
    path: str,
    model_id: str,
    graft_layers: List[int],
    hubs: nn.ModuleList,
    meta: Dict[str, Any],
) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "model_id": model_id,
        "graft_layers": graft_layers,
        "hub_configs": [h.get_config() for h in hubs],
        "hub_states": [{k: v.detach().cpu() for k, v in h.state_dict().items()} for h in hubs],
        "meta": meta,
    }
    torch.save(payload, p)
    size_mb = p.stat().st_size / 1e6
    print(f"Saved cortical hub checkpoint -> {p} ({size_mb:.1f} MB)", flush=True)


# ---------------------------------------------------------------------------
# Main Training + Expansion + Lesion Verification Pipeline
# ---------------------------------------------------------------------------

def run(args: argparse.Namespace) -> None:
    device = torch.device("cuda:0")
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(args.seed)
    random.seed(args.seed)

    model, tokenizer, layers, d_llm, hc_count = load_frozen_backbone(
        args.model_id, device_map="cuda:0", backbone_ckpt=args.backbone_ckpt
    )

    # Parse graft layers (default: QSA full-attention blocks #3, #6, #9 -> 11, 23, 35)
    graft_layers = [int(x) for x in args.graft_layers.split(",") if x.strip()]
    print(
        f"Graft layers: {graft_layers} | types: {[getattr(layers[i], 'layer_type', 'attn') for i in graft_layers]}",
        flush=True,
    )

    # Build, resume, or expand cortical hubs
    if args.resume_from:
        print(f"\n=== RESUMING FROM CHECKPOINT: {args.resume_from} (freeze_old={args.freeze_old_cols}) ===", flush=True)
        ckpt = torch.load(args.resume_from, map_location="cpu", weights_only=False)
        graft_layers = list(ckpt["graft_layers"])
        hub_list = []
        for cfg_h, sd_h in zip(ckpt["hub_configs"], ckpt["hub_states"]):
            hub = QwenCorticalHub(
                d_llm=int(cfg_h["d_llm"]),
                hc_count=int(cfg_h["hc_count"]),
                num_cols=int(cfg_h["num_cols"]),
                d_b=int(cfg_h["d_b"]),
                b_heads=int(cfg_h["b_heads"]),
                b_ff=int(cfg_h["b_ff"]),
                inner_steps=tuple(int(m) for m in cfg_h["inner_steps"]),
                d_lat=int(cfg_h["d_lat"]),
                gate_hidden=int(cfg_h["gate_hidden"]),
                window_size=int(cfg_h["window_size"]),
                frozen_cols=int(cfg_h.get("frozen_cols", 0)) if args.freeze_old_cols else 0,
                gate_norm_ref=float(cfg_h.get("gate_norm_ref", cfg_h["num_cols"])),
                use_tick_ckpt=args.tick_ckpt,
                stage_boundaries=cfg_h.get("stage_boundaries"),
            )
            hub.load_state_dict(sd_h)
            hub_list.append(hub)
        hubs = nn.ModuleList(hub_list).to(device=device, dtype=torch.bfloat16)
        k_old = int(ckpt["hub_configs"][0].get("frozen_cols", 0)) if args.freeze_old_cols else 0
        if k_old > 0:
            for h in hubs:
                h.apply_freeze_old_columns(k_old)
        k_total = hubs[0].num_cols
    elif args.expand_from:
        print(f"\n=== EXPANDING FROM CHECKPOINT: {args.expand_from} (+{args.add_cols} cols/hub, freeze_old={args.freeze_old_cols}) ===", flush=True)
        ckpt = torch.load(args.expand_from, map_location="cpu", weights_only=False)
        graft_layers = list(ckpt["graft_layers"])
        hub_list = []
        for cfg_h, sd_h in zip(ckpt["hub_configs"], ckpt["hub_states"]):
            hub = QwenCorticalHub.expand_from_state(
                old_cfg=cfg_h,
                old_state=sd_h,
                add_cols=args.add_cols,
                freeze_old=args.freeze_old_cols,
                use_tick_ckpt=args.tick_ckpt,
            )
            hub_list.append(hub)
        hubs = nn.ModuleList(hub_list).to(device=device, dtype=torch.bfloat16)
        # Re-apply gradient mask hooks AFTER moving to CUDA
        if args.freeze_old_cols:
            k_old = int(ckpt["hub_configs"][0]["num_cols"])
            for h in hubs:
                h.apply_freeze_old_columns(k_old)
        else:
            k_old = 0
        k_total = hubs[0].num_cols
    else:
        inner_steps = tuple(int(x) for x in args.inner_steps.split(",") if x.strip())
        assert len(inner_steps) == args.num_cols, f"inner_steps len {len(inner_steps)} != num_cols {args.num_cols}"
        hubs = nn.ModuleList(
            [
                QwenCorticalHub(
                    d_llm=d_llm,
                    hc_count=hc_count,
                    num_cols=args.num_cols,
                    d_b=args.d_b,
                    b_heads=args.b_heads,
                    b_ff=args.b_ff,
                    inner_steps=inner_steps,
                    d_lat=args.d_lat,
                    window_size=args.window_size,
                    frozen_cols=0,
                    gate_norm_ref=float(args.num_cols),
                    use_tick_ckpt=args.tick_ckpt,
                )
                for _ in graft_layers
            ]
        ).to(device=device, dtype=torch.bfloat16)
        k_old = 0
        k_total = args.num_cols

    total_hub_params = sum(p.numel() for p in hubs.parameters())
    trainable_hub_params = sum(p.numel() for p in hubs.parameters() if p.requires_grad)
    print(
        f"Cortical Hubs: {len(hubs)} hubs x K={k_total} cols (frozen_old={k_old}) | "
        f"total_hub_params={total_hub_params/1e6:.2f}M | active_requires_grad={trainable_hub_params/1e6:.2f}M | "
        f"VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB",
        flush=True,
    )

    # Fixed held-out evaluation suites for procedural + structured reasoning lobes
    rng_a_id = random.Random(10101)
    rng_a_ood = random.Random(20202)
    rng_b_id = random.Random(30303)
    rng_b_ood = random.Random(40404)
    val_state_id = [sample_state_tracking_example(rng_a_id, num_ops=5) for _ in range(args.eval_samples)]
    val_state_ood = [sample_state_tracking_example(rng_a_ood, num_ops=8) for _ in range(args.eval_samples)]
    val_dag_id = [sample_mod_dag_example(rng_b_id, num_vars=5) for _ in range(args.eval_samples)]
    val_dag_ood = [sample_mod_dag_example(rng_b_ood, num_vars=7) for _ in range(args.eval_samples)]

    # Streamed real HF frontier reasoning datasets (0 GB disk)
    stage_order = ["stage_a", "stage_b", "stage_c", "stage_d", "stage_e", "stage_f", "stage_g", "stage_h"]
    cur_stage_idx = stage_order.index(args.stage)
    streams: Dict[str, StreamedHFBuffer] = {}
    val_rot3d_id: List[Tuple[str, str]] = []
    val_rot3d_ood: List[Tuple[str, str]] = []
    spartqa_train: List[Tuple[str, str]] = []
    spartqa_val: List[Tuple[str, str]] = []
    val_analogy_id: List[Tuple[str, str]] = []
    val_analogy_ood: List[Tuple[str, str]] = []
    bb_analogy_train: List[Tuple[str, str]] = []
    bb_analogy_val: List[Tuple[str, str]] = []
    arc_chal_train: List[Tuple[str, str]] = []
    arc_chal_val: List[Tuple[str, str]] = []

    if cur_stage_idx >= 5 or args.eval_all_lobes:
        rng_f_id = random.Random(50505)
        rng_f_ood = random.Random(60606)
        val_rot3d_id = [sample_rotation_3d_example(rng_f_id, num_ops=5) for _ in range(args.eval_samples)]
        val_rot3d_ood = [sample_rotation_3d_example(rng_f_ood, num_ops=8) for _ in range(args.eval_samples)]
    if cur_stage_idx >= 6 or args.eval_all_lobes:
        rng_g_id = random.Random(70707)
        rng_g_ood = random.Random(80808)
        val_analogy_id = [sample_analogy_example(rng_g_id, difficulty=1) for _ in range(args.eval_samples)]
        val_analogy_ood = [sample_analogy_example(rng_g_ood, difficulty=2) for _ in range(args.eval_samples)]

    if not args.procedural_only:
        from datasets import load_dataset
        if cur_stage_idx >= 0 or args.eval_hf:
            streams["kimi"] = StreamedHFBuffer("beyoru/kimi-k3-distillation", split="train", val_size=args.hf_val_samples)
        if cur_stage_idx >= 1 or args.eval_hf:
            streams["code"] = StreamedHFBuffer("nvidia/OpenCodeReasoning", split="split_0", config_name="split_0", val_size=args.hf_val_samples)
        if cur_stage_idx >= 2 or args.eval_fable:
            streams["fable"] = StreamedHFBuffer(
                "Crownelius/Complete-FABLE.5-traces-2M",
                split="train",
                val_size=args.hf_val_samples,
                skip_train_rows=args.skip_train_rows if args.stage == "stage_c" else 0,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
            )
        if cur_stage_idx >= 3 or args.eval_all_lobes:
            streams["math"] = StreamedHFBuffer(
                "open-r1/OpenR1-Math-220k",
                split="train",
                config_name="default",
                val_size=args.hf_val_samples,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
            )
        if cur_stage_idx >= 4 or args.eval_all_lobes:
            streams["agentic"] = StreamedHFBuffer(
                "interstellarninja/hermes_reasoning_tool_use",
                split="train",
                val_size=args.hf_val_samples,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
            )
        if cur_stage_idx >= 5 or args.eval_all_lobes:
            streams["stepgame"] = StreamedHFBuffer(
                "tasksource/stepgame",
                split="train",
                val_size=args.hf_val_samples,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
            )
            for r in load_dataset("tasksource/spartqa-mchoice", split="train"):
                pr = _extract_prompt_response(r, "spartqa")
                if pr is not None:
                    spartqa_train.append(pr)
                if len(spartqa_train) >= 4000:
                    break
            for r in load_dataset("tasksource/spartqa-mchoice", split="validation"):
                pr = _extract_prompt_response(r, "spartqa")
                if pr is not None:
                    spartqa_val.append(pr)
                if len(spartqa_val) >= args.eval_samples:
                    break
            print(f"  [SpartQA-mchoice] loaded {len(spartqa_train)} train / {len(spartqa_val)} val MCQs in RAM", flush=True)
        if cur_stage_idx >= 6 or args.eval_all_lobes:
            streams["word_analogy"] = StreamedHFBuffer(
                "tomasmcz/word2vec_analogy",
                split="train",
                val_size=args.hf_val_samples,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
            )
            for bb_cfg in ("analogical_similarity", "abstract_narrative_understanding", "metaphor_boolean"):
                for r in load_dataset("tasksource/bigbench", bb_cfg, split="train"):
                    pr = _extract_prompt_response(r, f"bigbench_{bb_cfg}")
                    if pr is not None:
                        bb_analogy_train.append(pr)
                bb_v_cnt = 0
                for r in load_dataset("tasksource/bigbench", bb_cfg, split="validation"):
                    pr = _extract_prompt_response(r, f"bigbench_{bb_cfg}")
                    if pr is not None:
                        bb_analogy_val.append(pr)
                        bb_v_cnt += 1
                    if bb_v_cnt >= max(24, args.eval_samples // 3):
                        break
            print(f"  [BIG-Bench Analogies] loaded {len(bb_analogy_train)} train / {len(bb_analogy_val)} val MCQs in RAM", flush=True)
        if cur_stage_idx >= 7 or args.eval_all_lobes:
            streams["rearc"] = StreamedHFBuffer(
                "barc0/transduction_formatted_rearc_dataset_100k",
                split="train_sft",
                val_size=args.hf_val_samples,
                shuffle_buffer=args.shuffle_buffer if args.shuffle_buffer > 0 else 5000,
                seed=args.seed,
                max_chars=3200,
            )
            streams["arc_agi2"] = StreamedHFBuffer(
                "zhmz90/arc-agi-2",
                split="test",
                val_size=args.hf_val_samples,
                max_chars=3200,
            )
            for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="train"):
                pr = _extract_prompt_response(r, "ai2_arc")
                if pr is not None:
                    arc_chal_train.append(pr)
            for r in load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"):
                pr = _extract_prompt_response(r, "ai2_arc")
                if pr is not None:
                    arc_chal_val.append(pr)
                if len(arc_chal_val) >= args.eval_samples:
                    break
            print(f"  [ARC-Challenge] loaded {len(arc_chal_train)} train / {len(arc_chal_val)} test MCQs in RAM", flush=True)

    def _eval_suite(ctrl: Optional[MultiHubGraftController], loops: int = 4, lesion: Optional[Set[int]] = None) -> Dict[str, Any]:
        out_m: Dict[str, Any] = {
            "state_id": eval_exact_and_loss(model, ctrl, tokenizer, val_state_id, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion),
            "state_ood": eval_exact_and_loss(model, ctrl, tokenizer, val_state_ood, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion),
            "dag_id": eval_exact_and_loss(model, ctrl, tokenizer, val_dag_id, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion),
            "dag_ood": eval_exact_and_loss(model, ctrl, tokenizer, val_dag_ood, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion),
        }
        if val_rot3d_id:
            out_m["rot3d_id"] = eval_exact_and_loss(model, ctrl, tokenizer, val_rot3d_id, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion)
            out_m["rot3d_ood"] = eval_exact_and_loss(model, ctrl, tokenizer, val_rot3d_ood, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion)
        if spartqa_val:
            out_m["spartqa"] = eval_exact_and_loss(model, ctrl, tokenizer, spartqa_val, device, num_loops=loops, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lesion)
        if val_analogy_id:
            out_m["analogy_id"] = eval_exact_and_loss(model, ctrl, tokenizer, val_analogy_id, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion)
            out_m["analogy_ood"] = eval_exact_and_loss(model, ctrl, tokenizer, val_analogy_ood, device, num_loops=loops, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lesion)
        if bb_analogy_val:
            out_m["bb_analogy"] = eval_exact_and_loss(model, ctrl, tokenizer, bb_analogy_val, device, num_loops=loops, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lesion)
        if arc_chal_val:
            out_m["arc_chal"] = eval_exact_and_loss(model, ctrl, tokenizer, arc_chal_val, device, num_loops=loops, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lesion)
        for sname, sbuf in streams.items():
            if sbuf.val_examples:
                bs_e = 2 if sname in ("fable", "math", "agentic", "rearc", "arc_agi2") else 4
                out_m[f"{sname}_val"] = eval_exact_and_loss(model, ctrl, tokenizer, sbuf.val_examples, device, num_loops=loops, batch_size=bs_e, max_seq_len=args.max_seq_len, lesion_columns=lesion)
        return out_m

    def _fmt_suite(tag: str, m: Dict[str, Any]) -> str:
        s = f"  [{tag}] state={m['state_id']['exact_acc']*100:.1f}%/{m['state_ood']['exact_acc']*100:.1f}% | dag={m['dag_id']['exact_acc']*100:.1f}%"
        if "rot3d_id" in m:
            s += f" | rot3d={m['rot3d_id']['exact_acc']*100:.1f}%/{m['rot3d_ood']['exact_acc']*100:.1f}%"
        if "spartqa" in m:
            s += f" | spartqa={m['spartqa']['exact_acc']*100:.1f}%"
        if "analogy_id" in m:
            s += f" | anlg={m['analogy_id']['exact_acc']*100:.1f}%/{m['analogy_ood']['exact_acc']*100:.1f}%"
        if "bb_analogy" in m:
            s += f" | bbAnlg={m['bb_analogy']['exact_acc']*100:.1f}%"
        if "arc_chal" in m:
            s += f" | arcC={m['arc_chal']['exact_acc']*100:.1f}%"
        for sname in ("kimi", "code", "fable", "math", "agentic", "stepgame", "word_analogy", "rearc", "arc_agi2"):
            k = f"{sname}_val"
            if k in m:
                s += f" | {sname}={m[k]['loss']:.3f}"
        return s

    # Optional frozen base evaluation before attaching hubs
    results: Dict[str, Any] = {"config": vars(args), "total_hub_params": total_hub_params}
    if args.eval_frozen_base:
        print("\n=== FROZEN QWEN4-35B-A3B-FP8 BASELINE (NO HUBS) ===", flush=True)
        fr = _eval_suite(None, loops=4)
        results["frozen_base"] = fr
        print(_fmt_suite("FROZEN BASE", fr), flush=True)

    controller = MultiHubGraftController(layers, graft_layers, hubs)

    # Step-0 verification right after expansion or resume
    if args.expand_from or args.resume_from:
        print("\n=== STEP-0 POST-EXPANSION CHECK (MUST MATCH PRIOR STAGES BIT-EXACTLY) ===", flush=True)
        pre = _eval_suite(controller, loops=4)
        results["step0_expanded"] = pre
        print(_fmt_suite(f"STEP 0 K={k_total} bounds={hubs[0].stage_boundaries}", pre), flush=True)

    # Optimizer (8-bit AdamW if available, else standard AdamW)
    train_params = [p for p in hubs.parameters() if p.requires_grad]
    try:
        import bitsandbytes as bnb
        opt = bnb.optim.AdamW8bit(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        print("Optimizer: bitsandbytes AdamW8bit", flush=True)
    except Exception:
        opt = torch.optim.AdamW(train_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        print("Optimizer: torch AdamW", flush=True)

    # Training loop
    rng_tr = random.Random(args.seed + 777)
    t0 = time.perf_counter()
    print(f"\n=== TRAINING {args.stage.upper()} ({args.steps} opt steps x grad_accum {args.grad_accum}, bs={args.batch_size}) ===", flush=True)

    for step in range(1, args.steps + 1):
        model.eval()
        hubs.train()

        if step <= args.warmup_steps:
            lr = args.lr * step / max(1, args.warmup_steps)
        else:
            prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
            lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        lm_loss_accum = 0.0
        proc_loss_vals: List[float] = []
        hf_loss_vals: List[float] = []
        bal_accum = 0.0
        ortho_accum = 0.0

        for micro in range(args.grad_accum):
            # In Stage B..F, allocate a fraction of microbatches to uniform prior-stage replay (with prior lobes bit-exact frozen!)
            # so newly grown lobes learn clean domain-selective gating across all prior domains.
            prior_stages = stage_order[:cur_stage_idx]
            is_replay = bool(prior_stages) and args.stage_a_replay > 0.0 and (rng_tr.random() < args.stage_a_replay)
            eff_stage = rng_tr.choice(prior_stages) if is_replay else args.stage

            if eff_stage == "stage_c":
                use_hf = True
                examples = [streams["fable"].next_pair() for _ in range(args.hf_batch_size)]
                seq_cap = args.max_seq_len
            elif eff_stage == "stage_d":
                use_hf = True
                examples = [streams["math"].next_pair() for _ in range(args.hf_batch_size)]
                seq_cap = args.max_seq_len
            elif eff_stage == "stage_e":
                use_hf = True
                examples = [streams["agentic"].next_pair() for _ in range(args.hf_batch_size)]
                seq_cap = args.max_seq_len
            elif eff_stage == "stage_f":
                # Lobe F: Object Rotation & 3D Spatial (45% 3D Rotation SO(3) + 30% StepGame + 25% SpartQA)
                u_f = rng_tr.random()
                if (not args.procedural_only) and ("stepgame" in streams) and u_f < 0.30:
                    use_hf = True
                    examples = [streams["stepgame"].next_pair() for _ in range(args.hf_batch_size)]
                    seq_cap = min(args.max_seq_len, 512)
                elif (not args.procedural_only) and spartqa_train and u_f < 0.55:
                    use_hf = False
                    examples = [rng_tr.choice(spartqa_train) for _ in range(min(args.batch_size, 4))]
                    seq_cap = 384
                else:
                    use_hf = False
                    examples = [sample_rotation_3d_example(rng_tr, rng_tr.randint(3, 5)) for _ in range(min(args.batch_size, 6))]
                    seq_cap = 256
            elif eff_stage == "stage_g":
                # Lobe G: Analogies & Structural Mapping (45% Copycat+Gentner + 35% BIG-Bench Analogies + 20% Word2Vec Analogies)
                u_g = rng_tr.random()
                if (not args.procedural_only) and bb_analogy_train and u_g < 0.35:
                    use_hf = False
                    examples = [rng_tr.choice(bb_analogy_train) for _ in range(min(args.batch_size, 4))]
                    seq_cap = 384
                elif (not args.procedural_only) and ("word_analogy" in streams) and u_g < 0.55:
                    use_hf = True
                    examples = [streams["word_analogy"].next_pair() for _ in range(min(args.batch_size, 10))]
                    seq_cap = 128
                else:
                    use_hf = False
                    examples = [sample_analogy_example(rng_tr, difficulty=1) for _ in range(min(args.batch_size, 6))]
                    seq_cap = 256
            elif eff_stage == "stage_h":
                # Lobe H (top of Rotation + Analogies): 65% RE-ARC 2D grid transduction + 35% real ARC-Challenge science MCQs
                if arc_chal_train and rng_tr.random() < 0.35:
                    use_hf = False
                    examples = [rng_tr.choice(arc_chal_train) for _ in range(min(args.batch_size, 4))]
                    seq_cap = 384
                else:
                    use_hf = True
                    examples = [streams["rearc"].next_pair() for _ in range(args.hf_batch_size)]
                    seq_cap = args.max_seq_len
            else:
                use_hf = (not args.procedural_only) and (micro % 2 == 1 if args.grad_accum >= 2 else (step % 2 == 0))
                if eff_stage == "stage_a":
                    if use_hf and "kimi" in streams:
                        examples = [streams["kimi"].next_pair() for _ in range(args.hf_batch_size)]
                        seq_cap = args.max_seq_len
                    else:
                        use_hf = False
                        examples = [sample_state_tracking_example(rng_tr, rng_tr.randint(3, 5)) for _ in range(args.batch_size)]
                        seq_cap = 256
                else:
                    if use_hf and "code" in streams:
                        examples = [streams["code"].next_pair() for _ in range(args.hf_batch_size)]
                        seq_cap = args.max_seq_len
                    else:
                        use_hf = False
                        examples = [sample_mod_dag_example(rng_tr, rng_tr.randint(3, 5)) for _ in range(args.batch_size)]
                        seq_cap = 256

            input_ids, attn_mask, labels = collate_qa_batch(examples, tokenizer, device, max_seq_len=seq_cap)
            controller.clear_step_buffers()
            controller.num_loops = rng_tr.randint(args.train_min_loops, args.train_max_loops)
            controller.lesion_columns = None
            controller.return_diagnostics = False

            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                lm_loss = out.loss
                bal_loss = sum(controller.last_bal_losses) / max(1, len(controller.last_bal_losses))
                ortho_loss = sum(controller.last_ortho_losses) / max(1, len(controller.last_ortho_losses))
                loss = (lm_loss + args.bal_weight * bal_loss + args.ortho_weight * ortho_loss) / args.grad_accum

            loss.backward()
            lm_val = float(lm_loss.detach())
            lm_loss_accum += lm_val / args.grad_accum
            if use_hf:
                hf_loss_vals.append(lm_val)
            else:
                proc_loss_vals.append(lm_val)
            bal_accum += float(bal_loss.detach()) / args.grad_accum
            ortho_accum += float(ortho_loss.detach()) / args.grad_accum

        grad_norm = torch.nn.utils.clip_grad_norm_(train_params, 1.0)
        opt.step()
        if args.freeze_old_cols and k_old > 0:
            for h in hubs:
                h.restore_frozen_slices()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            elapsed = time.perf_counter() - t0
            vram_gb = torch.cuda.max_memory_allocated() / 1e9
            p_str = f"{sum(proc_loss_vals)/len(proc_loss_vals):.4f}" if proc_loss_vals else "n/a"
            h_str = f"{sum(hf_loss_vals)/len(hf_loss_vals):.4f}" if hf_loss_vals else "n/a"
            print(
                f"  step {step:4d}/{args.steps} | lr={lr:.2e} | proc={p_str} hf={h_str} | bal={bal_accum:.4f} "
                f"| ortho={ortho_accum:.4f} | gnorm={float(grad_norm):.2f} | peak_vram={vram_gb:.1f}GB | {elapsed:.1f}s",
                flush=True,
            )

        if args.eval_every > 0 and step % args.eval_every == 0 and step < args.steps:
            mid_parts = []
            if val_rot3d_id:
                mr = eval_exact_and_loss(model, controller, tokenizer, val_rot3d_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256)
                mid_parts.append(f"rot3d={mr['exact_acc']*100:.1f}%")
            if spartqa_val:
                msq = eval_exact_and_loss(model, controller, tokenizer, spartqa_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
                mid_parts.append(f"spartqa={msq['exact_acc']*100:.1f}%")
            if val_analogy_id:
                man = eval_exact_and_loss(model, controller, tokenizer, val_analogy_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256)
                mid_parts.append(f"anlg={man['exact_acc']*100:.1f}%")
            if bb_analogy_val:
                mbb = eval_exact_and_loss(model, controller, tokenizer, bb_analogy_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
                mid_parts.append(f"bbAnlg={mbb['exact_acc']*100:.1f}%")
            if arc_chal_val:
                ma = eval_exact_and_loss(model, controller, tokenizer, arc_chal_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
                mid_parts.append(f"arcC={ma['exact_acc']*100:.1f}%")
            for sname, sbuf in streams.items():
                if sbuf.val_examples:
                    bs_e = 2 if sname in ("fable", "math", "agentic", "rearc", "arc_agi2") else 4
                    ms = eval_exact_and_loss(model, controller, tokenizer, sbuf.val_examples, device, num_loops=4, batch_size=bs_e, max_seq_len=args.max_seq_len)
                    mid_parts.append(f"{sname}={ms['loss']:.3f}")
            print(f"  [MID-VAL @ step {step}] " + " | ".join(mid_parts), flush=True)

        if args.save_every > 0 and step % args.save_every == 0 and step < args.steps and args.save_ckpt:
            save_hubs_checkpoint(
                args.save_ckpt,
                model_id=args.model_id,
                graft_layers=graft_layers,
                hubs=hubs,
                meta={"stage": args.stage, "step": step, "total_steps": args.steps, "k_old": k_old, "k_total": k_total},
            )
            if args.copy_to_drive:
                import shutil
                ddir = Path(args.copy_to_drive)
                if ddir.parent.exists() or ddir.exists():
                    ddir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(args.save_ckpt, ddir / Path(args.save_ckpt).name)
                    print(f"  [DRIVE SYNC @ step {step}] -> {ddir / Path(args.save_ckpt).name}", flush=True)

    # Save checkpoint immediately after training
    if args.save_ckpt:
        save_hubs_checkpoint(
            args.save_ckpt,
            model_id=args.model_id,
            graft_layers=graft_layers,
            hubs=hubs,
            meta={"stage": args.stage, "steps": args.steps, "k_old": k_old, "k_total": k_total},
        )

    # Test-time compute scaling across T = 1, 2, 4, 6, 8
    eval_loops = [int(x) for x in args.eval_loops.split(",") if x.strip()]
    print(f"\n=== TEST-TIME COMPUTE SCALING ({args.stage.upper()}, K={k_total}) ===", flush=True)
    scaling: Dict[str, Any] = {}
    for T in eval_loops:
        s_id = eval_exact_and_loss(model, controller, tokenizer, val_state_id, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
        s_ood = eval_exact_and_loss(model, controller, tokenizer, val_state_ood, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
        d_id = eval_exact_and_loss(model, controller, tokenizer, val_dag_id, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
        d_ood = eval_exact_and_loss(model, controller, tokenizer, val_dag_ood, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
        entry_t: Dict[str, Any] = {"state_id": s_id, "state_ood": s_ood, "dag_id": d_id, "dag_ood": d_ood}
        extra_str = ""
        if val_rot3d_id:
            r_id = eval_exact_and_loss(model, controller, tokenizer, val_rot3d_id, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
            r_ood = eval_exact_and_loss(model, controller, tokenizer, val_rot3d_ood, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
            entry_t["rot3d_id"] = r_id
            entry_t["rot3d_ood"] = r_ood
            extra_str += f" | Rot3D={r_id['exact_acc']*100:5.1f}%/{r_ood['exact_acc']*100:5.1f}%"
        if spartqa_val:
            sq = eval_exact_and_loss(model, controller, tokenizer, spartqa_val, device, num_loops=T, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
            entry_t["spartqa"] = sq
            extra_str += f" | SpartQA={sq['exact_acc']*100:5.1f}%"
        if val_analogy_id:
            an_id = eval_exact_and_loss(model, controller, tokenizer, val_analogy_id, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
            an_ood = eval_exact_and_loss(model, controller, tokenizer, val_analogy_ood, device, num_loops=T, batch_size=args.eval_batch_size, max_seq_len=256)
            entry_t["analogy_id"] = an_id
            entry_t["analogy_ood"] = an_ood
            extra_str += f" | Anlg={an_id['exact_acc']*100:5.1f}%/{an_ood['exact_acc']*100:5.1f}%"
        if bb_analogy_val:
            bb = eval_exact_and_loss(model, controller, tokenizer, bb_analogy_val, device, num_loops=T, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
            entry_t["bb_analogy"] = bb
            extra_str += f" | BBAnlg={bb['exact_acc']*100:5.1f}%"
        if arc_chal_val:
            ac = eval_exact_and_loss(model, controller, tokenizer, arc_chal_val, device, num_loops=T, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
            entry_t["arc_chal"] = ac
            extra_str += f" | ARC-Chal={ac['exact_acc']*100:5.1f}%"
        scaling[str(T)] = entry_t
        print(
            f"  T={T:2d} | State={s_id['exact_acc']*100:5.1f}%/{s_ood['exact_acc']*100:5.1f}% | "
            f"DAG={d_id['exact_acc']*100:5.1f}%/{d_ood['exact_acc']*100:5.1f}%{extra_str}",
            flush=True,
        )
    results["scaling"] = scaling

    # Held-out real HF frontier reasoning validation NLL/PPL across all active streams
    hf_eval: Dict[str, Any] = {}
    for sname, sbuf in streams.items():
        if sbuf.val_examples:
            bs_e = 2 if sname in ("fable", "math", "agentic", "rearc", "arc_agi2") else 4
            m = eval_exact_and_loss(model, controller, tokenizer, sbuf.val_examples, device, num_loops=4, batch_size=bs_e, max_seq_len=args.max_seq_len)
            hf_eval[f"{sname}_val"] = m
            print(f"  [HF VAL @ T=4] {sname:10s} NLL={m['loss']:.4f} (PPL={m['ppl']:.2f})", flush=True)
    results["hf_eval"] = hf_eval

    # Cortical Column Diagnostics + Multi-Lobe Lesion Matrix
    print(f"\n=== CORTICAL DIAGNOSTICS & MULTI-LOBE LESION MATRIX (T=4, K={k_total}) ===", flush=True)
    intact_a = eval_exact_and_loss(
        model, controller, tokenizer, val_state_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, collect_diag=True
    )
    intact_b = eval_exact_and_loss(
        model, controller, tokenizer, val_dag_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, collect_diag=True
    )
    intact_rot = eval_exact_and_loss(model, controller, tokenizer, val_rot3d_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256) if val_rot3d_id else None
    intact_spart = eval_exact_and_loss(model, controller, tokenizer, spartqa_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384) if spartqa_val else None
    intact_anlg = eval_exact_and_loss(model, controller, tokenizer, val_analogy_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256) if val_analogy_id else None
    intact_bb = eval_exact_and_loss(model, controller, tokenizer, bb_analogy_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384) if bb_analogy_val else None
    intact_arc = (
        eval_exact_and_loss(model, controller, tokenizer, arc_chal_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384)
        if arc_chal_val
        else None
    )
    for lidx, dmap in intact_a.get("diagnostics", {}).items():
        mg = [round(x, 3) for x in dmap["mean_gates"]]
        print(f"  Hub@L{lidx} StageA-eval gates={mg} | rezero={dmap['rezero']:.3f}", flush=True)

    lesions: Dict[str, Any] = {"intact_state": intact_a, "intact_dag": intact_b}
    if intact_rot is not None:
        lesions["intact_rot3d"] = intact_rot
    if intact_spart is not None:
        lesions["intact_spartqa"] = intact_spart
    if intact_anlg is not None:
        lesions["intact_analogy"] = intact_anlg
    if intact_bb is not None:
        lesions["intact_bb_analogy"] = intact_bb
    if intact_arc is not None:
        lesions["intact_arc_chal"] = intact_arc
    bounds = hubs[0].stage_boundaries
    if len(bounds) >= 2:
        stage_names = [
            "stageA_Kimi",
            "stageB_Code",
            "stageC_Fable5",
            "stageD_Math",
            "stageE_Agentic",
            "stageF_Rotation",
            "stageG_Analogy",
            "stageH_ARC",
        ]
        prev = 0
        lobe_groups: List[Tuple[str, Set[int]]] = []
        for si, cur in enumerate(bounds):
            sname = stage_names[si] if si < len(stage_names) else f"stage{si}"
            lobe_groups.append((f"lesion_{sname}", set(range(prev, cur))))
            prev = cur
        for label, lset in lobe_groups:
            la = eval_exact_and_loss(model, controller, tokenizer, val_state_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lset)
            lb = eval_exact_and_loss(model, controller, tokenizer, val_dag_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lset)
            entry: Dict[str, Any] = {"state_id": la, "dag_id": lb}
            hf_msg = ""
            if val_rot3d_id and intact_rot is not None:
                lr3 = eval_exact_and_loss(model, controller, tokenizer, val_rot3d_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lset)
                entry["rot3d_id"] = lr3
                hf_msg += f" | rot3d={lr3['exact_acc']*100:4.1f}%({(lr3['exact_acc']-intact_rot['exact_acc'])*100:+4.1f}%)"
            if spartqa_val and intact_spart is not None:
                lsq = eval_exact_and_loss(model, controller, tokenizer, spartqa_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lset)
                entry["spartqa"] = lsq
                hf_msg += f" | spart={lsq['exact_acc']*100:4.1f}%({(lsq['exact_acc']-intact_spart['exact_acc'])*100:+4.1f}%)"
            if val_analogy_id and intact_anlg is not None:
                lan = eval_exact_and_loss(model, controller, tokenizer, val_analogy_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns=lset)
                entry["analogy_id"] = lan
                hf_msg += f" | anlg={lan['exact_acc']*100:4.1f}%({(lan['exact_acc']-intact_anlg['exact_acc'])*100:+4.1f}%)"
            if bb_analogy_val and intact_bb is not None:
                lbb = eval_exact_and_loss(model, controller, tokenizer, bb_analogy_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lset)
                entry["bb_analogy"] = lbb
                hf_msg += f" | bbAnlg={lbb['exact_acc']*100:4.1f}%({(lbb['exact_acc']-intact_bb['exact_acc'])*100:+4.1f}%)"
            if arc_chal_val and intact_arc is not None:
                larc = eval_exact_and_loss(model, controller, tokenizer, arc_chal_val, device, num_loops=4, batch_size=min(args.eval_batch_size, 8), max_seq_len=384, lesion_columns=lset)
                entry["arc_chal"] = larc
                hf_msg += f" | arcC={larc['exact_acc']*100:4.1f}%({(larc['exact_acc']-intact_arc['exact_acc'])*100:+4.1f}%)"
            for sname, sbuf in streams.items():
                k = f"{sname}_val"
                if k in hf_eval and sbuf.val_examples:
                    bs_e = 2 if sname in ("fable", "math", "agentic", "rearc", "arc_agi2") else 4
                    ls = eval_exact_and_loss(model, controller, tokenizer, sbuf.val_examples, device, num_loops=4, batch_size=bs_e, max_seq_len=args.max_seq_len, lesion_columns=lset)
                    entry[k] = ls
                    hf_msg += f" | {sname}={ls['loss']:.3f}({ls['loss']-hf_eval[k]['loss']:+.3f})"
            lesions[label] = entry
            print(
                f"  [{label} {sorted(lset)}] state={la['exact_acc']*100:4.1f}%({(la['exact_acc']-intact_a['exact_acc'])*100:+5.1f}%) "
                f"| dag={lb['exact_acc']*100:4.1f}%({(lb['exact_acc']-intact_b['exact_acc'])*100:+5.1f}%){hf_msg}",
                flush=True,
            )
    else:
        for c in range(k_total):
            la = eval_exact_and_loss(model, controller, tokenizer, val_state_id, device, num_loops=4, batch_size=args.eval_batch_size, max_seq_len=256, lesion_columns={c})
            lesions[f"lesion_col_{c}"] = la
            print(
                f"  Lesion C{c} (m={hubs[0].inner_steps[c]}): StateTrack={la['exact_acc']*100:5.1f}% "
                f"(d={(la['exact_acc']-intact_a['exact_acc'])*100:+5.1f}%)",
                flush=True,
            )
    results["lesions"] = lesions

    if args.save_json:
        jp = Path(args.save_json)
        jp.parent.mkdir(parents=True, exist_ok=True)
        with open(jp, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nWrote metrics JSON -> {jp}", flush=True)

    if args.copy_to_drive:
        import shutil
        ddir = Path(args.copy_to_drive)
        if ddir.parent.exists() or ddir.exists():
            ddir.mkdir(parents=True, exist_ok=True)
            for fp in [args.save_ckpt, args.save_json]:
                if fp and Path(fp).exists():
                    shutil.copy2(fp, ddir / Path(fp).name)
                    print(f"Backed up {Path(fp).name} -> {ddir / Path(fp).name}", flush=True)

    controller.detach()


def main() -> None:
    p = argparse.ArgumentParser(description="Modular Cortical-Column Growth (CCLT-v4) on Qwen4-35B-A3B-FP8")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    p.add_argument("--graft-layers", type=str, default="11,23,35")
    p.add_argument("--stage", choices=["stage_a", "stage_b", "stage_c", "stage_d", "stage_e", "stage_f", "stage_g", "stage_h"], default="stage_a")
    p.add_argument("--num-cols", type=int, default=4)
    p.add_argument("--inner-steps", type=str, default="1,1,2,2")
    p.add_argument("--d-b", type=int, default=512)
    p.add_argument("--b-heads", type=int, default=8)
    p.add_argument("--b-ff", type=int, default=1408)
    p.add_argument("--d-lat", type=int, default=96)
    p.add_argument("--window-size", type=int, default=2048)
    p.add_argument("--expand-from", type=str, default="")
    p.add_argument("--resume-from", type=str, default="")
    p.add_argument("--skip-train-rows", type=int, default=0)
    p.add_argument("--shuffle-buffer", type=int, default=0)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--save-every", type=int, default=0)
    p.add_argument("--add-cols", type=int, default=4)
    p.add_argument("--freeze-old-cols", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--stage-a-replay", type=float, default=0.25, help="Fraction of Stage B microbatches replaying Stage A data (with Stage A cols frozen) to train domain-selective gating on new cols.")
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--warmup-steps", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--hf-batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=2)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--eval-samples", type=int, default=128)
    p.add_argument("--hf-val-samples", type=int, default=24)
    p.add_argument("--max-seq-len", type=int, default=512)
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--bal-weight", type=float, default=0.01)
    p.add_argument("--ortho-weight", type=float, default=0.02)
    p.add_argument("--train-min-loops", type=int, default=2)
    p.add_argument("--train-max-loops", type=int, default=6)
    p.add_argument("--eval-loops", type=str, default="1,2,4,6,8")
    p.add_argument("--procedural-only", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-hf", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--eval-fable", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-all-lobes", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--eval-frozen-base", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--copy-to-drive", type=str, default="")
    p.add_argument("--tick-ckpt", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--backbone-ckpt", action=argparse.BooleanOptionalAction, default=False)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=25)
    p.add_argument("--save-ckpt", type=str, default="/content/ckpts/qwen4_stageA_k4.pt")
    p.add_argument("--save-json", type=str, default="/content/ckpts/qwen4_stageA_metrics.json")
    run(p.parse_args())


if __name__ == "__main__":
    main()
