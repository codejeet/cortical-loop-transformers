"""Iso-parameter ablation architectures for Stage 1 cortical-loop experiments (v2 — Pre-Norm Highways).

Key insight from Exp 1 + Root-Cause Diagnostic:
  Post-Norm RMSNorm directly on the recurrent residual bus crushes multi-step
  residual accumulation and caps accuracy. Keeping BOTH the global bus H and
  each cortical column's persistent working memory Z as unbroken Pre-Norm
  residual highways (while stabilizing via Birkhoff doubly-stochastic lateral
  mixing, predictive-coding error damping, and InfiLoop streaming residuals)
  unlocks massive iterative reasoning gains (0% -> 86%+ OOD exact on sudoku6).

Models (all matched within ~2-3% total parameter count for both 'tiny' and 'base'):
  1. StandardTransformer          (baseline: fixed-depth unique layers)
  2. LoopedTransformer1D          (Pre-Norm 1D recurrent depth: prelude + 2-layer shared core x T + coda)
  3. CorticalColumnTransformer    (CCLT-v1-PreNorm: global bus + K parallel looping columns with
                                   shared 2-layer canonical microcircuit, per-column LoRA,
                                   heterogeneous timescales, lateral attention voting, lesion hooks)
  4. CorticalColumnPCTransformer  (CCLT-v2-PreNorm: Bastos predictive coding e = u - u_hat +
                                   Larkum apical-basal multiplicative coincidence gating +
                                   DeepSeek mHC Birkhoff-polytope Sinkhorn lateral mixing +
                                   InfiLoop streaming bus residual + Ouro adaptive halting)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from tasks import TaskSpec


# ---------------------------------------------------------------------------
# Core Primitives
# ---------------------------------------------------------------------------

def _active_dtype(x: torch.Tensor) -> torch.dtype:
    """Return active autocast dtype (e.g. bf16 on CUDA) so custom einsums hit Tensor Cores."""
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


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, dim: int, num_heads: int):
        super().__init__()
        assert dim % num_heads == 0, f"dim={dim} must be divisible by num_heads={num_heads}"
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(x).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        if attn_mask is not None and attn_mask.is_floating_point():
            attn_mask = attn_mask.to(q.dtype)

        if return_weights:
            scale = self.head_dim ** -0.5
            scores = torch.matmul(q, k.transpose(-2, -1)) * scale
            if attn_mask is not None:
                scores = scores + attn_mask
            weights = F.softmax(scores.float(), dim=-1).type_as(q)
            out = torch.matmul(weights, v)
        else:
            weights = None
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)

        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        return self.proj(out), weights


class TransformerBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.norm1 = RMSNorm(dim)
        self.attn = MultiHeadSelfAttention(dim, num_heads)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, ff_dim)

    def forward(
        self,
        x: torch.Tensor,
        attn_mask: Optional[torch.Tensor] = None,
        return_weights: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        attn_out, weights = self.attn(self.norm1(x), attn_mask=attn_mask, return_weights=return_weights)
        x = x + attn_out
        x = x + self.mlp(self.norm2(x))
        return x, weights


class GridTaskEmbedding(nn.Module):
    """Token + 2D grid coordinate (row, col, box, view) embedding shared by all models."""

    def __init__(self, spec: TaskSpec, dim: int):
        super().__init__()
        self.spec = spec
        num_boxes = (spec.grid_h // spec.box_h) * (spec.grid_w // spec.box_w)

        self.tok_emb = nn.Embedding(spec.vocab_size, dim)
        self.row_emb = nn.Embedding(spec.grid_h, dim)
        self.col_emb = nn.Embedding(spec.grid_w, dim)
        self.box_emb = nn.Embedding(num_boxes, dim)
        self.view_emb = nn.Embedding(spec.num_views, dim) if spec.num_views > 1 else None

        cells_per_view = spec.grid_h * spec.grid_w
        assert spec.seq_len == spec.num_views * cells_per_view, (
            f"Expected seq_len={spec.num_views * cells_per_view}, got {spec.seq_len}"
        )

        row_ids, col_ids, box_ids, view_ids = [], [], [], []
        boxes_per_row = spec.grid_w // spec.box_w
        for idx in range(spec.seq_len):
            v = idx // cells_per_view
            cell = idx % cells_per_view
            r = cell // spec.grid_w
            c = cell % spec.grid_w
            b = (r // spec.box_h) * boxes_per_row + (c // spec.box_w)
            view_ids.append(v)
            row_ids.append(r)
            col_ids.append(c)
            box_ids.append(b)

        self.register_buffer("row_ids", torch.tensor(row_ids, dtype=torch.long), persistent=False)
        self.register_buffer("col_ids", torch.tensor(col_ids, dtype=torch.long), persistent=False)
        self.register_buffer("box_ids", torch.tensor(box_ids, dtype=torch.long), persistent=False)
        self.register_buffer("view_ids", torch.tensor(view_ids, dtype=torch.long), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = (
            self.tok_emb(x)
            + self.row_emb(self.row_ids)
            + self.col_emb(self.col_ids)
            + self.box_emb(self.box_ids)
        )
        if self.view_emb is not None:
            out = out + self.view_emb(self.view_ids)
        return out


@dataclass
class ModelOutput:
    logits: torch.Tensor                               # (B, target_len, num_classes)
    aux_logits: List[torch.Tensor] = field(default_factory=list)
    halt_probs: Optional[torch.Tensor] = None          # (G, B, target_len)
    div_loss: Optional[torch.Tensor] = None
    bal_loss: Optional[torch.Tensor] = None
    pc_loss: Optional[torch.Tensor] = None
    halt_kl_loss: Optional[torch.Tensor] = None
    state: Any = None                                  # Detachable recurrent state for TRM segments
    diagnostics: Dict[str, torch.Tensor] = field(default_factory=dict)


def detach_state(state: Any) -> Any:
    """Recursively detach nested tuple/dict/tensor recurrent state between TRM segments."""
    if isinstance(state, torch.Tensor):
        return state.detach()
    if isinstance(state, tuple):
        return tuple(detach_state(s) for s in state)
    if isinstance(state, list):
        return [detach_state(s) for s in state]
    if isinstance(state, dict):
        return {k: detach_state(v) for k, v in state.items()}
    return state


# ---------------------------------------------------------------------------
# Baseline 1: Standard Fixed-Depth Transformer
# ---------------------------------------------------------------------------

class StandardTransformer(nn.Module):
    def __init__(self, spec: TaskSpec, dim: int, depth: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.spec = spec
        self.embed = GridTaskEmbedding(spec, dim)
        self.blocks = nn.ModuleList([TransformerBlock(dim, num_heads, ff_dim) for _ in range(depth)])
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec.num_classes, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 1,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        h = self.embed(x)
        for blk in self.blocks:
            h, _ = blk(h)
        h_out = self.out_norm(h[:, -self.spec.target_len :, :])
        logits = self.head(h_out)
        return ModelOutput(logits=logits)


# ---------------------------------------------------------------------------
# Baseline 2: Pre-Norm 1D Looped Transformer (Huginn / TRM style)
# ---------------------------------------------------------------------------

class LoopedTransformer1D(nn.Module):
    """Unbroken Pre-Norm residual 1D looped transformer with additive prelude anchor."""

    def __init__(self, spec: TaskSpec, dim: int, num_heads: int, ff_dim: int):
        super().__init__()
        self.spec = spec
        self.embed = GridTaskEmbedding(spec, dim)
        self.prelude = TransformerBlock(dim, num_heads, ff_dim)

        self.core1 = TransformerBlock(dim, num_heads, ff_dim)
        self.core2 = TransformerBlock(dim, num_heads, ff_dim)

        # Learnable additive input-anchor projection (Pre-Norm: never post-norms h)
        self.anchor_norm = RMSNorm(dim)
        self.anchor_proj = nn.Linear(dim, dim, bias=False)
        self.inj_scale = nn.Parameter(torch.tensor(0.5))
        self.step_scale = nn.Parameter(torch.tensor(1.0))

        self.coda = TransformerBlock(dim, num_heads, ff_dim)
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec.num_classes, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def _step(self, h: torch.Tensor, x_pre: torch.Tensor) -> torch.Tensor:
        # Pure Pre-Norm: anchor injected into core input, residual delta added directly to h
        h_in = h + self.inj_scale * self.anchor_proj(self.anchor_norm(x_pre))
        h_mid, _ = self.core1(h_in)
        h_core, _ = self.core2(h_mid)
        return h + self.step_scale * (h_core - h_in)

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        h_coda, _ = self.coda(h)
        return self.head(self.out_norm(h_coda[:, -self.spec.target_len :, :]))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 6,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        assert num_loops >= 1
        if init_state is None:
            x0 = self.embed(x)
            x_pre, _ = self.prelude(x0)
            h = x_pre
        else:
            h, x_pre = init_state

        if bptt_steps is None or not self.training:
            no_grad_loops = 0
        else:
            no_grad_loops = max(0, num_loops - bptt_steps)

        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    h = self._step(h, x_pre)
            h = h.detach()

        aux_logits: List[torch.Tensor] = []
        grad_loops = num_loops - no_grad_loops
        for step_idx in range(grad_loops):
            h = self._step(h, x_pre)
            if return_all_grad_logits and step_idx < grad_loops - 1:
                aux_logits.append(self._decode(h))

        logits = self._decode(h)
        return ModelOutput(logits=logits, aux_logits=aux_logits, state=(h, x_pre))


# ---------------------------------------------------------------------------
# Shared Cortical Column Building Blocks
# ---------------------------------------------------------------------------

class BatchedColumnLoRA(nn.Module):
    """Per-column low-rank adapter applied to a shared canonical linear layer."""

    def __init__(self, num_cols: int, in_dim: int, out_dim: int, rank: int):
        super().__init__()
        self.base = nn.Linear(in_dim, out_dim, bias=False)
        self.A = nn.Parameter(torch.empty(num_cols, in_dim, rank))
        self.B = nn.Parameter(torch.empty(num_cols, rank, out_dim))
        self.scale = 1.0 / math.sqrt(rank)

        nn.init.normal_(self.base.weight, std=0.02)
        nn.init.normal_(self.A, std=0.02)
        nn.init.normal_(self.B, std=0.01)

    def forward(self, x: torch.Tensor, active_idx: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x)
        dtype = base_out.dtype
        x_cast = x.to(dtype)
        a_sel = self.A.index_select(0, active_idx).to(dtype)
        b_sel = self.B.index_select(0, active_idx).to(dtype)
        low_rank = torch.einsum("bklf,kfr->bklr", x_cast, a_sel)
        delta = torch.einsum("bklr,kro->bklo", low_rank, b_sel)
        return base_out + delta * self.scale


class CanonicalColumnLayer(nn.Module):
    """Shared canonical cortical microcircuit layer + per-column LoRA adapters."""

    def __init__(self, num_cols: int, dim: int, num_heads: int, ff_dim: int, lora_rank: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads

        self.norm1 = RMSNorm(dim)
        self.qkv = BatchedColumnLoRA(num_cols, dim, 3 * dim, lora_rank)
        self.proj = BatchedColumnLoRA(num_cols, dim, dim, lora_rank)

        self.norm2 = RMSNorm(dim)
        self.w_gate = BatchedColumnLoRA(num_cols, dim, ff_dim, lora_rank)
        self.w_up = BatchedColumnLoRA(num_cols, dim, ff_dim, lora_rank)
        self.w_out = BatchedColumnLoRA(num_cols, ff_dim, dim, lora_rank)

    def forward(self, x: torch.Tensor, active_idx: torch.Tensor) -> torch.Tensor:
        bsz, k_act, seqlen, dim = x.shape

        xn = self.norm1(x)
        qkv = self.qkv(xn, active_idx).view(bsz * k_act, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, k_act, seqlen, dim)
        x = x + self.proj(attn_out, active_idx)

        xn2 = self.norm2(x)
        ff = self.w_out(F.silu(self.w_gate(xn2, active_idx)) * self.w_up(xn2, active_idx), active_idx)
        return x + ff


# ---------------------------------------------------------------------------
# Candidate 3: Cortical-Column Looped Transformer (CCLT-v1, Pre-Norm Highway)
# ---------------------------------------------------------------------------

class CorticalColumnTransformer(nn.Module):
    """CCLT with unbroken Pre-Norm global bus and persistent column residual highways."""

    def __init__(
        self,
        spec: TaskSpec,
        d_bus: int,
        bus_heads: int,
        bus_ff: int,
        num_cols: int,
        d_col: int,
        col_heads: int,
        col_ff: int,
        lora_rank: int,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        gate_hidden: int = 128,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.spec = spec
        self.d_bus = d_bus
        self.num_cols = num_cols
        self.d_col = d_col
        self.inner_steps = tuple(int(m) for m in inner_steps)
        self.max_inner = max(self.inner_steps)

        self._active_per_tau: List[List[int]] = [
            [c for c, m in enumerate(self.inner_steps) if m > tau]
            for tau in range(self.max_inner)
        ]
        for tau, active in enumerate(self._active_per_tau):
            self.register_buffer(f"active_idx_{tau}", torch.tensor(active, dtype=torch.long), persistent=False)
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(num_cols, dtype=torch.float32), persistent=False)

        self.embed = GridTaskEmbedding(spec, d_bus)
        self.prelude = TransformerBlock(d_bus, bus_heads, bus_ff)
        self.coda = TransformerBlock(d_bus, bus_heads, bus_ff)
        self.out_norm = RMSNorm(d_bus)
        self.head = nn.Linear(d_bus, spec.num_classes, bias=False)

        # Layer 4 Thalamic Input (reads Pre-Normed bus + anchor)
        self.bus_read_norm = RMSNorm(d_bus)
        self.anc_read_norm = RMSNorm(d_bus)
        self.col_bias = nn.Parameter(torch.randn(1, num_cols, 1, d_col) * 0.02)
        self.w_in = nn.Parameter(torch.empty(num_cols, 2 * d_bus, d_col))

        # Local Columnar Recurrence (unbroken Pre-Norm highway in z)
        self.u_inj_scale = nn.Parameter(torch.full((num_cols,), 0.5))
        self.canon1 = CanonicalColumnLayer(num_cols, d_col, col_heads, col_ff, lora_rank)
        self.canon2 = CanonicalColumnLayer(num_cols, d_col, col_heads, col_ff, lora_rank)
        self.alpha_scale = nn.Parameter(torch.ones(num_cols))

        # Lateral Cortico-Cortical Voting
        self.lateral_block = TransformerBlock(d_col, col_heads, col_ff)

        # Layer 5 Writeback + Confidence Vote Gate (Pre-Norm: never post-norms h)
        self.z_write_norm = RMSNorm(d_col)
        self.w_out = nn.Parameter(torch.empty(num_cols, d_col, d_bus))
        self.gate_w1 = nn.Parameter(torch.empty(num_cols, d_col + d_bus, gate_hidden))
        self.gate_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.gate_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))
        self.beta_scale = nn.Parameter(torch.tensor(1.0))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.w_in, std=0.02)
        nn.init.normal_(self.w_out, std=0.02)
        nn.init.normal_(self.gate_w1, std=0.02)
        nn.init.normal_(self.gate_w2, std=0.02)

    def _outer_tick(
        self,
        h: torch.Tensor,
        x_pre: torch.Tensor,
        z: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seqlen, _ = h.shape
        device = h.device
        K = self.num_cols
        compute_dtype = _active_dtype(h)

        # Step A: Layer 4 Thalamic Projection (Pre-Norm read)
        hx = torch.cat([self.bus_read_norm(h), self.anc_read_norm(x_pre)], dim=-1).to(compute_dtype)
        u = torch.einsum("bld,kdc->bklc", hx, self.w_in.to(compute_dtype)) + self.col_bias.to(compute_dtype)

        # Step B: Heterogeneous Local Columnar Recurrence (unbroken Pre-Norm highway in z)
        z_cols = [z[:, c] for c in range(K)]
        for tau in range(self.max_inner):
            active = self._active_per_tau[tau]
            active_idx = getattr(self, f"active_idx_{tau}")
            z_act = torch.stack([z_cols[c] for c in active], dim=1)
            u_act = u.index_select(1, active_idx)

            u_sc = self.u_inj_scale.index_select(0, active_idx).to(z_act.dtype).view(1, len(active), 1, 1)
            z_in = z_act + u_sc * u_act.to(z_act.dtype)

            z_mid = self.canon1(z_in, active_idx)
            z_prop = self.canon2(z_mid, active_idx)

            a_sc = self.alpha_scale.index_select(0, active_idx).to(z_prop.dtype).view(1, len(active), 1, 1)
            z_next = z_act.to(z_prop.dtype) + a_sc * (z_prop - z_in.to(z_prop.dtype))
            for i, c in enumerate(active):
                z_cols[c] = z_next[:, i]

        z = torch.stack(z_cols, dim=1)

        alive_mask: Optional[torch.Tensor] = None
        lateral_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=device, dtype=z.dtype).view(1, K, 1, 1)
            z = z * alive_mask
            lateral_mask = torch.tensor(
                [-1e4 if c in lesion_columns else 0.0 for c in range(K)],
                device=device,
                dtype=z.dtype,
            ).view(1, 1, 1, K)

        # Step C: Lateral Cortico-Cortical Voting
        z_lat_in = z.permute(0, 2, 1, 3).contiguous().view(bsz * seqlen, K, self.d_col)
        z_lat_out, lat_weights = self.lateral_block(
            z_lat_in, attn_mask=lateral_mask, return_weights=return_diagnostics
        )
        z = z_lat_out.view(bsz, seqlen, K, self.d_col).permute(0, 2, 1, 3).contiguous()
        if alive_mask is not None:
            z = z * alive_mask

        # Step D: Layer 5 Confidence-Gated Writeback (unbroken Pre-Norm highway in h)
        z_dtype = _active_dtype(z)
        z_norm = self.z_write_norm(z).to(z_dtype)
        delta_h = torch.einsum("bklc,kcd->bkld", z_norm, self.w_out.to(z_dtype))

        h_exp = self.bus_read_norm(h).to(z_dtype).unsqueeze(1).expand(-1, K, -1, -1)
        gate_in = torch.cat([z_norm, h_exp], dim=-1)
        g_hid = F.silu(
            torch.einsum("bklf,kfh->bklh", gate_in, self.gate_w1.to(z_dtype)) + self.gate_b1.to(z_dtype)
        )
        gate_logits = torch.einsum("bklh,kho->bklo", g_hid, self.gate_w2.to(z_dtype))
        gates = F.softmax(gate_logits.float(), dim=1).type_as(delta_h)

        if alive_mask is not None:
            gates = gates * alive_mask.to(gates.dtype)
            delta_h = delta_h * alive_mask.to(delta_h.dtype)

        agg = (gates * delta_h).sum(dim=1)
        h_next = h + self.beta_scale.to(h.dtype) * agg.to(h.dtype)

        # Anti-collapse auxiliary losses
        dn = F.normalize(delta_h.float(), dim=-1, eps=1e-6)
        cos_mat = torch.einsum("bkld,bjld->blkj", dn, dn)
        div_loss = (cos_mat.pow(2) * self.off_diag_mask).sum() / (bsz * seqlen * K * max(1, K - 1))

        g_mean = gates.float().mean(dim=(0, 2, 3))
        bal_loss = K * g_mean.pow(2).sum() - 1.0

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            eps = 1e-8
            g_prob = gates.float().clamp(min=eps)
            gate_ent = -(g_prob * g_prob.log()).sum(dim=1).mean()
            diag["mean_gates"] = g_mean.detach()
            diag["gate_entropy"] = gate_ent.detach()
            diag["col_cos_sim"] = cos_mat.mean(dim=(0, 1)).detach()
            if lat_weights is not None:
                diag["lateral_attn"] = lat_weights.float().mean(dim=(0, 1)).detach()

        return h_next, z, div_loss, bal_loss, diag

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        h_coda, _ = self.coda(h)
        return self.head(self.out_norm(h_coda[:, -self.spec.target_len :, :]))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 6,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        assert num_loops >= 1
        bsz, seqlen = x.shape
        if init_state is None:
            x0 = self.embed(x)
            x_pre, _ = self.prelude(x0)
            h = x_pre
            z = torch.zeros(bsz, self.num_cols, seqlen, self.d_col, device=x.device, dtype=h.dtype)
        else:
            h, z, x_pre = init_state

        if bptt_steps is None or not self.training:
            no_grad_loops = 0
        else:
            no_grad_loops = max(0, num_loops - bptt_steps)

        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    h, z, _, _, _ = self._outer_tick(h, x_pre, z, lesion_columns=lesion_columns)
            h = h.detach()
            z = z.detach()

        aux_logits: List[torch.Tensor] = []
        div_losses: List[torch.Tensor] = []
        bal_losses: List[torch.Tensor] = []
        last_diag: Dict[str, torch.Tensor] = {}

        grad_loops = num_loops - no_grad_loops
        for step_idx in range(grad_loops):
            is_last = step_idx == grad_loops - 1
            h, z, d_loss, b_loss, diag = self._outer_tick(
                h,
                x_pre,
                z,
                lesion_columns=lesion_columns,
                return_diagnostics=(return_diagnostics and is_last),
            )
            div_losses.append(d_loss)
            bal_losses.append(b_loss)
            if is_last:
                last_diag = diag
            elif return_all_grad_logits:
                aux_logits.append(self._decode(h))

        logits = self._decode(h)
        div_loss = torch.stack(div_losses).mean() if div_losses else None
        bal_loss = torch.stack(bal_losses).mean() if bal_losses else None

        return ModelOutput(
            logits=logits,
            aux_logits=aux_logits,
            div_loss=div_loss,
            bal_loss=bal_loss,
            state=(h, z, x_pre),
            diagnostics=last_diag,
        )


# ---------------------------------------------------------------------------
# Candidate 4: Cortical-Column Predictive-Coding Transformer (CCLT-v2, Pre-Norm + mHC + InfiLoop)
# ---------------------------------------------------------------------------

class InfiLoopResidual(nn.Module):
    """Log-stabilized constant-memory streaming attention residual (InfiLoop, Oct 2026).

    Applied to Pre-Norm proposals (NO destructive post-norm) so h_t can retain
    full residual scale while suppressing late-loop noisy overwrites.
    """

    def __init__(self, dim: int, init_decay_logit: float = -2.0):
        super().__init__()
        self.dim = dim
        self.norm = RMSNorm(dim)
        self.query = nn.Parameter(torch.randn(dim) * 0.02)
        self.decay_logit = nn.Parameter(torch.tensor(init_decay_logit))

    def _score(self, x: torch.Tensor) -> torch.Tensor:
        xn = self.norm(x).float()
        s = torch.einsum("...d,d->...", xn, self.query.float()) * (self.dim ** -0.5)
        return s.unsqueeze(-1).clamp(-20.0, 20.0)

    def init_state(self, h0: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        s0 = self._score(h0)
        d0 = torch.ones_like(s0)
        return h0, s0, d0

    def update(
        self,
        h: torch.Tensor,
        m: torch.Tensor,
        d_mass: torch.Tensor,
        proposal: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        s = self._score(proposal)
        beta = torch.exp(-F.softplus(self.decay_logit.float())).clamp(1e-4, 0.9999)
        m_new = torch.maximum(m, s)
        w_old = (beta * d_mass) * torch.exp(m - m_new)
        w_new = torch.exp(s - m_new)
        d_new = (w_old + w_new).clamp(min=1e-6)
        gamma = (w_new / d_new).to(h.dtype)
        h_new = h + gamma * (proposal.to(h.dtype) - h)
        return h_new, m_new, d_new, gamma.float()


class SinkhornLateralMixer(nn.Module):
    """DeepSeek mHC-inspired Birkhoff-polytope lateral voting across K cortical columns."""

    def __init__(
        self,
        num_cols: int,
        d_col: int,
        d_lat: int,
        ff_dim: int,
        sinkhorn_iters: int = 10,
    ):
        super().__init__()
        self.num_cols = num_cols
        self.d_col = d_col
        self.d_lat = d_lat
        self.sinkhorn_iters = sinkhorn_iters

        self.norm_in = RMSNorm(d_col)
        self.q_proj = nn.Linear(d_col, d_lat, bias=False)
        self.k_proj = nn.Linear(d_col, d_lat, bias=False)
        self.eye_bias = nn.Parameter(torch.tensor(1.5))
        self.register_buffer("eye_k", torch.eye(num_cols, dtype=torch.float32), persistent=False)

        self.norm_mlp = RMSNorm(d_col)
        self.mlp = SwiGLU(d_col, ff_dim)
        self.mlp_scale = nn.Parameter(torch.tensor(0.5))

    def _sinkhorn(self, logits: torch.Tensor) -> torch.Tensor:
        shifted = logits - logits.amax(dim=-1, keepdim=True)
        p = torch.exp(shifted).clamp(min=1e-7)
        for _ in range(self.sinkhorn_iters):
            p = p / p.sum(dim=-1, keepdim=True).clamp(min=1e-7)
            p = p / p.sum(dim=-2, keepdim=True).clamp(min=1e-7)
        return p

    def forward(
        self,
        z: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz, K, seqlen, d_col = z.shape
        z_t = z.permute(0, 2, 1, 3).contiguous()  # (B, L, K, d_col)
        zn = self.norm_in(z_t)
        q = self.q_proj(zn).float()
        k = self.k_proj(zn).float()
        logits = torch.matmul(q, k.transpose(-2, -1)) * (self.d_lat ** -0.5)
        # Bounded diagonal prior in [-2.2, +2.2] so lateral cross-talk can never weld shut at 99% identity
        eye_b = 2.2 * torch.tanh(self.eye_bias.float() / 2.2)
        logits = logits + eye_b * self.eye_k

        if lesion_columns:
            alive = [c for c in range(K) if c not in lesion_columns]
            m_mat = torch.zeros_like(logits)
            if alive:
                idx = torch.tensor(alive, device=z.device, dtype=torch.long)
                sub_logits = logits.index_select(-2, idx).index_select(-1, idx)
                sub_m = self._sinkhorn(sub_logits)
                for i_pos, r_col in enumerate(alive):
                    for j_pos, c_col in enumerate(alive):
                        m_mat[..., r_col, c_col] = sub_m[..., i_pos, j_pos]
        else:
            m_mat = self._sinkhorn(logits)

        z_mix = torch.matmul(m_mat.to(z_t.dtype), z_t)
        apical_ctx = z_mix - z_t  # Lateral peer discrepancy feeding next tick's apical dendrite
        z_refined = z_mix + self.mlp_scale.to(z_mix.dtype) * self.mlp(self.norm_mlp(z_mix))

        z_out = z_refined.permute(0, 2, 1, 3).contiguous()
        apical_out = apical_ctx.permute(0, 2, 1, 3).contiguous()
        return z_out, apical_out, m_mat


class CorticalColumnPCTransformer(nn.Module):
    """CCLT-v2: Unbroken Pre-Norm Highways + Bastos Predictive Coding + Larkum Apical Gating + mHC + InfiLoop."""

    def __init__(
        self,
        spec: TaskSpec,
        d_bus: int,
        bus_heads: int,
        bus_ff: int,
        num_cols: int,
        d_col: int,
        col_heads: int,
        col_ff: int,
        lora_rank: int,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        gate_hidden: int = 128,
        d_lat: int = 128,
        lat_ff: int = 512,
        halt_prior_p: float = 0.25,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.spec = spec
        self.d_bus = d_bus
        self.num_cols = num_cols
        self.d_col = d_col
        self.inner_steps = tuple(int(m) for m in inner_steps)
        self.max_inner = max(self.inner_steps)
        self.halt_prior_p = halt_prior_p

        self._active_per_tau: List[List[int]] = [
            [c for c, m in enumerate(self.inner_steps) if m > tau]
            for tau in range(self.max_inner)
        ]
        for tau, active in enumerate(self._active_per_tau):
            self.register_buffer(f"active_idx_{tau}", torch.tensor(active, dtype=torch.long), persistent=False)
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(num_cols, dtype=torch.float32), persistent=False)

        # Global thalamocortical bus
        self.embed = GridTaskEmbedding(spec, d_bus)
        self.prelude = TransformerBlock(d_bus, bus_heads, bus_ff)
        self.coda = TransformerBlock(d_bus, bus_heads, bus_ff)
        self.out_norm = RMSNorm(d_bus)
        self.head = nn.Linear(d_bus, spec.num_classes, bias=False)
        self.bus_infiloop = InfiLoopResidual(d_bus, init_decay_logit=-1.5)

        # Step A: Layer 4 Thalamic Sensory Drive (Pre-Norm read)
        self.bus_read_norm = RMSNorm(d_bus)
        self.anc_read_norm = RMSNorm(d_bus)
        self.col_bias = nn.Parameter(torch.randn(1, num_cols, 1, d_col) * 0.02)
        self.w_in = nn.Parameter(torch.empty(num_cols, 2 * d_bus, d_col))

        # Step B: Predictive Coding (L5/6 -> L4 predictor) + Apical-Basal Coincidence Gate
        self.z_read_norm = RMSNorm(d_col)
        self.apical_norm = RMSNorm(d_col)
        self.w_pred = nn.Parameter(torch.empty(num_cols, d_col, d_col))
        self.w_apical = nn.Parameter(torch.empty(num_cols, d_col, d_col))
        self.b_apical = nn.Parameter(torch.zeros(1, num_cols, 1, d_col))
        self.err_scale = nn.Parameter(torch.full((num_cols,), 0.5))

        # 1-layer shared canonical microcircuit + per-column LoRA (unbroken Pre-Norm highway in z)
        self.canon = CanonicalColumnLayer(num_cols, d_col, col_heads, col_ff, lora_rank)
        self.alpha_scale = nn.Parameter(torch.ones(num_cols))

        # Step C: mHC Birkhoff-Polytope Lateral Voting
        self.lateral_mixer = SinkhornLateralMixer(num_cols, d_col, d_lat=d_lat, ff_dim=lat_ff)

        # Step D: Layer 5 Writeback + Confidence Gate + InfiLoop Bus Residual + Ouro Halting
        self.z_write_norm = RMSNorm(d_col)
        self.w_out = nn.Parameter(torch.empty(num_cols, d_col, d_bus))
        self.gate_w1 = nn.Parameter(torch.empty(num_cols, d_col + d_bus, gate_hidden))
        self.gate_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.gate_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))
        self.write_scale = nn.Parameter(torch.tensor(1.0))

        self.halt_w = nn.Parameter(torch.empty(num_cols, d_col, 1))
        self.halt_b = nn.Parameter(torch.full((1, num_cols, 1, 1), -1.5))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.w_in, std=0.02)
        nn.init.normal_(self.w_pred, std=0.02)
        nn.init.normal_(self.w_apical, std=0.02)
        nn.init.normal_(self.w_out, std=0.02)
        nn.init.normal_(self.gate_w1, std=0.02)
        nn.init.normal_(self.gate_w2, std=0.02)
        nn.init.normal_(self.halt_w, std=0.02)

    def _outer_tick(
        self,
        h: torch.Tensor,
        m_bus: torch.Tensor,
        d_bus: torch.Tensor,
        x_pre: torch.Tensor,
        z: torch.Tensor,
        apical_ctx: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Dict[str, torch.Tensor],
    ]:
        bsz, seqlen, _ = h.shape
        device = h.device
        K = self.num_cols
        compute_dtype = _active_dtype(h)

        # --- Step A: Layer 4 Thalamic Sensory Drive (Pre-Norm read) ---
        hx = torch.cat([self.bus_read_norm(h), self.anc_read_norm(x_pre)], dim=-1).to(compute_dtype)
        u = torch.einsum("bld,kdc->bklc", hx, self.w_in.to(compute_dtype)) + self.col_bias.to(compute_dtype)

        # --- Step B: Predictive Coding + Apical-Basal Coincidence Gating (Unbroken Pre-Norm Highway) ---
        ap_norm = self.apical_norm(apical_ctx).to(compute_dtype)
        apical_gain = 1.0 + torch.tanh(
            torch.einsum("bklc,kcd->bkld", ap_norm, self.w_apical.to(compute_dtype))
            + self.b_apical.to(compute_dtype)
        )

        z_cols = [z[:, c] for c in range(K)]
        pc_losses: List[torch.Tensor] = []
        err_norms: List[torch.Tensor] = []

        for tau in range(self.max_inner):
            active = self._active_per_tau[tau]
            active_idx = getattr(self, f"active_idx_{tau}")
            z_act = torch.stack([z_cols[c] for c in active], dim=1)
            u_act = u.index_select(1, active_idx)
            gain_act = apical_gain.index_select(1, active_idx)

            # L5/6 top-down prediction of L4 sensory drive -> L2/3 signed prediction error
            w_p = self.w_pred.index_select(0, active_idx).to(compute_dtype)
            u_hat = torch.einsum("bklc,kcd->bkld", self.z_read_norm(z_act).to(compute_dtype), w_p)
            pred_err = u_act.to(compute_dtype) - u_hat

            # Self-supervised predictive-coding consistency loss (stopgrad on target u_act)
            pc_losses.append((u_act.detach().float() - u_hat.float()).pow(2).mean())
            if return_diagnostics and tau == 0:
                err_norms.append(pred_err.float().norm(dim=-1).mean(dim=(0, 2)))

            # Multiplicative apical-basal coincidence detection injected additively into z
            e_mod = gain_act.to(compute_dtype) * pred_err
            e_sc = self.err_scale.index_select(0, active_idx).to(z_act.dtype).view(1, len(active), 1, 1)
            z_in = z_act + e_sc * e_mod.to(z_act.dtype)

            # Canonical microcircuit + per-column LoRA (unbroken Pre-Norm delta)
            z_prop = self.canon(z_in, active_idx)
            a_sc = self.alpha_scale.index_select(0, active_idx).to(z_prop.dtype).view(1, len(active), 1, 1)
            z_next = z_act.to(z_prop.dtype) + a_sc * (z_prop - z_in.to(z_prop.dtype))

            for i, c in enumerate(active):
                z_cols[c] = z_next[:, i]

        z = torch.stack(z_cols, dim=1)
        pc_loss = torch.stack(pc_losses).mean()

        alive_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=device, dtype=z.dtype).view(1, K, 1, 1)
            z = z * alive_mask

        # --- Step C: mHC Birkhoff-Polytope Lateral Mixing ---
        z, apical_next, m_mat = self.lateral_mixer(z, lesion_columns=lesion_columns)
        if alive_mask is not None:
            z = z * alive_mask
            apical_next = apical_next * alive_mask

        # --- Step D: Layer 5 Writeback + Pre-Norm InfiLoop Streaming Bus Residual ---
        z_dtype = _active_dtype(z)
        z_norm = self.z_write_norm(z).to(z_dtype)
        delta_h = torch.einsum("bklc,kcd->bkld", z_norm, self.w_out.to(z_dtype))

        h_exp = self.bus_read_norm(h).to(z_dtype).unsqueeze(1).expand(-1, K, -1, -1)
        gate_in = torch.cat([z_norm, h_exp], dim=-1)
        g_hid = F.silu(
            torch.einsum("bklf,kfh->bklh", gate_in, self.gate_w1.to(z_dtype)) + self.gate_b1.to(z_dtype)
        )
        gate_logits = torch.einsum("bklh,kho->bklo", g_hid, self.gate_w2.to(z_dtype))
        gates = F.softmax(gate_logits.float(), dim=1).type_as(delta_h)

        if alive_mask is not None:
            gates = gates * alive_mask.to(gates.dtype)
            delta_h = delta_h * alive_mask.to(delta_h.dtype)

        # Unnormalized Pre-Norm proposal fed into InfiLoop streaming attention residual
        proposal = h + self.write_scale.to(h.dtype) * (gates * delta_h).sum(dim=1).to(h.dtype)
        h_next, m_next, d_next, gamma_bus = self.bus_infiloop.update(h, m_bus, d_bus, proposal)

        # Ouro per-column halting hazard lambda_c^(t) in (0, 1)
        halt_logits = (
            torch.einsum("bklc,kco->bklo", z_norm, self.halt_w.to(z_dtype))
            + self.halt_b.to(z_dtype)
        )
        halt_lambda = torch.sigmoid(halt_logits.float())

        # Anti-collapse auxiliary losses
        dn = F.normalize(delta_h.float(), dim=-1, eps=1e-6)
        cos_mat = torch.einsum("bkld,bjld->blkj", dn, dn)
        div_loss = (cos_mat.pow(2) * self.off_diag_mask).sum() / (bsz * seqlen * K * max(1, K - 1))

        g_mean = gates.float().mean(dim=(0, 2, 3))
        bal_loss = K * g_mean.pow(2).sum() - 1.0

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            eps = 1e-8
            g_prob = gates.float().clamp(min=eps)
            gate_ent = -(g_prob * g_prob.log()).sum(dim=1).mean()
            diag["mean_gates"] = g_mean.detach()
            diag["gate_entropy"] = gate_ent.detach()
            diag["col_cos_sim"] = cos_mat.mean(dim=(0, 1)).detach()
            diag["lateral_attn"] = m_mat.float().mean(dim=(0, 1)).detach()
            diag["infiloop_gamma"] = gamma_bus.mean().detach()
            if err_norms:
                diag["pred_err_norm"] = err_norms[0].detach()

        return h_next, m_next, d_next, z, apical_next, halt_lambda, div_loss, bal_loss, pc_loss, diag

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        h_coda, _ = self.coda(h)
        return self.head(self.out_norm(h_coda[:, -self.spec.target_len :, :]))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 6,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        assert num_loops >= 1
        bsz, seqlen = x.shape
        if init_state is None:
            x0 = self.embed(x)
            x_pre, _ = self.prelude(x0)
            h, m_bus, d_bus = self.bus_infiloop.init_state(x_pre)
            z = torch.zeros(bsz, self.num_cols, seqlen, self.d_col, device=x.device, dtype=h.dtype)
            apical_ctx = torch.zeros_like(z)
        else:
            h, m_bus, d_bus, z, apical_ctx, x_pre = init_state

        if bptt_steps is None or not self.training:
            no_grad_loops = 0
        else:
            no_grad_loops = max(0, num_loops - bptt_steps)

        surv_all = torch.ones(bsz, self.num_cols, seqlen, 1, device=x.device, dtype=torch.float32)
        exp_depth_num = torch.zeros_like(surv_all)

        if no_grad_loops > 0:
            with torch.no_grad():
                for t_idx in range(no_grad_loops):
                    h, m_bus, d_bus, z, apical_ctx, h_lam, _, _, _, _ = self._outer_tick(
                        h, m_bus, d_bus, x_pre, z, apical_ctx, lesion_columns=lesion_columns
                    )
                    p_t = surv_all * h_lam
                    exp_depth_num = exp_depth_num + (t_idx + 1) * p_t
                    surv_all = surv_all * (1.0 - h_lam)
            h = h.detach()
            m_bus = m_bus.detach()
            d_bus = d_bus.detach()
            z = z.detach()
            apical_ctx = apical_ctx.detach()

        aux_logits: List[torch.Tensor] = []
        div_losses: List[torch.Tensor] = []
        bal_losses: List[torch.Tensor] = []
        pc_losses: List[torch.Tensor] = []
        grad_halt_lambdas: List[torch.Tensor] = []
        last_diag: Dict[str, torch.Tensor] = {}

        grad_loops = num_loops - no_grad_loops
        for step_idx in range(grad_loops):
            t_abs = no_grad_loops + step_idx
            is_last = step_idx == grad_loops - 1
            h, m_bus, d_bus, z, apical_ctx, h_lam, d_loss, b_loss, p_loss, diag = self._outer_tick(
                h,
                m_bus,
                d_bus,
                x_pre,
                z,
                apical_ctx,
                lesion_columns=lesion_columns,
                return_diagnostics=(return_diagnostics and is_last),
            )
            div_losses.append(d_loss)
            bal_losses.append(b_loss)
            pc_losses.append(p_loss)
            grad_halt_lambdas.append(h_lam)

            with torch.no_grad():
                p_t = surv_all if is_last else (surv_all * h_lam)
                exp_depth_num = exp_depth_num + (t_abs + 1) * p_t
                if not is_last:
                    surv_all = surv_all * (1.0 - h_lam)

            if is_last:
                last_diag = diag
            elif return_all_grad_logits:
                aux_logits.append(self._decode(h))

        logits = self._decode(h)
        div_loss = torch.stack(div_losses).mean() if div_losses else None
        bal_loss = torch.stack(bal_losses).mean() if bal_losses else None
        pc_loss = torch.stack(pc_losses).mean() if pc_losses else None

        halt_kl_loss: Optional[torch.Tensor] = None
        halt_probs_out: Optional[torch.Tensor] = None
        if len(grad_halt_lambdas) >= 2:
            surv = torch.ones_like(grad_halt_lambdas[0])
            p_list: List[torch.Tensor] = []
            G = len(grad_halt_lambdas)
            for k, lam in enumerate(grad_halt_lambdas):
                if k < G - 1:
                    pk = surv * lam
                    surv = surv * (1.0 - lam)
                else:
                    pk = surv
                p_list.append(pk)
            p_stack = torch.stack(p_list, dim=0)

            rho = self.halt_prior_p
            q_vals = [((1.0 - rho) ** k) * rho for k in range(G - 1)]
            q_vals.append((1.0 - rho) ** (G - 1))
            q_prior = torch.tensor(q_vals, device=x.device, dtype=torch.float32).view(G, 1, 1, 1, 1)

            eps = 1e-6
            kl = (p_stack * ((p_stack + eps).log() - (q_prior + eps).log())).sum(dim=0)
            halt_kl_loss = kl.mean()
            halt_probs_out = p_stack.mean(dim=2)[..., -self.spec.target_len :, 0]

        if return_diagnostics:
            last_diag["mean_ponder_depth"] = exp_depth_num.mean(dim=(0, 2, 3)).detach()

        return ModelOutput(
            logits=logits,
            aux_logits=aux_logits,
            halt_probs=halt_probs_out,
            div_loss=div_loss,
            bal_loss=bal_loss,
            pc_loss=pc_loss,
            halt_kl_loss=halt_kl_loss,
            state=(h, m_bus, d_bus, z, apical_ctx, x_pre),
            diagnostics=last_diag,
        )


# ---------------------------------------------------------------------------
# Candidate 5: Direct-Stream Cortical-Column Transformer (CCLT-v3)
# ---------------------------------------------------------------------------

class DirectCorticalTransformer(nn.Module):
    """CCLT-v3: Zero-attenuation K-stream cortical manifold in full D-space.

    Fixes the three bottlenecks diagnosed empirically in Exp 1 & Exp 2:
      1. Eliminates the 40x w_in/w_out projection bottleneck: all K cortical
         columns live directly on a shared D-dimensional Pre-Norm manifold
         Z in R^{B x K x L x D}, initialized directly from X_pre + col_bias.
      2. Eliminates anti-consensus output penalties: diversity pressure (when
         enabled) acts on per-column LoRA circuit weights B_c, never banning
         Layer 5 consensus agreement on solved tokens.
      3. Combines heterogeneous inner timescales m_c, Bastos predictive-coding
         anchor error (e_c = u_anchor - u_hat_c), Larkum apical-basal gating
         from peer discrepancy, learned per-token update-damping gates (stopping
         T=16..64 overthinking), and DeepSeek mHC Birkhoff-polytope Sinkhorn
         lateral consensus (spectral norm == 1).
    """

    def __init__(
        self,
        spec: TaskSpec,
        dim: int,
        num_heads: int,
        ff_dim: int,
        num_cols: int,
        lora_rank: int,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        pc_rank: int = 32,
        d_lat: int = 128,
        lat_ff: int = 256,
        gate_hidden: int = 48,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.spec = spec
        self.dim = dim
        self.num_cols = num_cols
        self.inner_steps = tuple(int(m) for m in inner_steps)
        self.max_inner = max(self.inner_steps)

        self._active_per_tau: List[List[int]] = [
            [c for c, m in enumerate(self.inner_steps) if m > tau]
            for tau in range(self.max_inner)
        ]
        for tau, active in enumerate(self._active_per_tau):
            self.register_buffer(f"active_idx_{tau}", torch.tensor(active, dtype=torch.long), persistent=False)
        self.register_buffer("off_diag_mask", 1.0 - torch.eye(num_cols, dtype=torch.float32), persistent=False)

        # Shared Prelude & Coda in full D-space (matching LoopedTransformer1D width)
        self.embed = GridTaskEmbedding(spec, dim)
        self.prelude = TransformerBlock(dim, num_heads, ff_dim)
        self.coda = TransformerBlock(dim, num_heads, ff_dim)
        self.out_norm = RMSNorm(dim)
        self.head = nn.Linear(dim, spec.num_classes, bias=False)

        # Direct K-stream initialization bias
        self.col_bias = nn.Parameter(torch.randn(1, num_cols, 1, dim) * 0.02)

        # Shared thalamic anchor projection (zero-attenuation match to loop1d)
        self.anchor_norm = RMSNorm(dim)
        self.anchor_proj = nn.Linear(dim, dim, bias=False)
        self.inj_scale = nn.Parameter(torch.full((num_cols,), 0.5))

        # Per-column low-rank top-down predictor (L5/6 -> L4) & apical coincidence gate (L1)
        self.z_read_norm = RMSNorm(dim)
        self.pred_A = nn.Parameter(torch.empty(num_cols, dim, pc_rank))
        self.pred_B = nn.Parameter(torch.empty(num_cols, pc_rank, dim))
        self.apical_norm = RMSNorm(dim)
        self.apical_A = nn.Parameter(torch.empty(num_cols, dim, pc_rank))
        self.apical_B = nn.Parameter(torch.empty(num_cols, pc_rank, dim))
        self.pc_scale = 1.0 / math.sqrt(pc_rank)

        # 1-layer shared canonical microcircuit + high-rank per-column specialization LoRA
        self.canon = CanonicalColumnLayer(num_cols, dim, num_heads, ff_dim, lora_rank)

        # Per-token, per-column damped update gate (lets solved cells contract cleanly at T=32..64)
        self.damp_w = nn.Parameter(torch.empty(num_cols, 2 * dim, 1))
        self.damp_b = nn.Parameter(torch.full((1, num_cols, 1, 1), 1.5))  # sigmoid(1.5) ~= 0.82 at init

        # mHC Birkhoff-polytope Sinkhorn lateral consensus directly in D-space
        self.lateral_mixer = SinkhornLateralMixer(num_cols, dim, d_lat=d_lat, ff_dim=lat_ff)
        with torch.no_grad():
            self.lateral_mixer.eye_bias.fill_(2.0)

        # Layer 5 Consensus Vote Gate (direct weighted vote over Z_1..Z_K, zero bottleneck!)
        self.vote_norm = RMSNorm(dim)
        self.vote_w1 = nn.Parameter(torch.empty(num_cols, dim, gate_hidden))
        self.vote_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.vote_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.pred_A, std=0.02)
        nn.init.normal_(self.pred_B, std=0.005)    # Near-zero at init -> zero attenuation of anchor
        nn.init.normal_(self.apical_A, std=0.02)
        nn.init.normal_(self.apical_B, std=0.005)  # Near-zero at init -> unity apical gain at step 0
        nn.init.normal_(self.damp_w, std=0.02)
        nn.init.normal_(self.vote_w1, std=0.02)
        nn.init.normal_(self.vote_w2, std=0.02)

    def _circuit_diversity_loss(self) -> torch.Tensor:
        """Encourage orthogonal per-column LoRA circuits (without banning Layer 5 output consensus)."""
        K = self.num_cols
        if K <= 1:
            return self.col_bias.new_zeros(())
        losses = []
        for lora in (self.canon.qkv, self.canon.proj, self.canon.w_gate, self.canon.w_up, self.canon.w_out):
            b_flat = F.normalize(lora.B.float().reshape(K, -1), dim=-1, eps=1e-6)
            sim = torch.matmul(b_flat, b_flat.T)
            losses.append((sim.pow(2) * self.off_diag_mask).sum() / (K * (K - 1)))
        return torch.stack(losses).mean()

    def _outer_tick(
        self,
        z: torch.Tensor,
        apical_ctx: torch.Tensor,
        x_pre: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, K, seqlen, dim = z.shape
        device = z.device
        compute_dtype = _active_dtype(z)

        # Shared thalamic anchor signal in D-space
        u_base = self.anchor_proj(self.anchor_norm(x_pre)).to(compute_dtype)  # (B, L, D)

        # Layer 1 apical coincidence gain from previous tick's lateral peer discrepancy
        ap_n = self.apical_norm(apical_ctx).to(compute_dtype)
        ap_mid = torch.einsum("bklf,kfr->bklr", ap_n, self.apical_A.to(compute_dtype))
        ap_out = torch.einsum("bklr,krd->bkld", ap_mid, self.apical_B.to(compute_dtype)) * self.pc_scale
        apical_gain = 1.0 + torch.tanh(ap_out)  # (B, K, L, D) in (0, 2)

        # Heterogeneous local columnar recurrence (unbroken Pre-Norm highway in Z)
        z_cols = [z[:, c] for c in range(K)]
        deltas_for_diag: List[Optional[torch.Tensor]] = [None] * K
        pc_losses: List[torch.Tensor] = []
        err_norms: List[torch.Tensor] = []
        damp_vals: List[torch.Tensor] = []

        for tau in range(self.max_inner):
            active = self._active_per_tau[tau]
            active_idx = getattr(self, f"active_idx_{tau}")
            z_act = torch.stack([z_cols[c] for c in active], dim=1)  # (B, K_act, L, D)
            gain_act = apical_gain.index_select(1, active_idx)

            # L5/6 top-down prediction of thalamic anchor -> L2/3 prediction error
            zn = self.z_read_norm(z_act).to(compute_dtype)
            p_a = self.pred_A.index_select(0, active_idx).to(compute_dtype)
            p_b = self.pred_B.index_select(0, active_idx).to(compute_dtype)
            u_hat = torch.einsum("bklr,krd->bkld", torch.einsum("bklf,kfr->bklr", zn, p_a), p_b) * self.pc_scale

            u_exp = u_base.unsqueeze(1) + self.col_bias.index_select(1, active_idx).to(compute_dtype)
            pred_err = u_exp - u_hat
            pc_losses.append((u_exp.detach().float() - u_hat.float()).pow(2).mean())
            if return_diagnostics and tau == 0:
                err_norms.append(pred_err.float().norm(dim=-1).mean(dim=(0, 2)))

            # Multiplicative apical-basal coincidence modulation injected directly into Z
            inj = self.inj_scale.index_select(0, active_idx).to(z_act.dtype).view(1, len(active), 1, 1)
            z_in = z_act + inj * (gain_act * pred_err).to(z_act.dtype)

            # Canonical microcircuit + per-column rank-r LoRA
            z_prop = self.canon(z_in, active_idx)
            delta = z_prop - z_in.to(z_prop.dtype)

            # Per-token damped update gate (lets converged cells freeze cleanly at deep T)
            damp_in = torch.cat(
                [self.z_read_norm(z_act).to(compute_dtype), self.z_read_norm(delta).to(compute_dtype)],
                dim=-1,
            )
            dw = self.damp_w.index_select(0, active_idx).to(compute_dtype)
            db = self.damp_b.index_select(1, active_idx).to(compute_dtype)
            u_gate = torch.sigmoid(torch.einsum("bklf,kfo->bklo", damp_in, dw) + db).to(delta.dtype)
            if return_diagnostics and tau == 0:
                damp_vals.append(u_gate.float().mean(dim=(0, 2, 3)))

            z_next = z_act.to(delta.dtype) + u_gate * delta
            for i, c in enumerate(active):
                z_cols[c] = z_next[:, i]
                if return_diagnostics and tau == 0:
                    deltas_for_diag[c] = delta[:, i].detach()

        z = torch.stack(z_cols, dim=1)
        pc_loss = torch.stack(pc_losses).mean()

        alive_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=device, dtype=z.dtype).view(1, K, 1, 1)
            z = z * alive_mask

        # mHC Birkhoff-polytope lateral consensus directly in D-space
        z, apical_next, m_mat = self.lateral_mixer(z, lesion_columns=lesion_columns)
        if alive_mask is not None:
            z = z * alive_mask
            apical_next = apical_next * alive_mask

        # Layer 5 direct confidence-weighted consensus readout (zero w_out bottleneck!)
        z_dtype = _active_dtype(z)
        zv = self.vote_norm(z).to(z_dtype)
        vh = F.silu(torch.einsum("bklf,kfh->bklh", zv, self.vote_w1.to(z_dtype)) + self.vote_b1.to(z_dtype))
        v_logits = torch.einsum("bklh,kho->bklo", vh, self.vote_w2.to(z_dtype)).float()
        if lesion_columns:
            for c in lesion_columns:
                v_logits[:, c, :, :] = -1e9
        gates = F.softmax(v_logits, dim=1).to(z.dtype)  # (B, K, L, 1)
        h_consensus = (gates * z).sum(dim=1)  # (B, L, D)

        g_mean = gates.float().mean(dim=(0, 2, 3))
        bal_loss = K * g_mean.pow(2).sum() - 1.0

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            eps = 1e-8
            g_prob = gates.float().clamp(min=eps)
            gate_ent = -(g_prob * g_prob.log()).sum(dim=1).mean()
            diag["mean_gates"] = g_mean.detach()
            diag["gate_entropy"] = gate_ent.detach()
            diag["lateral_attn"] = m_mat.float().mean(dim=(0, 1)).detach()
            if all(d is not None for d in deltas_for_diag):
                d_stack = torch.stack([d for d in deltas_for_diag if d is not None], dim=1).float()
                dn = F.normalize(d_stack, dim=-1, eps=1e-6)
                cos_mat = torch.einsum("bkld,bjld->blkj", dn, dn)
                diag["col_cos_sim"] = cos_mat.mean(dim=(0, 1)).detach()
            if err_norms:
                diag["pred_err_norm"] = err_norms[0].detach()
            if damp_vals:
                diag["infiloop_gamma"] = damp_vals[0].mean().detach()

        return z, apical_next, h_consensus, bal_loss, pc_loss, diag

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        h_coda, _ = self.coda(h)
        return self.head(self.out_norm(h_coda[:, -self.spec.target_len :, :]))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 6,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        assert num_loops >= 1
        if init_state is None:
            x0 = self.embed(x)
            x_pre, _ = self.prelude(x0)
            z = x_pre.unsqueeze(1) + self.col_bias.to(x_pre.dtype)
            apical_ctx = torch.zeros_like(z)
        else:
            z, apical_ctx, x_pre = init_state

        if bptt_steps is None or not self.training:
            no_grad_loops = 0
        else:
            no_grad_loops = max(0, num_loops - bptt_steps)

        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    z, apical_ctx, _, _, _, _ = self._outer_tick(
                        z, apical_ctx, x_pre, lesion_columns=lesion_columns
                    )
            z = z.detach()
            apical_ctx = apical_ctx.detach()

        aux_logits: List[torch.Tensor] = []
        bal_losses: List[torch.Tensor] = []
        pc_losses: List[torch.Tensor] = []
        last_diag: Dict[str, torch.Tensor] = {}
        h_consensus = x_pre

        grad_loops = num_loops - no_grad_loops
        for step_idx in range(grad_loops):
            is_last = step_idx == grad_loops - 1
            z, apical_ctx, h_consensus, b_loss, p_loss, diag = self._outer_tick(
                z,
                apical_ctx,
                x_pre,
                lesion_columns=lesion_columns,
                return_diagnostics=(return_diagnostics and is_last),
            )
            bal_losses.append(b_loss)
            pc_losses.append(p_loss)
            if is_last:
                last_diag = diag
            elif return_all_grad_logits:
                aux_logits.append(self._decode(h_consensus))

        logits = self._decode(h_consensus)
        div_loss = self._circuit_diversity_loss()
        bal_loss = torch.stack(bal_losses).mean() if bal_losses else None
        pc_loss = torch.stack(pc_losses).mean() if pc_losses else None

        return ModelOutput(
            logits=logits,
            aux_logits=aux_logits,
            div_loss=div_loss,
            bal_loss=bal_loss,
            pc_loss=pc_loss,
            state=(z, apical_ctx, x_pre),
            diagnostics=last_diag,
        )


# ---------------------------------------------------------------------------
# Candidate 6: Branched Cortical-Column Transformer (CCLT-v4)
# ---------------------------------------------------------------------------

class CorticalBranchTransformer(nn.Module):
    """CCLT-v4: Un-attenuated Main 1D Loop Path + K Independent Looping Cortical Branches.

    Directly implements the biological motif of parallel specialized cortical
    columns branching off a shared thalamocortical trunk:
      - Main Path (D_main, 2-layer Pre-Norm core): full-strength baseline loop
        with zero bottleneck attenuation.
      - K Independent Cortical Branches (d_b, 100% independent weights per branch):
        fork off H, maintain private persistent working memory z_c, run
        heterogeneous local recurrence m_c=(1,1,2,2) with apical peer discrepancy
        injection, reconcile via DeepSeek mHC Birkhoff-polytope Sinkhorn lateral
        mixing (spectral norm == 1), and write confidence-gated consensus back
        onto the Main Path H.
    """

    def __init__(
        self,
        spec: TaskSpec,
        d_main: int,
        main_heads: int,
        main_ff: int,
        num_cols: int,
        d_b: int,
        b_heads: int,
        b_ff: int,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        d_lat: int = 64,
        lat_ff: int = 384,
        gate_hidden: int = 48,
        use_lateral: bool = True,
        stateless_branches: bool = False,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.spec = spec
        self.d_main = d_main
        self.num_cols = num_cols
        self.d_b = d_b
        self.inner_steps = tuple(int(m) for m in inner_steps)
        self.max_inner = max(self.inner_steps)
        self.use_lateral = use_lateral
        self.stateless_branches = stateless_branches

        # Shared Prelude, Main 2-layer recurrent trunk, and Coda
        self.embed = GridTaskEmbedding(spec, d_main)
        self.prelude = TransformerBlock(d_main, main_heads, main_ff)
        self.main_core1 = TransformerBlock(d_main, main_heads, main_ff)
        self.main_core2 = TransformerBlock(d_main, main_heads, main_ff)
        self.coda = TransformerBlock(d_main, main_heads, main_ff)
        self.out_norm = RMSNorm(d_main)
        self.head = nn.Linear(d_main, spec.num_classes, bias=False)

        # Main path anchor injection (Pre-Norm, identical to LoopedTransformer1D)
        self.anchor_norm = RMSNorm(d_main)
        self.anchor_proj = nn.Linear(d_main, d_main, bias=False)
        self.main_inj = nn.Parameter(torch.tensor(0.5))
        self.main_step = nn.Parameter(torch.tensor(1.0))

        # K genuinely independent cortical branch microcircuits (impossible to collapse to clones!)
        self.bus_read_norm = RMSNorm(d_main)
        self.branch_blocks = nn.ModuleList([TransformerBlock(d_b, b_heads, b_ff) for _ in range(num_cols)])
        self.w_down = nn.Parameter(torch.empty(num_cols, d_main, d_b))
        self.w_up = nn.Parameter(torch.empty(num_cols, d_b, d_main))
        self.branch_anc_scale = nn.Parameter(torch.full((num_cols,), 0.5))
        self.branch_u_scale = nn.Parameter(torch.full((num_cols,), 0.5))
        self.branch_apical_scale = nn.Parameter(torch.full((num_cols,), 0.25))
        self.branch_step_scale = nn.Parameter(torch.ones(num_cols))

        # mHC Birkhoff-polytope Sinkhorn lateral consensus across the K branches
        self.lateral_mixer = (
            SinkhornLateralMixer(num_cols, d_b, d_lat=d_lat, ff_dim=lat_ff) if use_lateral else None
        )
        if self.lateral_mixer is not None:
            with torch.no_grad():
                self.lateral_mixer.eye_bias.fill_(1.5)

        # Layer 5 Confidence-Gated Writeback from branches onto Main Path H
        self.z_write_norm = RMSNorm(d_b)
        self.gate_w1 = nn.Parameter(torch.empty(num_cols, d_b + d_main, gate_hidden))
        self.gate_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.gate_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))
        self.branch_write_scale = nn.Parameter(torch.tensor(1.0))

        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
        # Full-strength fan-in scaled projections so branches carry crisp gradients from step 0
        nn.init.normal_(self.w_down, std=self.d_main ** -0.5)
        nn.init.normal_(self.w_up, std=0.5 * (self.d_b ** -0.5))
        nn.init.normal_(self.gate_w1, std=0.02)
        nn.init.normal_(self.gate_w2, std=0.02)

    def _outer_tick(
        self,
        h: torch.Tensor,
        x_pre: torch.Tensor,
        z: torch.Tensor,
        apical_ctx: torch.Tensor,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        bsz, seqlen, _ = h.shape
        device = h.device
        K = self.num_cols
        compute_dtype = _active_dtype(h)

        # 1. Main 1D Path Refinement (zero-attenuation Pre-Norm trunk)
        anc = self.anchor_proj(self.anchor_norm(x_pre))
        h_in = h + self.main_inj.to(h.dtype) * anc.to(h.dtype)
        h_mid, _ = self.main_core1(h_in)
        h_core, _ = self.main_core2(h_mid)
        h_main_delta = self.main_step.to(h.dtype) * (h_core - h_in)

        # 2. Parallel Independent Cortical Branches forking off H
        h_read = self.bus_read_norm(h).to(compute_dtype)
        a_read = self.anchor_norm(x_pre).to(compute_dtype)
        # Per-branch thalamic drive u_c = W_down_c(norm(H) + s_c * norm(X_pre))
        h_proj = torch.einsum("bld,kdc->bklc", h_read, self.w_down.to(compute_dtype))
        a_proj = torch.einsum("bld,kdc->bklc", a_read, self.w_down.to(compute_dtype))
        u_all = h_proj + self.branch_anc_scale.to(compute_dtype).view(1, K, 1, 1) * a_proj
        if self.stateless_branches:
            z = h_proj.to(z.dtype)

        z_next_list: List[torch.Tensor] = []
        branch_deltas_diag: List[torch.Tensor] = []
        for c in range(K):
            zc = z[:, c]
            uc = u_all[:, c].to(zc.dtype)
            ac = apical_ctx[:, c].to(zc.dtype)
            u_sc = self.branch_u_scale[c].to(zc.dtype)
            ap_sc = self.branch_apical_scale[c].to(zc.dtype)
            st_sc = self.branch_step_scale[c].to(zc.dtype)
            z_start = zc
            for _ in range(self.inner_steps[c]):
                z_in = zc + u_sc * uc + ap_sc * ac
                z_out, _ = self.branch_blocks[c](z_in)
                zc = zc + st_sc * (z_out - z_in)
            z_next_list.append(zc)
            if return_diagnostics:
                branch_deltas_diag.append((zc - z_start).detach())

        z = torch.stack(z_next_list, dim=1)  # (B, K, L, d_b)

        alive_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=device, dtype=z.dtype).view(1, K, 1, 1)
            z = z * alive_mask

        # 3. mHC Birkhoff-Polytope Lateral Voting across the K branches (optional for ablation)
        if self.lateral_mixer is not None:
            z, apical_next, m_mat = self.lateral_mixer(z, lesion_columns=lesion_columns)
        else:
            apical_next = torch.zeros_like(z)
            m_mat = torch.eye(K, device=device, dtype=torch.float32).view(1, 1, K, K)
        if alive_mask is not None:
            z = z * alive_mask
            apical_next = apical_next * alive_mask

        # 4. Layer 5 Confidence-Gated Writeback onto Main Path H
        z_dtype = _active_dtype(z)
        z_norm = self.z_write_norm(z).to(z_dtype)
        delta_b = torch.einsum("bklc,kcd->bkld", z_norm, self.w_up.to(z_dtype))

        h_exp = h_read.to(z_dtype).unsqueeze(1).expand(-1, K, -1, -1)
        gate_in = torch.cat([z_norm, h_exp], dim=-1)
        g_hid = F.silu(
            torch.einsum("bklf,kfh->bklh", gate_in, self.gate_w1.to(z_dtype)) + self.gate_b1.to(z_dtype)
        )
        gate_logits = torch.einsum("bklh,kho->bklo", g_hid, self.gate_w2.to(z_dtype)).float()
        if lesion_columns and len(lesion_columns) < K:
            for c in lesion_columns:
                gate_logits[:, c, :, :] = -1e9
        gates = F.softmax(gate_logits, dim=1).type_as(delta_b)
        if alive_mask is not None:
            gates = gates * alive_mask.to(gates.dtype)
            delta_b = delta_b * alive_mask.to(delta_b.dtype)

        branch_agg = (gates * delta_b).sum(dim=1)
        h_next = h + h_main_delta + self.branch_write_scale.to(h.dtype) * branch_agg.to(h.dtype)

        g_mean = gates.float().mean(dim=(0, 2, 3))
        bal_loss = K * g_mean.pow(2).sum() - 1.0

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            eps = 1e-8
            g_prob = gates.float().clamp(min=eps)
            gate_ent = -(g_prob * g_prob.log()).sum(dim=1).mean()
            diag["mean_gates"] = g_mean.detach()
            diag["gate_entropy"] = gate_ent.detach()
            diag["lateral_attn"] = m_mat.float().mean(dim=(0, 1)).detach()
            # Measure cosine similarity of branch Layer 5 contributions delta_b (observational, not penalized!)
            dn = F.normalize(delta_b.float(), dim=-1, eps=1e-6)
            cos_mat = torch.einsum("bkld,bjld->blkj", dn, dn)
            diag["col_cos_sim"] = cos_mat.mean(dim=(0, 1)).detach()
            # Ratio of branch update norm vs main-path update norm (checks if branches are actually used!)
            main_n = h_main_delta.float().norm(dim=-1).mean()
            br_n = (self.branch_write_scale.float() * branch_agg.float()).norm(dim=-1).mean()
            diag["infiloop_gamma"] = (br_n / (main_n + br_n + 1e-6)).detach()

        return h_next, z, apical_next, bal_loss, diag

    def _decode(self, h: torch.Tensor) -> torch.Tensor:
        h_coda, _ = self.coda(h)
        return self.head(self.out_norm(h_coda[:, -self.spec.target_len :, :]))

    def forward(
        self,
        x: torch.Tensor,
        num_loops: int = 6,
        bptt_steps: Optional[int] = None,
        return_all_grad_logits: bool = False,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
        init_state: Any = None,
    ) -> ModelOutput:
        assert num_loops >= 1
        if init_state is None:
            x0 = self.embed(x)
            x_pre, _ = self.prelude(x0)
            h = x_pre
            compute_dtype = _active_dtype(h)
            z = torch.einsum(
                "bld,kdc->bklc", self.bus_read_norm(x_pre).to(compute_dtype), self.w_down.to(compute_dtype)
            ).to(h.dtype)
            apical_ctx = torch.zeros_like(z)
        else:
            h, z, apical_ctx, x_pre = init_state

        if bptt_steps is None or not self.training:
            no_grad_loops = 0
        else:
            no_grad_loops = max(0, num_loops - bptt_steps)

        if no_grad_loops > 0:
            with torch.no_grad():
                for _ in range(no_grad_loops):
                    h, z, apical_ctx, _, _ = self._outer_tick(
                        h, x_pre, z, apical_ctx, lesion_columns=lesion_columns
                    )
            h = h.detach()
            z = z.detach()
            apical_ctx = apical_ctx.detach()

        aux_logits: List[torch.Tensor] = []
        bal_losses: List[torch.Tensor] = []
        last_diag: Dict[str, torch.Tensor] = {}

        grad_loops = num_loops - no_grad_loops
        for step_idx in range(grad_loops):
            is_last = step_idx == grad_loops - 1
            h, z, apical_ctx, b_loss, diag = self._outer_tick(
                h,
                x_pre,
                z,
                apical_ctx,
                lesion_columns=lesion_columns,
                return_diagnostics=(return_diagnostics and is_last),
            )
            bal_losses.append(b_loss)
            if is_last:
                last_diag = diag
            elif return_all_grad_logits:
                aux_logits.append(self._decode(h))

        logits = self._decode(h)
        bal_loss = torch.stack(bal_losses).mean() if bal_losses else None

        return ModelOutput(
            logits=logits,
            aux_logits=aux_logits,
            bal_loss=bal_loss,
            state=(h, z, apical_ctx, x_pre),
            diagnostics=last_diag,
        )


# ---------------------------------------------------------------------------
# Iso-Parameter Factory
# ---------------------------------------------------------------------------

def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_model(
    arch: str,
    spec: TaskSpec,
    size: str = "base",
    inner_steps: Sequence[int] = (1, 1, 2, 2),
    use_lateral: bool = True,
    stateless_branches: bool = False,
) -> nn.Module:
    """Build one of {'standard', 'loop1d', 'cclt', 'cclt_pc', 'cclt_v3', 'cclt_v4'} matched to equal parameter budget."""
    if size not in {"tiny", "base"}:
        raise ValueError(f"Unknown size preset: {size}")

    if arch == "standard":
        if size == "tiny":
            return StandardTransformer(spec, dim=128, depth=8, num_heads=4, ff_dim=320)
        return StandardTransformer(spec, dim=288, depth=12, num_heads=6, ff_dim=768)

    if arch == "loop1d":
        if size == "tiny":
            return LoopedTransformer1D(spec, dim=192, num_heads=6, ff_dim=400)
        return LoopedTransformer1D(spec, dim=512, num_heads=8, ff_dim=1216)

    if arch == "cclt":
        num_cols = len(inner_steps)
        if size == "tiny":
            return CorticalColumnTransformer(
                spec=spec,
                d_bus=144,
                bus_heads=4,
                bus_ff=384,
                num_cols=num_cols,
                d_col=120,
                col_heads=4,
                col_ff=300,
                lora_rank=16,
                inner_steps=inner_steps,
                gate_hidden=48,
            )
        return CorticalColumnTransformer(
            spec=spec,
            d_bus=384,
            bus_heads=6,
            bus_ff=1024,
            num_cols=num_cols,
            d_col=336,
            col_heads=8,
            col_ff=928,
            lora_rank=48,
            inner_steps=inner_steps,
            gate_hidden=128,
        )

    if arch == "cclt_pc":
        num_cols = len(inner_steps)
        if size == "tiny":
            return CorticalColumnPCTransformer(
                spec=spec,
                d_bus=144,
                bus_heads=4,
                bus_ff=384,
                num_cols=num_cols,
                d_col=144,
                col_heads=4,
                col_ff=384,
                lora_rank=20,
                inner_steps=inner_steps,
                gate_hidden=48,
                d_lat=64,
                lat_ff=192,
            )
        return CorticalColumnPCTransformer(
            spec=spec,
            d_bus=384,
            bus_heads=6,
            bus_ff=1024,
            num_cols=num_cols,
            d_col=432,
            col_heads=8,
            col_ff=1120,
            lora_rank=48,
            inner_steps=inner_steps,
            gate_hidden=128,
            d_lat=128,
            lat_ff=512,
        )

    if arch == "cclt_v3":
        num_cols = len(inner_steps)
        if size == "tiny":
            return DirectCorticalTransformer(
                spec=spec,
                dim=192,
                num_heads=6,
                ff_dim=384,
                num_cols=num_cols,
                lora_rank=18,
                inner_steps=inner_steps,
                pc_rank=16,
                d_lat=64,
                lat_ff=128,
                gate_hidden=32,
            )
        return DirectCorticalTransformer(
            spec=spec,
            dim=512,
            num_heads=8,
            ff_dim=1216,
            num_cols=num_cols,
            lora_rank=64,
            inner_steps=inner_steps,
            pc_rank=32,
            d_lat=128,
            lat_ff=256,
            gate_hidden=32,
        )

    if arch == "cclt_v4":
        num_cols = len(inner_steps)
        if size == "tiny":
            return CorticalBranchTransformer(
                spec=spec,
                d_main=144,
                main_heads=4,
                main_ff=352,
                num_cols=num_cols,
                d_b=96,
                b_heads=4,
                b_ff=224,
                inner_steps=inner_steps,
                d_lat=32,
                lat_ff=128,
                gate_hidden=24,
                use_lateral=use_lateral,
                stateless_branches=stateless_branches,
            )
        return CorticalBranchTransformer(
            spec=spec,
            d_main=384,
            main_heads=6,
            main_ff=1088,
            num_cols=num_cols,
            d_b=256,
            b_heads=4,
            b_ff=672,
            inner_steps=inner_steps,
            d_lat=64,
            lat_ff=384,
            gate_hidden=48,
            use_lateral=use_lateral,
            stateless_branches=stateless_branches,
        )

    raise ValueError(f"Unknown arch: {arch}")
