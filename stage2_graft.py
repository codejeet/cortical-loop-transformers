"""Stage 2: Grafting a Cortical-Column Looped Side-Car (CCLT-v4) onto a Frozen Pretrained LLM.

Uses already-cached Qwen/Qwen3-1.7B (zero extra model download, ~3.4 GB BF16 VRAM)
and a zero-disk procedural Latent Multi-Variable Binding & Modular Reasoning task
(no explicit Chain-of-Thought tokens — forces genuine latent reasoning inside the
middle-layer recurrent side-car).

Compares three conditions on the RTX 5090:
  1. frozen   — Untouched Qwen3-1.7B baseline (zero-shot / LoRA-free reference)
  2. loop1d   — Iso-parameter (~18M trainable) 1D causal looped middle-layer side-car
  3. cclt_v4  — Iso-parameter (~18M trainable) Cortical-Column side-car with:
                * K=4 genuinely independent causal looping branches
                * Persistent private working memory z_c across outer ticks
                * Heterogeneous inner timescales m_c=(1, 1, 2, 2)
                * Bounded DeepSeek mHC Birkhoff-polytope Sinkhorn lateral voting
                * Confidence-gated ReZero writeback (starts at 100% intact pretrained LLM)
                * Per-column lesion study hooks
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from models import RMSNorm, SinkhornLateralMixer, SwiGLU, _active_dtype


# ---------------------------------------------------------------------------
# Causal Transformer Block (strictly causal for autoregressive LLMs)
# ---------------------------------------------------------------------------

class CausalBlock(nn.Module):
    def __init__(self, dim: int, num_heads: int, ff_dim: int):
        super().__init__()
        assert dim % num_heads == 0
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, ff_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        bsz, seqlen, dim = x.shape
        qkv = self.qkv(self.norm1(x)).view(bsz, seqlen, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, dim)
        x = x + self.proj(out)
        x = x + self.mlp(self.norm2(x))
        return x


# ---------------------------------------------------------------------------
# Iso-Parameter Middle-Layer Side-Cars (~18M trainable params for D=2048)
# ---------------------------------------------------------------------------

class Loop1DSidecar(nn.Module):
    """Iso-parameter 1D causal looped side-car grafted at an LLM's middle layer."""

    def __init__(self, d_llm: int, d_mid: int = 768, num_heads: int = 12, ff_dim: int = 2048):
        super().__init__()
        self.d_llm = d_llm
        self.d_mid = d_mid
        self.in_norm = RMSNorm(d_llm)
        self.down = nn.Linear(d_llm, d_mid, bias=False)
        self.core1 = CausalBlock(d_mid, num_heads, ff_dim)
        self.core2 = CausalBlock(d_mid, num_heads, ff_dim)
        self.inj_scale = nn.Parameter(torch.tensor(0.5))
        self.out_norm = RMSNorm(d_mid)
        self.up = nn.Linear(d_mid, d_llm, bias=False)
        # ControlNet/LoRA-style near-zero up-projection keeps frozen LLM intact at step 0 without scalar LR bottleneck
        self.rezero = nn.Parameter(torch.tensor(1.0))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.down.weight, std=d_llm ** -0.5)
        nn.init.normal_(self.up.weight, std=1e-3)

    def forward(
        self,
        h_llm: torch.Tensor,
        num_loops: int = 4,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        x0 = self.down(self.in_norm(h_llm))
        z = x0
        for _ in range(num_loops):
            z_in = z + self.inj_scale.to(z.dtype) * x0
            z_out = self.core2(self.core1(z_in))
            z = z + (z_out - z_in)
        delta = self.up(self.out_norm(z))
        h_out = h_llm + self.rezero.to(h_llm.dtype) * delta.to(h_llm.dtype)
        return h_out, None, {}


class CorticalBranchSidecar(nn.Module):
    """CCLT-v4 Cortical-Column Side-Car grafted at an LLM's middle layer.

    Carries over every causally validated Stage 1 finding:
      - K=4 genuinely independent causal looping cortical branches
      - Persistent branch working memory z_c across outer ticks
      - Heterogeneous inner timescales m_c=(1, 1, 2, 2)
      - Bounded DeepSeek mHC Birkhoff-polytope Sinkhorn lateral voting
      - Confidence-gated ReZero writeback back onto the frozen LLM residual stream
    """

    def __init__(
        self,
        d_llm: int,
        num_cols: int = 4,
        d_b: int = 384,
        b_heads: int = 6,
        b_ff: int = 1024,
        inner_steps: Sequence[int] = (1, 1, 2, 2),
        d_lat: int = 96,
        lat_ff: int = 512,
        gate_hidden: int = 64,
    ):
        super().__init__()
        assert len(inner_steps) == num_cols
        self.d_llm = d_llm
        self.num_cols = num_cols
        self.d_b = d_b
        self.inner_steps = tuple(int(m) for m in inner_steps)

        self.in_norm = RMSNorm(d_llm)
        self.w_down = nn.Parameter(torch.empty(num_cols, d_llm, d_b))
        self.branch_blocks = nn.ModuleList([CausalBlock(d_b, b_heads, b_ff) for _ in range(num_cols)])
        self.branch_u_scale = nn.Parameter(torch.full((num_cols,), 0.5))
        self.branch_apical_scale = nn.Parameter(torch.full((num_cols,), 0.25))
        self.branch_step_scale = nn.Parameter(torch.ones(num_cols))

        self.lateral_mixer = SinkhornLateralMixer(num_cols, d_b, d_lat=d_lat, ff_dim=lat_ff)
        with torch.no_grad():
            self.lateral_mixer.eye_bias.fill_(1.5)

        self.z_write_norm = RMSNorm(d_b)
        self.w_up = nn.Parameter(torch.empty(num_cols, d_b, d_llm))
        self.gate_w1 = nn.Parameter(torch.empty(num_cols, d_b, gate_hidden))
        self.gate_b1 = nn.Parameter(torch.zeros(1, num_cols, 1, gate_hidden))
        self.gate_w2 = nn.Parameter(torch.empty(num_cols, gate_hidden, 1))
        # ControlNet/LoRA-style near-zero w_up keeps frozen LLM intact at step 0 without scalar LR bottleneck
        self.rezero = nn.Parameter(torch.tensor(1.0))

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, std=0.02)
        nn.init.normal_(self.w_down, std=d_llm ** -0.5)
        nn.init.normal_(self.w_up, std=1e-3)
        nn.init.normal_(self.gate_w1, std=0.02)
        nn.init.normal_(self.gate_w2, std=0.02)

    def forward(
        self,
        h_llm: torch.Tensor,
        num_loops: int = 4,
        lesion_columns: Optional[Set[int]] = None,
        return_diagnostics: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Dict[str, torch.Tensor]]:
        bsz, seqlen, _ = h_llm.shape
        device = h_llm.device
        K = self.num_cols
        compute_dtype = _active_dtype(h_llm)

        h_norm = self.in_norm(h_llm).to(compute_dtype)
        u_all = torch.einsum("bld,kdc->bklc", h_norm, self.w_down.to(compute_dtype))
        z = u_all
        apical_ctx = torch.zeros_like(z)

        alive_mask: Optional[torch.Tensor] = None
        if lesion_columns:
            alive_list = [0.0 if c in lesion_columns else 1.0 for c in range(K)]
            alive_mask = torch.tensor(alive_list, device=device, dtype=z.dtype).view(1, K, 1, 1)

        m_mat = None
        for _ in range(num_loops):
            z_next_list = []
            for c in range(K):
                zc = z[:, c]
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

        z_dtype = _active_dtype(z)
        z_norm = self.z_write_norm(z).to(z_dtype)
        delta_b = torch.einsum("bklc,kcd->bkld", z_norm, self.w_up.to(z_dtype))

        g_hid = F.silu(
            torch.einsum("bklf,kfh->bklh", z_norm, self.gate_w1.to(z_dtype)) + self.gate_b1.to(z_dtype)
        )
        gate_logits = torch.einsum("bklh,kho->bklo", g_hid, self.gate_w2.to(z_dtype)).float()
        if lesion_columns and len(lesion_columns) < K:
            for c in lesion_columns:
                gate_logits[:, c, :, :] = -1e9
        gates = F.softmax(gate_logits, dim=1).type_as(delta_b)
        if alive_mask is not None:
            gates = gates * alive_mask.to(gates.dtype)
            delta_b = delta_b * alive_mask.to(delta_b.dtype)

        agg = (gates * delta_b).sum(dim=1)
        h_out = h_llm + self.rezero.to(h_llm.dtype) * agg.to(h_llm.dtype)

        g_mean = gates.float().mean(dim=(0, 2, 3))
        bal_loss = K * g_mean.pow(2).sum() - 1.0

        diag: Dict[str, torch.Tensor] = {}
        if return_diagnostics:
            diag["mean_gates"] = g_mean.detach()
            diag["rezero"] = self.rezero.detach().float()
            dn = F.normalize(delta_b.float(), dim=-1, eps=1e-6)
            diag["col_cos_sim"] = torch.einsum("bkld,bjld->blkj", dn, dn).mean(dim=(0, 1)).detach()
            if m_mat is not None:
                diag["lateral_attn"] = m_mat.float().mean(dim=(0, 1)).detach()

        return h_out, bal_loss, diag


class GraftedLayerWrapper(nn.Module):
    """Wraps a frozen HF DecoderLayer and applies a cortical/looped side-car to its output."""

    def __init__(self, orig_layer: nn.Module, sidecar: nn.Module):
        super().__init__()
        self.orig_layer = orig_layer
        self.sidecar = sidecar
        self.num_loops: int = 4
        self.lesion_columns: Optional[Set[int]] = None
        self.return_diagnostics: bool = False
        self.last_bal_loss: Optional[torch.Tensor] = None
        self.last_diagnostics: Dict[str, torch.Tensor] = {}

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        out = self.orig_layer(*args, **kwargs)
        if isinstance(out, tuple):
            h = out[0]
            h_new, bal, diag = self.sidecar(
                h,
                num_loops=self.num_loops,
                lesion_columns=self.lesion_columns,
                return_diagnostics=self.return_diagnostics,
            )
            self.last_bal_loss = bal
            self.last_diagnostics = diag
            return (h_new,) + out[1:]
        h_new, bal, diag = self.sidecar(
            out,
            num_loops=self.num_loops,
            lesion_columns=self.lesion_columns,
            return_diagnostics=self.return_diagnostics,
        )
        self.last_bal_loss = bal
        self.last_diagnostics = diag
        return h_new


# ---------------------------------------------------------------------------
# Zero-Disk Latent Multi-Variable Binding & Modular Reasoning Task (No CoT!)
# ---------------------------------------------------------------------------

def sample_state_tracking_example(rng: random.Random, num_ops: int) -> Tuple[str, str]:
    """4-register parallel symbolic state-tracking problem (no Chain-of-Thought allowed).

    Registers A, B, C, D hold digits 0..9 and undergo `num_ops` coupled operations
    (swap, inc, dec, copy). Direct 1-digit answer immediately after '='.
    """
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


def sample_stage2_example(rng: random.Random, task: str, depth: int) -> Tuple[str, str]:
    if task == "state_track":
        return sample_state_tracking_example(rng, num_ops=depth)
    return sample_latent_reasoning_example(rng, num_vars=depth)


def sample_latent_reasoning_example(rng: random.Random, num_vars: int, mod: int = 19) -> Tuple[str, str]:
    """Generate a coupled multi-step modular variable-binding DAG problem.

    Requires direct answer immediately after 'Ans:' with ZERO Chain-of-Thought
    tokens, forcing latent multi-step state tracking inside the middle layers.
    """
    names = ["a", "b", "c", "d", "e", "f", "g", "h"][:num_vars]
    vals: Dict[str, int] = {}
    parts: List[str] = []

    # Seed first 2 independent variables (parallel tracks!)
    for i in range(2):
        v = rng.randrange(1, mod)
        vals[names[i]] = v
        parts.append(f"{names[i]}={v}")

    # Each subsequent variable couples two earlier variables nonlinearly mod M
    for i in range(2, num_vars):
        p1, p2 = rng.sample(names[:i], k=2)
        c1 = rng.choice([2, 3, 4, 5])
        op = rng.choice(["+", "-"])
        bias = rng.randrange(1, mod)
        if op == "+":
            val = (c1 * vals[p1] + vals[p2] + bias) % mod
        else:
            val = (c1 * vals[p1] - vals[p2] + bias) % mod
        vals[names[i]] = val
        parts.append(f"{names[i]}=({c1}*{p1}{op}{p2}+{bias})%{mod}")

    target_var = names[-1]
    prompt = "Compute mod " + str(mod) + ": " + "; ".join(parts) + f". {target_var}="
    answer = str(vals[target_var])
    return prompt, answer


def collate_batch(
    examples: List[Tuple[str, str]],
    tokenizer: Any,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    input_ids_list = []
    labels_list = []
    eos_id = tokenizer.eos_token_id
    for prompt, ans in examples:
        p_ids = tokenizer.encode(prompt, add_special_tokens=False)
        a_ids = tokenizer.encode(ans, add_special_tokens=False) + [eos_id]
        ids = p_ids + a_ids
        lbl = [-100] * len(p_ids) + a_ids
        input_ids_list.append(ids)
        labels_list.append(lbl)

    max_len = max(len(x) for x in input_ids_list)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else eos_id
    input_ids = torch.full((len(examples), max_len), pad_id, dtype=torch.long)
    attn_mask = torch.zeros((len(examples), max_len), dtype=torch.long)
    labels = torch.full((len(examples), max_len), -100, dtype=torch.long)

    for i, (ids, lbl) in enumerate(zip(input_ids_list, labels_list)):
        L = len(ids)
        input_ids[i, :L] = torch.tensor(ids, dtype=torch.long)
        attn_mask[i, :L] = 1
        labels[i, :L] = torch.tensor(lbl, dtype=torch.long)

    return input_ids.to(device), attn_mask.to(device), labels.to(device)


@torch.no_grad()
def eval_graft(
    model: nn.Module,
    wrapper: Optional[GraftedLayerWrapper],
    tokenizer: Any,
    examples: List[Tuple[str, str]],
    device: torch.device,
    num_loops: int = 4,
    batch_size: int = 32,
    lesion_columns: Optional[Set[int]] = None,
    collect_diag: bool = False,
) -> Dict[str, Any]:
    model.eval()
    if wrapper is not None:
        wrapper.num_loops = num_loops
        wrapper.lesion_columns = lesion_columns
        wrapper.return_diagnostics = collect_diag

    exact = 0
    total = 0
    total_loss = 0.0
    diag_accum: Dict[str, torch.Tensor] = {}
    diag_cnt = 0

    for i in range(0, len(examples), batch_size):
        chunk = examples[i : i + batch_size]
        input_ids, attn_mask, labels = collate_batch(chunk, tokenizer, device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
        total_loss += float(out.loss.item()) * len(chunk)

        # Check exact next-token match on all supervised answer tokens (excluding EOS)
        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        preds = shift_logits.argmax(dim=-1)
        for b in range(len(chunk)):
            valid = shift_labels[b] != -100
            if valid.any() and (preds[b, valid] == shift_labels[b, valid]).all():
                exact += 1
            total += 1

        if collect_diag and wrapper is not None and wrapper.last_diagnostics:
            for k, v in wrapper.last_diagnostics.items():
                vc = v.detach().float().cpu()
                diag_accum[k] = diag_accum.get(k, torch.zeros_like(vc)) + vc
            diag_cnt += 1

    res: Dict[str, Any] = {"loss": total_loss / max(1, total), "exact_acc": exact / max(1, total)}
    if collect_diag and diag_cnt > 0:
        res["diagnostics"] = {k: (v / diag_cnt).tolist() for k, v in diag_accum.items()}
    return res


def run_stage2(args: argparse.Namespace) -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.set_float32_matmul_precision("high")
    print(f"Loading cached base model '{args.model_id}' in BF16 (frozen backbone, loaded once)...")

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, local_files_only=args.local_only)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        local_files_only=args.local_only,
    ).to(device)
    for p in base_model.parameters():
        p.requires_grad_(False)
    base_model.config.use_cache = False

    d_llm = base_model.config.hidden_size
    mid_idx = len(base_model.model.layers) // 2
    orig_mid_layer = base_model.model.layers[mid_idx]
    print(
        f"Loaded {args.model_id} | hidden_size={d_llm} | layers={len(base_model.model.layers)} "
        f"| graft_layer={mid_idx} | vram={torch.cuda.memory_allocated()/1e9:.2f} GB"
    )

    # Build fixed disjoint ID & Hard-OOD eval suites in RAM (0 MB disk)
    rng_id = random.Random(args.seed + 10_000)
    rng_ood = random.Random(args.seed + 20_000)
    val_id = [sample_stage2_example(rng_id, args.task, args.id_depth) for _ in range(args.eval_samples)]
    val_ood = [sample_stage2_example(rng_ood, args.task, args.ood_depth) for _ in range(args.eval_samples)]

    arches = ["frozen", "loop1d", "cclt_v4"] if args.arch == "all" else [args.arch]
    eval_loops = [int(s) for s in args.eval_loops.split(",") if s.strip()]
    summary: Dict[str, Any] = {}

    for arch in arches:
        torch.manual_seed(args.seed)
        base_model.model.layers[mid_idx] = orig_mid_layer

        if arch == "frozen":
            id_m = eval_graft(base_model, None, tokenizer, val_id, device, batch_size=args.batch_size)
            ood_m = eval_graft(base_model, None, tokenizer, val_ood, device, batch_size=args.batch_size)
            print(
                f"\n[FROZEN {args.model_id}] ID(d={args.id_depth}) exact={id_m['exact_acc']*100:.1f}% "
                f"loss={id_m['loss']:.3f} | OOD(d={args.ood_depth}) exact={ood_m['exact_acc']*100:.1f}% loss={ood_m['loss']:.3f}"
            )
            summary["frozen"] = {"trainable_params": 0, "scaling": {"0": {"id": id_m, "ood": ood_m}}}
            continue

        if arch == "loop1d":
            sidecar: nn.Module = Loop1DSidecar(d_llm=d_llm, d_mid=768, num_heads=12, ff_dim=2048).to(device)
        elif arch == "cclt_v4":
            # Auto-match trainable parameter count to Loop1DSidecar (~20.5M for 4096, ~17M for 2048)
            d_b, b_ff = (384, 1024) if d_llm >= 3072 else (432, 1152)
            sidecar = CorticalBranchSidecar(
                d_llm=d_llm, num_cols=4, d_b=d_b, b_heads=6, b_ff=b_ff, inner_steps=(1, 1, 2, 2)
            ).to(device)
        else:
            raise ValueError(arch)

        trainable = sum(p.numel() for p in sidecar.parameters() if p.requires_grad)
        wrapper = GraftedLayerWrapper(orig_mid_layer, sidecar)
        base_model.model.layers[mid_idx] = wrapper

        print(f"\n{'=' * 78}")
        print(f"STAGE 2 GRAFT: {arch.upper()} @ layer {mid_idx}/{len(base_model.model.layers)} | trainable={trainable:,}")
        print(f"{'=' * 78}")

        opt = torch.optim.AdamW(sidecar.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
        rng_tr = random.Random(args.seed)
        t0 = time.perf_counter()

        for step in range(1, args.steps + 1):
            base_model.eval()
            sidecar.train()
            if step <= args.warmup_steps:
                lr = args.lr * step / max(1, args.warmup_steps)
            else:
                prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
                lr = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
            for pg in opt.param_groups:
                pg["lr"] = lr

            min_d = max(2, args.id_depth - 2)
            examples = [
                sample_stage2_example(rng_tr, args.task, rng_tr.randint(min_d, args.id_depth))
                for _ in range(args.batch_size)
            ]
            input_ids, attn_mask, labels = collate_batch(examples, tokenizer, device)
            wrapper.num_loops = rng_tr.randint(2, 6)
            wrapper.lesion_columns = None
            wrapper.return_diagnostics = False

            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = base_model(input_ids=input_ids, attention_mask=attn_mask, labels=labels)
                loss = out.loss
                if wrapper.last_bal_loss is not None:
                    loss = loss + 0.005 * wrapper.last_bal_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(sidecar.parameters(), 1.0)
            opt.step()

            if step % 100 == 0 or step == 1:
                print(
                    f"  step {step:4d}/{args.steps} | lr={lr:.2e} | loss={float(out.loss.detach()):.4f} "
                    f"| rezero={float(sidecar.rezero.detach()):.3f} | {time.perf_counter() - t0:.1f}s"
                )

        print(f"\n--- Stage 2 Test-Time Scaling ({arch.upper()}) ---")
        scaling: Dict[str, Any] = {}
        for T in eval_loops:
            id_m = eval_graft(base_model, wrapper, tokenizer, val_id, device, num_loops=T, batch_size=args.batch_size)
            ood_m = eval_graft(base_model, wrapper, tokenizer, val_ood, device, num_loops=T, batch_size=args.batch_size)
            scaling[str(T)] = {"id": id_m, "ood": ood_m}
            print(
                f"  T={T:2d} | ID(d={args.id_depth}) exact={id_m['exact_acc']*100:5.1f}% (loss={id_m['loss']:.3f}) | "
                f"OOD(d={args.ood_depth}) exact={ood_m['exact_acc']*100:5.1f}% (loss={ood_m['loss']:.3f})"
            )

        lesion_res = None
        if isinstance(sidecar, CorticalBranchSidecar):
            print("\n--- Stage 2 Cortical Column Lesion Study (ID @ T=4) ---")
            intact = eval_graft(
                base_model, wrapper, tokenizer, val_id, device, num_loops=4, batch_size=args.batch_size, collect_diag=True
            )
            diag = intact.get("diagnostics", {})
            if "mean_gates" in diag:
                print("  Mean gates:", [round(x, 3) for x in diag["mean_gates"]], f"| rezero={diag['rezero']:.3f}")
            if "col_cos_sim" in diag:
                print("  Column cosine sim:", [[round(v, 2) for v in row] for row in diag["col_cos_sim"]])
            if "lateral_attn" in diag:
                print("  Lateral Birkhoff:", [[round(v, 2) for v in row] for row in diag["lateral_attn"]])
            lesion_res = {"intact": intact}
            for c in range(sidecar.num_cols):
                lm = eval_graft(
                    base_model, wrapper, tokenizer, val_id, device, num_loops=4, batch_size=args.batch_size, lesion_columns={c}
                )
                lesion_res[f"lesion_col_{c}"] = lm
                print(
                    f"  Lesion C{c} (m={sidecar.inner_steps[c]}): exact={lm['exact_acc']*100:5.1f}% "
                    f"(dExact={(lm['exact_acc'] - intact['exact_acc'])*100:+5.1f}%)"
                )

        summary[arch] = {"trainable_params": trainable, "scaling": scaling, "lesion": lesion_res}
        base_model.model.layers[mid_idx] = orig_mid_layer
        del sidecar, wrapper, opt
        torch.cuda.empty_cache()

    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "stage2_results.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": summary}, f, indent=2)
        print(f"\nWrote Stage 2 JSON -> {out_path}")


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 2: Graft CCLT-v4 Cortical Side-Car onto Frozen Qwen3-1.7B.")
    p.add_argument("--model-id", type=str, default="Qwen/Qwen3-1.7B")
    p.add_argument("--local-only", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--task", choices=["state_track", "mod_arith"], default="state_track")
    p.add_argument("--arch", choices=["frozen", "loop1d", "cclt_v4", "all"], default="all")
    p.add_argument("--steps", type=int, default=800)
    p.add_argument("--warmup-steps", type=int, default=80)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--id-depth", type=int, default=5)
    p.add_argument("--ood-depth", type=int, default=8)
    p.add_argument("--eval-samples", type=int, default=256)
    p.add_argument("--eval-loops", type=str, default="1,2,4,6,8,12")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--save-dir", type=str, default="runs/stage2_qwen3_1.7b")
    run_stage2(p.parse_args())


if __name__ == "__main__":
    main()
