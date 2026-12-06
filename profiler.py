"""Exact analytical FLOP profiler and Pareto frontier analyzer for Stage 1 runs.

Computes forward-pass FLOPs (2 * MACs) per sample as a function of outer ticks T
for StandardTransformer, LoopedTransformer1D, CorticalColumnTransformer (v1),
and CorticalColumnPCTransformer (v2), then prints an iso-FLOP and iso-latency
comparison table from any saved `results_*.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from models import (
    CorticalBranchTransformer,
    CorticalColumnPCTransformer,
    CorticalColumnTransformer,
    DirectCorticalTransformer,
    LoopedTransformer1D,
    StandardTransformer,
    build_model,
    count_parameters,
)
from tasks import TaskSpec, get_task_spec


def _attn_flops(seq_len: int, dim: int) -> int:
    # QKV (3*D^2) + Proj (D^2) per token + QK^T & AV (2 * L^2 * D)
    return 2 * (seq_len * 4 * dim * dim + 2 * seq_len * seq_len * dim)


def _swiglu_flops(seq_len: int, dim: int, ff_dim: int) -> int:
    return 2 * seq_len * 3 * dim * ff_dim


def _block_flops(seq_len: int, dim: int, ff_dim: int) -> int:
    return _attn_flops(seq_len, dim) + _swiglu_flops(seq_len, dim, ff_dim)


def _lora_linear_flops(seq_len: int, in_dim: int, out_dim: int, rank: int) -> int:
    return 2 * seq_len * (in_dim * out_dim + rank * (in_dim + out_dim))


def _canonical_col_layer_flops(seq_len: int, dim: int, ff_dim: int, rank: int) -> int:
    # One active column passing through one CanonicalColumnLayer
    qkv = _lora_linear_flops(seq_len, dim, 3 * dim, rank)
    proj = _lora_linear_flops(seq_len, dim, dim, rank)
    attn_core = 2 * 2 * seq_len * seq_len * dim
    ff = (
        2 * _lora_linear_flops(seq_len, dim, ff_dim, rank)
        + _lora_linear_flops(seq_len, ff_dim, dim, rank)
    )
    return qkv + proj + attn_core + ff


def estimate_forward_flops(model: Any, spec: TaskSpec, num_loops: int = 1) -> int:
    """Estimate exact forward-pass FLOPs (2 * MACs) per single sample."""
    L = spec.seq_len
    Lt = spec.target_len

    if isinstance(model, StandardTransformer):
        D = model.head.in_features
        ff = model.blocks[0].mlp.w_gate.out_features
        depth = len(model.blocks)
        return depth * _block_flops(L, D, ff) + 2 * Lt * D * spec.num_classes

    if isinstance(model, LoopedTransformer1D):
        D = model.head.in_features
        ff = model.core1.mlp.w_gate.out_features
        prelude_coda = 2 * _block_flops(L, D, ff)
        per_tick = 2 * _block_flops(L, D, ff) + 2 * L * (D * D)
        return prelude_coda + num_loops * per_tick + 2 * Lt * D * spec.num_classes

    if isinstance(model, CorticalColumnTransformer):
        D = model.d_bus
        bus_ff = model.prelude.mlp.w_gate.out_features
        K = model.num_cols
        dc = model.d_col
        col_ff = model.canon1.w_gate.base.out_features
        rank = model.canon1.qkv.A.shape[-1]
        gate_h = model.gate_w1.shape[-1]
        total_inner = sum(model.inner_steps)

        prelude_coda = 2 * _block_flops(L, D, bus_ff)
        l4_in = K * 2 * L * (2 * D * dc)
        inner_canon = total_inner * 2 * _canonical_col_layer_flops(L, dc, col_ff, rank)
        lateral = L * _block_flops(K, dc, col_ff)
        l5_out = K * 2 * L * (dc * D)
        gate = K * 2 * L * ((dc + D) * gate_h + gate_h)
        per_tick = l4_in + inner_canon + lateral + l5_out + gate
        return prelude_coda + num_loops * per_tick + 2 * Lt * D * spec.num_classes

    if isinstance(model, CorticalColumnPCTransformer):
        D = model.d_bus
        bus_ff = model.prelude.mlp.w_gate.out_features
        K = model.num_cols
        dc = model.d_col
        col_ff = model.canon.w_gate.base.out_features
        rank = model.canon.qkv.A.shape[-1]
        gate_h = model.gate_w1.shape[-1]
        d_lat = model.lateral_mixer.d_lat
        lat_ff = model.lateral_mixer.mlp.w_gate.out_features
        total_inner = sum(model.inner_steps)

        prelude_coda = 2 * _block_flops(L, D, bus_ff)
        l4_in = K * 2 * L * (2 * D * dc)
        apical = K * 2 * L * (dc * dc)
        pred = total_inner * 2 * L * (dc * dc)
        inner_canon = total_inner * _canonical_col_layer_flops(L, dc, col_ff, rank)
        lateral = L * (
            2 * K * 2 * dc * d_lat
            + 2 * K * K * d_lat
            + 2 * K * K * dc
            + _swiglu_flops(K, dc, lat_ff)
        )
        l5_out = K * 2 * L * (dc * D)
        gate = K * 2 * L * ((dc + D) * gate_h + gate_h)
        halt = K * 2 * L * dc
        per_tick = l4_in + apical + pred + inner_canon + lateral + l5_out + gate + halt
        return prelude_coda + num_loops * per_tick + 2 * Lt * D * spec.num_classes

    if isinstance(model, DirectCorticalTransformer):
        D = model.dim
        ff = model.prelude.mlp.w_gate.out_features
        K = model.num_cols
        rank = model.canon.qkv.A.shape[-1]
        pc_r = model.pred_A.shape[-1]
        gate_h = model.vote_w1.shape[-1]
        d_lat = model.lateral_mixer.d_lat
        lat_ff = model.lateral_mixer.mlp.w_gate.out_features
        total_inner = sum(model.inner_steps)

        prelude_coda = 2 * _block_flops(L, D, ff)
        anchor = 2 * L * (D * D)
        apical = K * 2 * L * (2 * D * pc_r)
        pred = total_inner * 2 * L * (2 * D * pc_r)
        inner_canon = total_inner * _canonical_col_layer_flops(L, D, ff, rank)
        damp = total_inner * 2 * L * (2 * D)
        lateral = L * (
            2 * K * 2 * D * d_lat
            + 2 * K * K * d_lat
            + 2 * K * K * D
            + _swiglu_flops(K, D, lat_ff)
        )
        vote = K * 2 * L * (D * gate_h + gate_h)
        per_tick = anchor + apical + pred + inner_canon + damp + lateral + vote
        return prelude_coda + num_loops * per_tick + 2 * Lt * D * spec.num_classes

    if isinstance(model, CorticalBranchTransformer):
        D = model.d_main
        main_ff = model.prelude.mlp.w_gate.out_features
        K = model.num_cols
        db = model.d_b
        b_ff = model.branch_blocks[0].mlp.w_gate.out_features
        d_lat = model.lateral_mixer.d_lat if model.lateral_mixer is not None else 0
        lat_ff = model.lateral_mixer.mlp.w_gate.out_features if model.lateral_mixer is not None else 0
        gate_h = model.gate_w1.shape[-1]
        total_inner = sum(model.inner_steps)

        prelude_coda = 2 * _block_flops(L, D, main_ff)
        main_core = 2 * _block_flops(L, D, main_ff) + 2 * L * (D * D)
        down_up = K * 2 * L * (2 * D * db + db * D)
        branches = total_inner * _block_flops(L, db, b_ff)
        lateral = (
            L
            * (
                2 * K * 2 * db * d_lat
                + 2 * K * K * d_lat
                + 2 * K * K * db
                + _swiglu_flops(K, db, lat_ff)
            )
            if model.lateral_mixer is not None
            else 0
        )
        gate = K * 2 * L * ((db + D) * gate_h + gate_h)
        per_tick = main_core + down_up + branches + lateral + gate
        return prelude_coda + num_loops * per_tick + 2 * Lt * D * spec.num_classes

    raise TypeError(f"Unsupported model type: {type(model)}")


def analyze_results(results_path: Path) -> None:
    with open(results_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    cfg = data["config"]
    spec = get_task_spec(cfg["task"])
    size = cfg["size"]
    inner_steps = tuple(int(s.strip()) for s in cfg["inner_steps"].split(",") if s.strip())

    print(f"\n{'=' * 92}")
    print(f"PARETO ANALYSIS (ISO-PARAM + ISO-FLOP + LATENCY) | {results_path}")
    print(f"{'=' * 92}")
    print(
        f"  {'Arch':<9} | {'T':>3} | {'Params':>9} | {'MFLOPs/ex':>10} | {'ms/b':>6} | "
        f"{'ID Cell%':>8} | {'ID Ex%':>7} | {'OOD Cell%':>9} | {'OOD Ex%':>8}"
    )
    print(
        f"  {'-'*9}-+-{'-'*3}-+-{'-'*9}-+-{'-'*10}-+-{'-'*6}-+-"
        f"{'-'*8}-+-{'-'*7}-+-{'-'*9}-+-{'-'*8}"
    )

    for arch, res in data["results"].items():
        m = build_model(arch, spec, size=size, inner_steps=inner_steps)
        params = count_parameters(m)
        for t_str, entry in sorted(res["scaling"].items(), key=lambda kv: int(kv[0])):
            T = int(t_str)
            mflops = estimate_forward_flops(m, spec, num_loops=T) / 1e6
            id_m = entry["val_id"]
            ood_m = entry["test_ood"]
            print(
                f"  {arch:<9} | {T:3d} | {params:9,d} | {mflops:10.1f} | {ood_m['ms_per_batch']:6.1f} | "
                f"{id_m['cell_acc']*100:7.2f}% | {id_m['exact_match']*100:6.2f}% | "
                f"{ood_m['cell_acc']*100:8.2f}% | {ood_m['exact_match']*100:7.2f}%"
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("results_json", type=Path)
    args = p.parse_args()
    analyze_results(args.results_json)
