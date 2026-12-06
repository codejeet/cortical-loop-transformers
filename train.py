"""Stage 1 RTX 5090 benchmark runner for Standard vs. 1D Looped vs. Cortical-Column Looped Transformers.

Features:
  - Zero-disk procedural training, ID validation, and harder OOD test splits
  - Exact iso-parameter 3-way comparison (~12M params in 'base', ~1.5M in 'tiny')
  - Randomized training loop depths T ~ U[T_min, T_max] + truncated BPTT + deep supervision
  - Out-of-distribution test-time compute scaling across T_test = [4, 6, 8, 16, 32]
  - Cortical-column specialization diagnostics & per-column lesion study
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from models import (
    CorticalBranchTransformer,
    CorticalColumnPCTransformer,
    CorticalColumnTransformer,
    DirectCorticalTransformer,
    ModelOutput,
    StandardTransformer,
    build_model,
    count_parameters,
    detach_state,
)
from tasks import TaskSpec, build_datasets, sudoku_constraint_violations


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def infinite_batches(loader: DataLoader) -> Iterator[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    while True:
        for batch in loader:
            yield batch


def masked_ce_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    eval_mask: torch.Tensor,
) -> torch.Tensor:
    """Weighted cross-entropy: preserves clues while emphasizing unsolved cells."""
    vocab = logits.shape[-1]
    loss_all = F.cross_entropy(logits.reshape(-1, vocab), targets.reshape(-1))
    if eval_mask.any():
        loss_masked = F.cross_entropy(logits[eval_mask], targets[eval_mask])
        return 0.5 * loss_all + 0.5 * loss_masked
    return loss_all


def build_optimizer(model: nn.Module, lr: float, weight_decay: float, device: torch.device) -> torch.optim.Optimizer:
    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim < 2 or "norm" in name or "emb" in name or "logit" in name or "bias" in name:
            no_decay_params.append(p)
        else:
            decay_params.append(p)

    groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    use_fused = device.type == "cuda"
    try:
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95), fused=use_fused)
    except (TypeError, RuntimeError):
        return torch.optim.AdamW(groups, lr=lr, betas=(0.9, 0.95))


def cosine_lr(step: int, total_steps: int, warmup_steps: int, max_lr: float, min_lr_ratio: float = 0.05) -> float:
    if step < warmup_steps:
        return max_lr * (step + 1) / max(1, warmup_steps)
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return max_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    spec: TaskSpec,
    device: torch.device,
    use_bf16: bool,
    num_loops: int = 6,
    lesion_columns: Optional[Set[int]] = None,
    collect_diagnostics: bool = False,
) -> Dict[str, Any]:
    model.eval()
    autocast_ctx = (
        torch.autocast(device_type=device.type, dtype=torch.bfloat16)
        if (use_bf16 and device.type == "cuda")
        else nullcontext()
    )

    total_loss = 0.0
    total_samples = 0
    correct_masked = 0
    total_masked = 0
    exact_matches = 0
    all_preds: List[torch.Tensor] = []

    diag_accum: Dict[str, torch.Tensor] = {}
    diag_batches = 0

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()

    for x, y, mask in loader:
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        mask = mask.to(device, non_blocking=True)

        with autocast_ctx:
            out: ModelOutput = model(
                x,
                num_loops=num_loops,
                lesion_columns=lesion_columns,
                return_diagnostics=collect_diagnostics,
            )
            loss = masked_ce_loss(out.logits.float(), y, mask)

        bsz = x.shape[0]
        total_loss += float(loss.item()) * bsz
        total_samples += bsz

        preds = out.logits.argmax(dim=-1)  # (B, target_len)
        correct_masked += int((preds[mask] == y[mask]).sum().item())
        total_masked += int(mask.sum().item())
        exact_matches += int((preds == y).all(dim=-1).sum().item())
        if spec.name.startswith("sudoku"):
            all_preds.append(preds.cpu())

        if collect_diagnostics and out.diagnostics:
            for k, v in out.diagnostics.items():
                v_cpu = v.detach().float().cpu()
                diag_accum[k] = diag_accum.get(k, torch.zeros_like(v_cpu)) + v_cpu
            diag_batches += 1

    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    num_batches = max(1, len(loader))

    metrics: Dict[str, Any] = {
        "loss": total_loss / max(1, total_samples),
        "cell_acc": correct_masked / max(1, total_masked),
        "exact_match": exact_matches / max(1, total_samples),
        "ms_per_batch": elapsed_ms / num_batches,
    }

    if spec.name.startswith("sudoku") and all_preds:
        cat_preds = torch.cat(all_preds, dim=0)
        metrics.update(sudoku_constraint_violations(cat_preds, spec))

    if collect_diagnostics and diag_batches > 0:
        metrics["diagnostics"] = {
            k: (v / diag_batches).tolist() for k, v in diag_accum.items()
        }

    return metrics


def train_one_arch(
    arch: str,
    args: argparse.Namespace,
    spec: TaskSpec,
    train_loader: DataLoader,
    val_id_loader: DataLoader,
    test_ood_loader: DataLoader,
    device: torch.device,
) -> Dict[str, Any]:
    inner_steps = tuple(int(s.strip()) for s in args.inner_steps.split(",") if s.strip())
    eval_loops = [int(s.strip()) for s in args.eval_loops.split(",") if s.strip()]

    set_seed(args.seed)
    raw_model = build_model(
        arch=arch,
        spec=spec,
        size=args.size,
        inner_steps=inner_steps,
        use_lateral=not args.no_lateral,
        stateless_branches=args.stateless_branches,
    ).to(device)
    n_params = count_parameters(raw_model)

    print(f"\n{'=' * 78}")
    print(f"ARCH: {arch.upper()} | task={spec.name} | size={args.size} | params={n_params:,}")
    if isinstance(raw_model, (CorticalColumnTransformer, CorticalColumnPCTransformer, DirectCorticalTransformer, CorticalBranchTransformer)):
        print(f"      cortical columns K={raw_model.num_cols} | inner_steps={raw_model.inner_steps}")
    print(f"{'=' * 78}")

    model: nn.Module = raw_model
    if args.compile and device.type == "cuda":
        print("Compiling model with torch.compile (first few loop counts will warm up)...")
        model = torch.compile(raw_model)

    optimizer = build_optimizer(raw_model, lr=args.lr, weight_decay=args.weight_decay, device=device)
    use_bf16 = args.bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported()
    autocast_ctx = (
        torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else nullcontext()
    )

    is_looped = not isinstance(raw_model, StandardTransformer)
    batch_iter = infinite_batches(train_loader)
    loop_rng = random.Random(args.seed + 777)

    best_val_key = (-1.0, -1.0, -1e9)
    best_val_acc = -1.0
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, Any]] = []

    t_start = time.perf_counter()
    running_loss = 0.0
    running_div = 0.0
    running_bal = 0.0
    running_pc = 0.0
    running_count = 0
    log_interval = max(1, min(100, args.eval_every))

    # Maintain progressive refinement state across TRM segments (exact 1:1 optimizer-step parity!)
    seg_idx = 0
    seg_target = args.segments
    seg_state = None
    cur_batch: Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = None

    for step in range(1, args.steps + 1):
        model.train()
        lr = cosine_lr(step - 1, args.steps, args.warmup_steps, args.lr)
        for pg in optimizer.param_groups:
            pg["lr"] = lr

        use_segments = is_looped and args.train_mode == "segments"
        if use_segments:
            if seg_idx == 0 or cur_batch is None:
                x, y, mask = next(batch_iter)
                cur_batch = (
                    x.to(device, non_blocking=True),
                    y.to(device, non_blocking=True),
                    mask.to(device, non_blocking=True),
                )
                seg_state = None
                cur_max_seg = args.segments_max
                if args.deep_curriculum and step < int(0.75 * args.steps):
                    cur_max_seg = args.segments
                seg_target = (
                    loop_rng.randint(args.segments, cur_max_seg)
                    if cur_max_seg > args.segments
                    else args.segments
                )
            x, y, mask = cur_batch
            num_loops = args.ticks_per_seg
            bptt_arg: Optional[int] = args.ticks_per_seg
        else:
            x, y, mask = next(batch_iter)
            x = x.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)
            mask = mask.to(device, non_blocking=True)
            seg_state = None
            num_loops = (
                loop_rng.randint(args.train_loops_min, args.train_loops_max) if is_looped else 1
            )
            bptt_arg = args.bptt_steps if is_looped else None

        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx:
            out: ModelOutput = model(
                x,
                num_loops=num_loops,
                bptt_steps=bptt_arg,
                return_all_grad_logits=(is_looped and args.aux_weight > 0.0),
                init_state=seg_state,
            )
            ce_main = masked_ce_loss(out.logits.float(), y, mask)
            loss = ce_main

            if out.aux_logits and args.aux_weight > 0.0:
                if out.halt_probs is not None:
                    all_tick_logits = list(out.aux_logits) + [out.logits]
                    vocab = out.logits.shape[-1]
                    tick_ces = torch.stack(
                        [
                            F.cross_entropy(tl.float().reshape(-1, vocab), y.reshape(-1), reduction="none")
                            .view_as(y)
                            for tl in all_tick_logits
                        ],
                        dim=0,
                    )
                    ponder_ce = (out.halt_probs * tick_ces).sum(dim=0).mean()
                    loss = loss + args.aux_weight * ponder_ce
                else:
                    aux_ce = sum(
                        masked_ce_loss(al.float(), y, mask) for al in out.aux_logits
                    ) / len(out.aux_logits)
                    loss = loss + args.aux_weight * aux_ce

            if out.div_loss is not None and args.div_weight > 0.0:
                loss = loss + args.div_weight * out.div_loss
            if out.bal_loss is not None and args.bal_weight > 0.0:
                loss = loss + args.bal_weight * out.bal_loss
            if out.pc_loss is not None and args.pc_weight > 0.0:
                loss = loss + args.pc_weight * out.pc_loss
            if out.halt_kl_loss is not None and args.halt_weight > 0.0:
                loss = loss + args.halt_weight * out.halt_kl_loss

        loss.backward()
        if args.grad_clip > 0:
            torch.nn.utils.clip_grad_norm_(raw_model.parameters(), args.grad_clip)
        optimizer.step()

        if use_segments:
            seg_idx += 1
            if seg_idx >= seg_target:
                seg_idx = 0
                seg_state = None
                cur_batch = None
            else:
                seg_state = detach_state(out.state)

        running_loss += float(ce_main.item())
        if out.div_loss is not None:
            running_div += float(out.div_loss.item())
        if out.bal_loss is not None:
            running_bal += float(out.bal_loss.item())
        if out.pc_loss is not None:
            running_pc += float(out.pc_loss.item())
        running_count += 1

        if step % log_interval == 0 or step == 1:
            extra = ""
            if isinstance(raw_model, (CorticalColumnPCTransformer, DirectCorticalTransformer)):
                extra = (
                    f" | div={running_div / running_count:.4f}"
                    f" bal={running_bal / running_count:.4f}"
                    f" pc={running_pc / running_count:.4f}"
                )
            elif isinstance(raw_model, (CorticalColumnTransformer, CorticalBranchTransformer)):
                extra = f" | div={running_div / running_count:.4f} bal={running_bal / running_count:.4f}"
            elapsed = time.perf_counter() - t_start
            print(
                f"  step {step:5d}/{args.steps} | lr={lr:.2e} | ce={running_loss / running_count:.4f}"
                f"{extra} | {elapsed:.1f}s"
            )
            running_loss = 0.0
            running_div = 0.0
            running_bal = 0.0
            running_pc = 0.0
            running_count = 0

        if step % args.eval_every == 0 or step == args.steps:
            eval_T = (args.segments * args.ticks_per_seg) if use_segments else (args.train_loops_max if is_looped else 1)
            val_m = evaluate(raw_model, val_id_loader, spec, device, use_bf16, num_loops=eval_T)
            ood_m = evaluate(raw_model, test_ood_loader, spec, device, use_bf16, num_loops=eval_T)
            history.append({"step": step, "val_id": val_m, "test_ood": ood_m})
            print(
                f"  [EVAL step {step:5d} @ T={eval_T}] "
                f"ID cell={val_m['cell_acc']*100:5.1f}% exact={val_m['exact_match']*100:5.1f}% | "
                f"OOD cell={ood_m['cell_acc']*100:5.1f}% exact={ood_m['exact_match']*100:5.1f}%"
            )
            val_key = (val_m["exact_match"], val_m["cell_acc"], -val_m["loss"])
            if val_key > best_val_key:
                best_val_key = val_key
                best_val_acc = val_m["cell_acc"]
                best_state = {k: v.detach().cpu().clone() for k, v in raw_model.state_dict().items()}

    train_secs = time.perf_counter() - t_start
    if best_state is not None:
        raw_model.load_state_dict(best_state)

    if args.save_ckpt and args.save_dir:
        ckpt_dir = Path(args.save_dir)
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        ckpt_path = ckpt_dir / f"{spec.name}_{arch}_{args.size}.pt"
        torch.save({"arch": arch, "params": n_params, "state_dict": raw_model.state_dict()}, ckpt_path)
        size_mb = os.path.getsize(ckpt_path) / (1024 * 1024)
        print(f"  Saved best checkpoint -> {ckpt_path} ({size_mb:.1f} MB)")

    # ------------------------------------------------------------------
    # Post-Training Evaluation 1: Out-of-Distribution Test-Time Scaling
    # ------------------------------------------------------------------
    print(f"\n--- Test-Time Compute Scaling ({arch.upper()}) ---")
    loop_schedule = eval_loops if is_looped else [1]
    scaling_results: Dict[str, Dict[str, Any]] = {}
    print(f"  {'T':>4} | {'ID Cell%':>9} | {'ID Exact%':>9} | {'OOD Cell%':>9} | {'OOD Exact%':>10} | {'ms/b':>7}")
    print(f"  {'-'*4}-+-{'-'*9}-+-{'-'*9}-+-{'-'*9}-+-{'-'*10}-+-{'-'*7}")
    for T in loop_schedule:
        id_m = evaluate(raw_model, val_id_loader, spec, device, use_bf16, num_loops=T)
        ood_m = evaluate(raw_model, test_ood_loader, spec, device, use_bf16, num_loops=T)
        scaling_results[str(T)] = {"val_id": id_m, "test_ood": ood_m}
        print(
            f"  {T:4d} | {id_m['cell_acc']*100:8.2f}% | {id_m['exact_match']*100:8.2f}% | "
            f"{ood_m['cell_acc']*100:8.2f}% | {ood_m['exact_match']*100:9.2f}% | {ood_m['ms_per_batch']:6.1f}"
        )

    # ------------------------------------------------------------------
    # Post-Training Evaluation 2: Cortical Specialization & Lesion Study
    # ------------------------------------------------------------------
    lesion_report: Optional[Dict[str, Any]] = None
    if isinstance(raw_model, (CorticalColumnTransformer, CorticalColumnPCTransformer, DirectCorticalTransformer, CorticalBranchTransformer)):
        lesion_T = max(t for t in loop_schedule if t <= 16) if any(t <= 16 for t in loop_schedule) else loop_schedule[0]
        print(f"\n--- Cortical Column Specialization & Lesion Study (Hard-OOD @ T={lesion_T}) ---")
        intact = evaluate(
            raw_model,
            test_ood_loader,
            spec,
            device,
            use_bf16,
            num_loops=lesion_T,
            lesion_columns=None,
            collect_diagnostics=True,
        )
        diag = intact.get("diagnostics", {})
        if "mean_gates" in diag:
            gates_str = ", ".join(f"C{i}={g:.3f}" for i, g in enumerate(diag["mean_gates"]))
            print(f"  Mean vote weights : [{gates_str}]  (entropy={diag['gate_entropy']:.3f})")
        if "mean_ponder_depth" in diag:
            p_str = ", ".join(f"C{i}={d:.2f}" for i, d in enumerate(diag["mean_ponder_depth"]))
            print(f"  Mean ponder depth : [{p_str}]")
        if "pred_err_norm" in diag:
            e_str = ", ".join(f"C{i}={e:.3f}" for i, e in enumerate(diag["pred_err_norm"]))
            print(f"  Pred error ||e||  : [{e_str}]  (infiloop_gamma={diag.get('infiloop_gamma', 0.0):.3f})")
        elif "infiloop_gamma" in diag:
            print(f"  Branch/Main share : {diag['infiloop_gamma']:.3f} (fraction of bus update from branches)")
        if "col_cos_sim" in diag:
            print("  Column delta cosine similarity matrix (near 0 off-diag = specialized):")
            for r_i, row in enumerate(diag["col_cos_sim"]):
                vals = " ".join(f"{v:+.2f}" for v in row)
                print(f"    C{r_i} (m={raw_model.inner_steps[r_i]}): [{vals}]")
        if "lateral_attn" in diag:
            print("  Lateral voting attention matrix (row receives from col):")
            for r_i, row in enumerate(diag["lateral_attn"]):
                vals = " ".join(f"{v:.2f}" for v in row)
                print(f"    C{r_i}: [{vals}]")

        lesion_rows: Dict[str, Any] = {"intact": intact}
        is_sudoku = spec.name.startswith("sudoku")
        if is_sudoku:
            print(
                f"\n  {'Condition':<18} | {'Cell%':>7} | {'dCell':>7} | {'Exact%':>7} | "
                f"{'dRowV':>6} | {'dColV':>6} | {'dBoxV':>6}"
            )
            print(f"  {'-'*18}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*6}-+-{'-'*6}-+-{'-'*6}")
            print(
                f"  {'Intact (all cols)':<18} | {intact['cell_acc']*100:6.2f}% | {'  --- ':>7} | "
                f"{intact['exact_match']*100:6.2f}% | "
                f"{intact['row_viol']:6.2f} | {intact['col_viol']:6.2f} | {intact['box_viol']:6.2f}"
            )
        else:
            print(f"\n  {'Condition':<18} | {'Cell%':>7} | {'dCell':>7} | {'Exact%':>7} | {'dExact':>7}")
            print(f"  {'-'*18}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}-+-{'-'*7}")
            print(
                f"  {'Intact (all cols)':<18} | {intact['cell_acc']*100:6.2f}% | {'  --- ':>7} | "
                f"{intact['exact_match']*100:6.2f}% | {'  --- ':>7}"
            )

        for c in range(raw_model.num_cols):
            les = evaluate(
                raw_model,
                test_ood_loader,
                spec,
                device,
                use_bf16,
                num_loops=lesion_T,
                lesion_columns={c},
            )
            lesion_rows[f"lesion_col_{c}"] = les
            d_cell = (les["cell_acc"] - intact["cell_acc"]) * 100.0
            d_exact = (les["exact_match"] - intact["exact_match"]) * 100.0
            label = f"Lesion C{c} (m={raw_model.inner_steps[c]})"
            if is_sudoku:
                d_row = les["row_viol"] - intact["row_viol"]
                d_col = les["col_viol"] - intact["col_viol"]
                d_box = les["box_viol"] - intact["box_viol"]
                print(
                    f"  {label:<18} | {les['cell_acc']*100:6.2f}% | {d_cell:+6.2f}% | "
                    f"{les['exact_match']*100:6.2f}% | {d_row:+6.2f} | {d_col:+6.2f} | {d_box:+6.2f}"
                )
            else:
                print(
                    f"  {label:<18} | {les['cell_acc']*100:6.2f}% | {d_cell:+6.2f}% | "
                    f"{les['exact_match']*100:6.2f}% | {d_exact:+6.2f}%"
                )

        if isinstance(raw_model, CorticalBranchTransformer):
            all_les = evaluate(
                raw_model,
                test_ood_loader,
                spec,
                device,
                use_bf16,
                num_loops=lesion_T,
                lesion_columns=set(range(raw_model.num_cols)),
            )
            lesion_rows["lesion_all_branches"] = all_les
            d_cell = (all_les["cell_acc"] - intact["cell_acc"]) * 100.0
            d_exact = (all_les["exact_match"] - intact["exact_match"]) * 100.0
            label = "Lesion ALL branch"
            if is_sudoku:
                d_row = all_les["row_viol"] - intact["row_viol"]
                d_col = all_les["col_viol"] - intact["col_viol"]
                d_box = all_les["box_viol"] - intact["box_viol"]
                print(
                    f"  {label:<18} | {all_les['cell_acc']*100:6.2f}% | {d_cell:+6.2f}% | "
                    f"{all_les['exact_match']*100:6.2f}% | {d_row:+6.2f} | {d_col:+6.2f} | {d_box:+6.2f}"
                )
            else:
                print(
                    f"  {label:<18} | {all_les['cell_acc']*100:6.2f}% | {d_cell:+6.2f}% | "
                    f"{all_les['exact_match']*100:6.2f}% | {d_exact:+6.2f}%"
                )

        lesion_report = {"eval_T": lesion_T, "results": lesion_rows}

    return {
        "arch": arch,
        "params": n_params,
        "train_seconds": train_secs,
        "best_val_cell_acc": best_val_acc,
        "scaling": scaling_results,
        "lesion_study": lesion_report,
        "history": history,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Stage 1 Cortical-Column Looped Transformer Benchmark (zero-disk)."
    )
    p.add_argument("--arch", choices=["standard", "loop1d", "cclt", "cclt_pc", "cclt_v3", "cclt_v4", "all"], default="all")
    p.add_argument("--task", choices=["sudoku6", "sudoku9", "multiview"], default="sudoku6")
    p.add_argument("--size", choices=["tiny", "base"], default="base")

    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--warmup-steps", type=int, default=150)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--train-mode", choices=["segments", "bptt"], default="segments")
    p.add_argument("--segments", type=int, default=4)
    p.add_argument("--segments-max", type=int, default=4)
    p.add_argument("--deep-curriculum", action="store_true", default=False)
    p.add_argument("--ticks-per-seg", type=int, default=2)
    p.add_argument("--no-lateral", action="store_true", default=False)
    p.add_argument("--stateless-branches", action="store_true", default=False)
    p.add_argument("--train-loops-min", type=int, default=4)
    p.add_argument("--train-loops-max", type=int, default=8)
    p.add_argument("--bptt-steps", type=int, default=8)
    p.add_argument("--aux-weight", type=float, default=0.15)
    p.add_argument("--div-weight", type=float, default=0.02)
    p.add_argument("--bal-weight", type=float, default=0.01)
    p.add_argument("--pc-weight", type=float, default=0.02)
    p.add_argument("--halt-weight", type=float, default=0.01)
    p.add_argument("--inner-steps", type=str, default="1,1,2,2")
    p.add_argument("--eval-loops", type=str, default="2,4,6,8,16,32,64")

    p.add_argument("--train-samples", type=int, default=65536)
    p.add_argument("--train-pool", type=int, default=512)
    p.add_argument("--eval-samples", type=int, default=256)
    p.add_argument("--eval-every", type=int, default=250)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)

    p.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--compile", action="store_true", default=False)
    p.add_argument("--save-dir", type=str, default="runs")
    p.add_argument("--save-ckpt", action="store_true", default=False)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        print(f"Device: {gpu_name} ({vram_gb:.1f} GB VRAM) | bf16={args.bf16}")
    else:
        print("Device: CPU (consider --size tiny --steps 200 for fast CPU checks)")

    print(f"Generating zero-disk procedural datasets for task='{args.task}' in RAM...")
    t_gen = time.perf_counter()
    spec, train_ds, val_id_ds, test_ood_ds = build_datasets(
        task_name=args.task,
        train_samples=args.train_samples,
        eval_samples=args.eval_samples,
        train_pool=args.train_pool,
        seed=args.seed,
    )
    print(
        f"Datasets ready in {time.perf_counter() - t_gen:.2f}s "
        f"(seq_len={spec.seq_len}, target_len={spec.target_len}, classes={spec.num_classes})"
    )

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=True,
    )
    val_id_loader = DataLoader(
        val_id_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )
    test_ood_loader = DataLoader(
        test_ood_ds, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=pin
    )

    arches = ["standard", "loop1d", "cclt_v4"] if args.arch == "all" else [args.arch]
    all_results: Dict[str, Any] = {}

    for arch in arches:
        all_results[arch] = train_one_arch(
            arch, args, spec, train_loader, val_id_loader, test_ood_loader, device
        )

    # Final head-to-head summary table
    if len(arches) > 1:
        print(f"\n{'=' * 78}")
        print(f"FINAL 3-WAY ISO-PARAMETER SUMMARY | task={spec.name} | size={args.size}")
        print(f"{'=' * 78}")
        print(
            f"  {'Arch':<10} | {'Params':>10} | {'Best ID%':>9} | {'Best OOD Cell%':>14} | "
            f"{'Best OOD Exact%':>15} | {'Best T':>6}"
        )
        print(f"  {'-'*10}-+-{'-'*10}-+-{'-'*9}-+-{'-'*14}-+-{'-'*15}-+-{'-'*6}")
        for arch in arches:
            res = all_results[arch]
            best_T = max(
                res["scaling"].keys(),
                key=lambda k: res["scaling"][k]["test_ood"]["cell_acc"],
            )
            best_ood = res["scaling"][best_T]["test_ood"]
            best_id = max(v["val_id"]["cell_acc"] for v in res["scaling"].values())
            print(
                f"  {arch:<10} | {res['params']:10,d} | {best_id*100:8.2f}% | "
                f"{best_ood['cell_acc']*100:13.2f}% | {best_ood['exact_match']*100:14.2f}% | {best_T:>6}"
            )

    if args.save_dir:
        out_dir = Path(args.save_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / f"results_{spec.name}_{args.size}.json"
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"config": vars(args), "results": all_results}, f, indent=2)
        print(f"\nWrote metrics JSON -> {out_path}")


if __name__ == "__main__":
    main()
