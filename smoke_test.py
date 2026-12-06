"""Fast smoke test verifying parameter parity, gradient flow, OOD scaling, and lesion hooks."""

from __future__ import annotations

import torch

from models import (
    CorticalBranchTransformer,
    CorticalColumnPCTransformer,
    CorticalColumnTransformer,
    DirectCorticalTransformer,
    build_model,
    count_parameters,
)
from tasks import build_datasets, get_task_spec, sudoku_constraint_violations
from train import masked_ce_loss


def test_parameter_parity() -> None:
    print("[1/4] Checking iso-parameter parity across 'tiny' and 'base' presets...")
    spec = get_task_spec("sudoku9")
    for size in ("tiny", "base"):
        counts = {}
        for arch in ("standard", "loop1d", "cclt", "cclt_pc", "cclt_v3", "cclt_v4"):
            m = build_model(arch, spec, size=size)
            counts[arch] = count_parameters(m)
        lo, hi = min(counts.values()), max(counts.values())
        spread = (hi - lo) / lo * 100.0
        print(f"  size={size:<4} -> {counts} (spread={spread:.2f}%)")
        assert spread < 5.0, f"Parameter spread too wide for {size}: {counts}"


def test_datasets() -> None:
    print("[2/4] Checking procedural zero-disk datasets (sudoku6, sudoku9, multiview)...")
    for name in ("sudoku6", "sudoku9", "multiview"):
        spec, tr, va, ood = build_datasets(name, train_samples=16, eval_samples=8, train_pool=8, seed=123)
        x, y, mask = tr[0]
        assert x.shape == (spec.seq_len,), f"{name}: bad x shape {x.shape}"
        assert y.shape == (spec.target_len,), f"{name}: bad y shape {y.shape}"
        assert mask.shape == (spec.target_len,), f"{name}: bad mask shape {mask.shape}"
        assert int(x.max()) < spec.vocab_size
        assert int(y.max()) < spec.num_classes
        if name.startswith("sudoku"):
            viol = sudoku_constraint_violations(y.unsqueeze(0), spec)
            assert viol["row_viol"] == 0 and viol["col_viol"] == 0 and viol["box_viol"] == 0, (
                f"{name}: generated solution violates Sudoku rules: {viol}"
            )
    print("  All 3 procedural tasks verified (zero violations on ground-truth solutions).")


def test_forward_backward_and_bptt() -> None:
    print("[3/4] Checking forward/backward + truncated BPTT + deep supervision...")
    spec, tr, _, _ = build_datasets("sudoku6", train_samples=8, eval_samples=4, train_pool=4, seed=7)
    x = torch.stack([tr[i][0] for i in range(4)])
    y = torch.stack([tr[i][1] for i in range(4)])
    mask = torch.stack([tr[i][2] for i in range(4)])

    for arch in ("standard", "loop1d", "cclt", "cclt_pc", "cclt_v3", "cclt_v4"):
        model = build_model(arch, spec, size="tiny")
        model.train()
        out = model(x, num_loops=5, bptt_steps=2, return_all_grad_logits=True)
        assert out.logits.shape == (4, spec.target_len, spec.num_classes)
        loss = masked_ce_loss(out.logits, y, mask)
        if out.aux_logits:
            loss = loss + 0.25 * sum(masked_ce_loss(a, y, mask) for a in out.aux_logits) / len(out.aux_logits)
        if out.div_loss is not None:
            loss = loss + 0.02 * out.div_loss
        if out.bal_loss is not None:
            loss = loss + 0.01 * out.bal_loss
        if out.pc_loss is not None:
            loss = loss + 0.02 * out.pc_loss
        if out.halt_kl_loss is not None:
            loss = loss + 0.01 * out.halt_kl_loss
        loss.backward()

        grad_params = sum(1 for p in model.parameters() if p.grad is not None and p.grad.abs().sum() > 0)
        total_params = sum(1 for p in model.parameters() if p.requires_grad)
        print(f"  {arch:<8}: loss={loss.item():.4f} | tensors_with_grad={grad_params}/{total_params}")
        assert grad_params == total_params, f"{arch}: some parameters received zero/no gradients!"


def test_ood_loop_scaling_and_lesions() -> None:
    print("[4/4] Checking CCLT & CCLT-v2 OOD loop scaling (T=4 -> 16) + diagnostics + lesion hooks...")
    spec, _, _, ood = build_datasets("multiview", train_samples=8, eval_samples=4, train_pool=4, seed=9)
    x = torch.stack([ood[i][0] for i in range(4)])
    for arch in ("cclt", "cclt_pc", "cclt_v3", "cclt_v4"):
        model = build_model(arch, spec, size="tiny")
        assert isinstance(
            model,
            (CorticalColumnTransformer, CorticalColumnPCTransformer, DirectCorticalTransformer, CorticalBranchTransformer),
        )
        model.eval()

        with torch.no_grad():
            out4 = model(x, num_loops=4, return_diagnostics=True)
            out16 = model(x, num_loops=16, return_diagnostics=True)
            out_les = model(x, num_loops=4, lesion_columns={0}, return_diagnostics=True)

        assert torch.isfinite(out16.logits).all(), f"{arch}: Non-finite logits at T=16!"
        assert not torch.allclose(out4.logits, out_les.logits), f"{arch}: Lesioning column 0 had zero effect!"
        assert "mean_gates" in out4.diagnostics and "col_cos_sim" in out4.diagnostics and "lateral_attn" in out4.diagnostics
    print("  Finite states up to T=16, active lesion hook, and full diagnostics verified for v1 & v2.")


if __name__ == "__main__":
    test_parameter_parity()
    test_datasets()
    test_forward_backward_and_bptt()
    test_ood_loop_scaling_and_lesions()
    print("\nALL SMOKE TESTS PASSED.")
