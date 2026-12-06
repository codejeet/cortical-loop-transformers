"""Zero-disk procedural reasoning tasks for cortical-column looped transformers.

All training, validation, and hard-OOD test data are synthesized in RAM with
strictly disjoint RNG seeds and base templates (zero dataset bytes on disk).

Supported tasks:
  - sudoku6:   6x6 Sudoku (2x3 boxes, 36 cells). Fast iteration & constraint analysis.
  - sudoku9:   9x9 Sudoku (3x3 boxes, 81 cells). Full constraint-satisfaction benchmark.
  - multiview: Thousand-Brains-inspired multi-view consensus task. Four partial,
               noisy views of a structured latent 6x6 grid must be reconciled into
               the ground-truth grid.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import Dataset


@dataclass(frozen=True)
class TaskSpec:
    name: str
    seq_len: int
    vocab_size: int        # Input token vocab size
    num_classes: int       # Target classes (0..num_classes-1)
    target_len: int        # Number of output positions evaluated (last target_len tokens)
    grid_h: int
    grid_w: int
    box_h: int
    box_w: int
    num_views: int = 1     # >1 for multi-view consensus


# ---------------------------------------------------------------------------
# Fast bitmask Sudoku engine (supports both 6x6 and 9x9 with unique solutions)
# ---------------------------------------------------------------------------

class _SudokuEngine:
    """Bitmask Sudoku generator/solver with exact uniqueness verification."""

    def __init__(self, n: int, box_h: int, box_w: int):
        assert n == box_h * box_w
        self.n = n
        self.box_h = box_h
        self.box_w = box_w
        self.num_cells = n * n
        self.full_mask = (1 << n) - 1

        self.cell_row = [i // n for i in range(self.num_cells)]
        self.cell_col = [i % n for i in range(self.num_cells)]
        self.cell_box = [
            (r // box_h) * (n // box_w) + (c // box_w)
            for r, c in zip(self.cell_row, self.cell_col)
        ]

    def generate_solved(self, rng: random.Random) -> List[int]:
        """Generate a uniformly randomized valid solved N x N grid (values 1..N)."""
        n = self.n
        grid = [0] * self.num_cells
        row_m = [0] * n
        col_m = [0] * n
        box_m = [0] * n

        def backtrack(filled: int) -> bool:
            if filled == self.num_cells:
                return True
            # MRV heuristic: choose empty cell with fewest legal candidates
            best_idx = -1
            best_cand = 0
            best_cnt = n + 1
            for idx in range(self.num_cells):
                if grid[idx] == 0:
                    r, c, b = self.cell_row[idx], self.cell_col[idx], self.cell_box[idx]
                    cand = self.full_mask & ~(row_m[r] | col_m[c] | box_m[b])
                    if cand == 0:
                        return False
                    cnt = cand.bit_count()
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_idx = idx
                        best_cand = cand
                        if cnt == 1:
                            break

            # Extract candidate digits and shuffle for diversity
            digits = []
            m = best_cand
            while m:
                lsb = m & -m
                digits.append(lsb.bit_length() - 1)
                m ^= lsb
            rng.shuffle(digits)

            r, c, b = self.cell_row[best_idx], self.cell_col[best_idx], self.cell_box[best_idx]
            for d in digits:
                bit = 1 << d
                grid[best_idx] = d + 1
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[b] |= bit
                if backtrack(filled + 1):
                    return True
                grid[best_idx] = 0
                row_m[r] ^= bit
                col_m[c] ^= bit
                box_m[b] ^= bit
            return False

        ok = backtrack(0)
        assert ok, "Failed to generate solved Sudoku grid"
        return grid

    def count_solutions(self, puzzle: List[int], limit: int = 2) -> int:
        """Count solutions up to `limit` using MRV bitmask search."""
        n = self.n
        grid = list(puzzle)
        row_m = [0] * n
        col_m = [0] * n
        box_m = [0] * n
        empties = 0

        for idx, val in enumerate(grid):
            if val == 0:
                empties += 1
            else:
                bit = 1 << (val - 1)
                r, c, b = self.cell_row[idx], self.cell_col[idx], self.cell_box[idx]
                if (row_m[r] | col_m[c] | box_m[b]) & bit:
                    return 0
                row_m[r] |= bit
                col_m[c] |= bit
                box_m[b] |= bit

        found = 0

        def search(rem: int) -> None:
            nonlocal found
            if found >= limit:
                return
            if rem == 0:
                found += 1
                return
            best_idx = -1
            best_cand = 0
            best_cnt = n + 1
            for idx in range(self.num_cells):
                if grid[idx] == 0:
                    r, c, b = self.cell_row[idx], self.cell_col[idx], self.cell_box[idx]
                    cand = self.full_mask & ~(row_m[r] | col_m[c] | box_m[b])
                    if cand == 0:
                        return
                    cnt = cand.bit_count()
                    if cnt < best_cnt:
                        best_cnt = cnt
                        best_idx = idx
                        best_cand = cand
                        if cnt == 1:
                            break
            r, c, b = self.cell_row[best_idx], self.cell_col[best_idx], self.cell_box[best_idx]
            m = best_cand
            while m and found < limit:
                lsb = m & -m
                d = lsb.bit_length()
                grid[best_idx] = d
                row_m[r] |= lsb
                col_m[c] |= lsb
                box_m[b] |= lsb
                search(rem - 1)
                grid[best_idx] = 0
                row_m[r] ^= lsb
                col_m[c] ^= lsb
                box_m[b] ^= lsb
                m ^= lsb

        search(empties)
        return found

    def make_unique_puzzle(
        self,
        rng: random.Random,
        target_clues: int,
        max_attempts: int = 80,
    ) -> Tuple[List[int], List[int]]:
        """Create a (puzzle, solution) pair guaranteed to have a unique solution."""
        sol = self.generate_solved(rng)
        puzzle = list(sol)
        order = list(range(self.num_cells))
        rng.shuffle(order)

        clues = self.num_cells
        checks = 0
        for idx in order:
            if clues <= target_clues or checks >= max_attempts:
                break
            saved = puzzle[idx]
            puzzle[idx] = 0
            checks += 1
            if self.count_solutions(puzzle, limit=2) == 1:
                clues -= 1
            else:
                puzzle[idx] = saved
        return puzzle, sol

    def apply_symmetry(
        self,
        puzzle: List[int],
        sol: List[int],
        rng: random.Random,
    ) -> Tuple[List[int], List[int]]:
        """Apply a random Sudoku isomorphism (preserves uniqueness exactly)."""
        n = self.n
        n_bands = n // self.box_h
        n_stacks = n // self.box_w

        # 1. Digit permutation (0 stays 0)
        dperm = list(range(1, n + 1))
        rng.shuffle(dperm)
        digit_map = [0] + dperm

        # 2. Row permutation (permute bands, then rows inside each band)
        bands = list(range(n_bands))
        rng.shuffle(bands)
        row_order: List[int] = []
        for b in bands:
            inner = [b * self.box_h + i for i in range(self.box_h)]
            rng.shuffle(inner)
            row_order.extend(inner)

        # 3. Column permutation (permute stacks, then cols inside each stack)
        stacks = list(range(n_stacks))
        rng.shuffle(stacks)
        col_order: List[int] = []
        for s in stacks:
            inner = [s * self.box_w + i for i in range(self.box_w)]
            rng.shuffle(inner)
            col_order.extend(inner)

        # 4. Optional transpose when boxes are square (9x9)
        do_transpose = (self.box_h == self.box_w) and (rng.random() < 0.5)

        out_p = [0] * self.num_cells
        out_s = [0] * self.num_cells
        for r_new, r_old in enumerate(row_order):
            for c_new, c_old in enumerate(col_order):
                old_idx = r_old * n + c_old
                if do_transpose:
                    new_idx = c_new * n + r_new
                else:
                    new_idx = r_new * n + c_new
                out_p[new_idx] = digit_map[puzzle[old_idx]]
                out_s[new_idx] = digit_map[sol[old_idx]]
        return out_p, out_s


class ProceduralSudokuDataset(Dataset):
    """Zero-disk Sudoku dataset with fast isomorphism amplification.

    Generates `pool_size` independent unique-solution base puzzles in RAM once
    (disjoint RNG seeds between train/val/ood splits), then applies full
    Sudoku-group symmetries on the fly during training so the GPU is never
    CPU-starved while maintaining exact solution uniqueness.
    """

    def __init__(
        self,
        n: int,
        box_h: int,
        box_w: int,
        clue_range: Tuple[int, int],
        num_samples: int,
        pool_size: int,
        seed: int,
        augment: bool = True,
    ):
        self.engine = _SudokuEngine(n, box_h, box_w)
        self.n = n
        self.num_samples = num_samples
        self.augment = augment
        self.seed = seed

        rng = random.Random(seed)
        self.pool: List[Tuple[List[int], List[int]]] = []
        lo, hi = clue_range
        max_attempts = n * n
        for _ in range(pool_size):
            target = rng.randint(lo, hi)
            self.pool.append(
                self.engine.make_unique_puzzle(rng, target_clues=target, max_attempts=max_attempts)
            )

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        base_p, base_s = self.pool[idx % len(self.pool)]
        if self.augment:
            rng = random.Random((self.seed * 1_000_003) ^ (idx * 2_654_435_761) ^ random.getrandbits(32))
            p, s = self.engine.apply_symmetry(base_p, base_s, rng)
        else:
            p, s = base_p, base_s

        x = torch.tensor(p, dtype=torch.long)            # 0 = blank, 1..N = clues
        y = torch.tensor([v - 1 for v in s], dtype=torch.long)  # 0..N-1 target classes
        blank_mask = (x == 0)
        return x, y, blank_mask


# ---------------------------------------------------------------------------
# Multi-View Consensus Grid (Thousand-Brains inspired sensorimotor task)
# ---------------------------------------------------------------------------

class MultiViewConsensusDataset(Dataset):
    """Thousand-Brains-inspired multi-view latent reconstruction task.

    A hidden 6x6 grid of symbols (0..5) is generated from 3 coupled structural rules:
      1. Base modular coordinate law: (a*r + b*c + phase) % 6
      2. A hidden 2x2 "object patch" stamped at a random anchor (r0, c0) with
         a distinct symbol shift (+patch_shift % 6)
      3. A hidden diagonal coupling rule (+diag_shift % 6 on both diagonals)

    The model never sees the clean grid. Instead it receives K=4 noisy,
    heavily masked partial views (each view uses a different spatial aperture:
    row strips, col strips, 3x3 quadrant, and sparse random glimpses, plus
    symbol corruption), followed by 36 consensus query tokens.
    """

    def __init__(
        self,
        num_samples: int,
        seed: int,
        mask_prob: float = 0.62,
        noise_prob: float = 0.10,
        fixed: bool = False,
    ):
        self.num_samples = num_samples
        self.seed = seed
        self.mask_prob = mask_prob
        self.noise_prob = noise_prob
        self.fixed = fixed
        self.h = 6
        self.w = 6
        self.num_cells = 36
        self.num_symbols = 6
        self.num_views = 4
        # Vocab: 0 = MASK, 1..6 = symbol+1, 7 = QUERY token
        self.mask_tok = 0
        self.query_tok = self.num_symbols + 1

        self._cache: Optional[List[Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]] = None
        if fixed:
            rng = random.Random(seed)
            self._cache = [self._sample_one(rng) for _ in range(num_samples)]

    def _sample_one(self, rng: random.Random) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h, w, C = self.h, self.w, self.num_symbols
        a = rng.choice([1, 2, 3, 4, 5])
        b = rng.choice([1, 2, 3, 4, 5])
        phase = rng.randrange(C)
        r0 = rng.randrange(h - 1)
        c0 = rng.randrange(w - 1)
        patch_shift = rng.randrange(1, C)
        diag_shift = rng.randrange(1, C)

        grid = [0] * self.num_cells
        for r in range(h):
            for c in range(w):
                val = (a * r + b * c + phase) % C
                if r0 <= r <= r0 + 1 and c0 <= c <= c0 + 1:
                    val = (val + patch_shift) % C
                if r == c or (r + c == h - 1):
                    val = (val + diag_shift) % C
                grid[r * w + c] = val

        tokens: List[int] = []
        active_rows = set(rng.sample(range(h), k=2))
        active_cols = set(rng.sample(range(w), k=2))
        qr = rng.randrange(0, h - 2)
        qc = rng.randrange(0, w - 2)

        for v in range(self.num_views):
            for r in range(h):
                for c in range(w):
                    val = grid[r * w + c]
                    if v == 0:
                        visible = (r in active_rows) and (rng.random() > self.mask_prob * 0.45)
                    elif v == 1:
                        visible = (c in active_cols) and (rng.random() > self.mask_prob * 0.45)
                    elif v == 2:
                        visible = (qr <= r < qr + 3 and qc <= c < qc + 3) and (
                            rng.random() > self.mask_prob * 0.35
                        )
                    else:
                        visible = rng.random() > self.mask_prob

                    if not visible:
                        tokens.append(self.mask_tok)
                    else:
                        if rng.random() < self.noise_prob:
                            val = (val + rng.randrange(1, C)) % C
                        tokens.append(val + 1)

        tokens.extend([self.query_tok] * self.num_cells)

        x = torch.tensor(tokens, dtype=torch.long)
        y = torch.tensor(grid, dtype=torch.long)
        eval_mask = torch.ones(self.num_cells, dtype=torch.bool)
        return x, y, eval_mask

    def __len__(self) -> int:
        return self.num_samples

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self._cache is not None:
            return self._cache[idx]
        rng = random.Random((self.seed * 1_000_003) ^ (idx * 2_654_435_761) ^ random.getrandbits(32))
        return self._sample_one(rng)


# ---------------------------------------------------------------------------
# Task Registry & Constraint-Violation Diagnostics
# ---------------------------------------------------------------------------

def get_task_spec(task_name: str) -> TaskSpec:
    if task_name == "sudoku6":
        return TaskSpec(
            name="sudoku6",
            seq_len=36,
            vocab_size=7,     # 0=blank, 1..6=digits
            num_classes=6,
            target_len=36,
            grid_h=6,
            grid_w=6,
            box_h=2,
            box_w=3,
            num_views=1,
        )
    if task_name == "sudoku9":
        return TaskSpec(
            name="sudoku9",
            seq_len=81,
            vocab_size=10,    # 0=blank, 1..9=digits
            num_classes=9,
            target_len=81,
            grid_h=9,
            grid_w=9,
            box_h=3,
            box_w=3,
            num_views=1,
        )
    if task_name == "multiview":
        return TaskSpec(
            name="multiview",
            seq_len=4 * 36 + 36,  # 4 views + 1 consensus query grid = 180
            vocab_size=8,         # 0=mask, 1..6=symbols, 7=query
            num_classes=6,
            target_len=36,
            grid_h=6,
            grid_w=6,
            box_h=2,
            box_w=3,
            num_views=5,          # 4 sensorimotor views + 1 query plane
        )
    raise ValueError(f"Unknown task: {task_name}")


def build_datasets(
    task_name: str,
    train_samples: int = 32768,
    eval_samples: int = 256,
    train_pool: int = 512,
    seed: int = 42,
) -> Tuple[TaskSpec, Dataset, Dataset, Dataset]:
    """Return (spec, train_ds, val_id_ds, test_ood_ds) with strictly disjoint seeds."""
    spec = get_task_spec(task_name)

    if task_name == "sudoku6":
        train_ds = ProceduralSudokuDataset(
            n=6, box_h=2, box_w=3, clue_range=(13, 19),
            num_samples=train_samples, pool_size=train_pool, seed=seed, augment=True,
        )
        val_id = ProceduralSudokuDataset(
            n=6, box_h=2, box_w=3, clue_range=(13, 19),
            num_samples=eval_samples, pool_size=eval_samples, seed=seed + 10_000, augment=False,
        )
        test_ood = ProceduralSudokuDataset(
            n=6, box_h=2, box_w=3, clue_range=(8, 12),
            num_samples=eval_samples, pool_size=eval_samples, seed=seed + 20_000, augment=False,
        )
        return spec, train_ds, val_id, test_ood

    if task_name == "sudoku9":
        train_ds = ProceduralSudokuDataset(
            n=9, box_h=3, box_w=3, clue_range=(32, 42),
            num_samples=train_samples, pool_size=train_pool, seed=seed, augment=True,
        )
        val_id = ProceduralSudokuDataset(
            n=9, box_h=3, box_w=3, clue_range=(32, 42),
            num_samples=eval_samples, pool_size=eval_samples, seed=seed + 10_000, augment=False,
        )
        test_ood = ProceduralSudokuDataset(
            n=9, box_h=3, box_w=3, clue_range=(23, 30),
            num_samples=eval_samples, pool_size=eval_samples, seed=seed + 20_000, augment=False,
        )
        return spec, train_ds, val_id, test_ood

    if task_name == "multiview":
        train_ds = MultiViewConsensusDataset(
            num_samples=train_samples, seed=seed, mask_prob=0.58, noise_prob=0.08, fixed=False,
        )
        val_id = MultiViewConsensusDataset(
            num_samples=eval_samples, seed=seed + 10_000, mask_prob=0.58, noise_prob=0.08, fixed=True,
        )
        test_ood = MultiViewConsensusDataset(
            num_samples=eval_samples, seed=seed + 20_000, mask_prob=0.72, noise_prob=0.18, fixed=True,
        )
        return spec, train_ds, val_id, test_ood

    raise ValueError(f"Unknown task: {task_name}")


def sudoku_constraint_violations(
    preds: torch.Tensor,
    spec: TaskSpec,
) -> Dict[str, float]:
    """Compute average duplicate violations per board for row, col, and box frames.

    Useful during cortical-column lesion studies to detect whether individual
    columns specialized on distinct constraint frames.
    """
    assert spec.name.startswith("sudoku")
    bsz = preds.shape[0]
    n = spec.grid_h
    grid = preds.view(bsz, n, n).cpu()

    row_viol = 0
    col_viol = 0
    box_viol = 0
    for b in range(bsz):
        g = grid[b]
        for r in range(n):
            row_viol += n - int(torch.unique(g[r, :]).numel())
        for c in range(n):
            col_viol += n - int(torch.unique(g[:, c]).numel())
        for br in range(0, n, spec.box_h):
            for bc in range(0, n, spec.box_w):
                patch = g[br : br + spec.box_h, bc : bc + spec.box_w].reshape(-1)
                box_viol += n - int(torch.unique(patch).numel())

    return {
        "row_viol": row_viol / bsz,
        "col_viol": col_viol / bsz,
        "box_viol": box_viol / bsz,
    }
