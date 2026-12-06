# Cortical Loop Transformers

Can a transformer solve harder puzzles by keeping several partial answers in memory? CCLT gives each branch its own state and weights. On each pass, the branches read the shared state, exchange information and write back to it. This PyTorch project compares that design with a single recurrent loop and a fixed-depth transformer. It also tests whether groups of branches can be added to a frozen language model.

[Illustrated blog](https://ajeetk.com/blog/cortical-loop-transformers/) · [Paper (PDF)](https://ajeetk.com/blog/cortical-loop-transformers/paper.pdf) · [Experiment records](runs/) · [Trained hubs](#checkpoints)

## What the runs show

| Test | Result |
| --- | --- |
| [Hard 9×9 Sudoku](runs/exp9_sudoku9_converged/results_sudoku9_base.json) | On 256 harder boards, the four-branch model solved **179** at 16 passes, the single loop **55** at 12, and the fixed-depth model **49**. These are each model’s best measured settings. At six passes the four-branch model solved 115 with fewer estimated FLOPs than the single loop at 12, but took longer per batch. |
| [Stage H multiple choice](runs/exp12_qwen4_35b_blackwell/qwen4_stageH_fair_mcq_compare.json) | At four passes, adding the hubs raised SpartQA accuracy from **34.38% to 62.50%** and BIG-Bench analogy accuracy from **66.67% to 76.19%**. ARC-Challenge fell from **96.09% to 94.53%**, and 3D chiral rotation from **54.69% to 50.00%**. |
| [Stage H masking](runs/exp12_qwen4_35b_blackwell/qwen4_stageH_arc_metrics.json) | With the spatial group masked, procedural analogy exact accuracy fell from **56.25% to 8.59%**. With the grid group masked, SpartQA rose from **62.50% to 77.34%**. This test scores the exact answer and stop token; the multiple-choice test ranks candidate answers. |

The paper reports individual training runs. The Sudoku counts are exact board solves, not correct cells. The grid experiments do not establish an official ARC-AGI solved-task score.

## Run the Sudoku experiment

Use Python 3.10+ and a PyTorch build for your hardware. The smoke test works on CPU; a CUDA GPU is recommended for the full training run. The puzzles are generated locally.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install 'torch>=2.4' numpy
python smoke_test.py

# Compare the three architectures with experiment 9's settings.
# --save-ckpt also keeps the best validation weights for each architecture.
python train.py --arch all --task sudoku9 --size base \
  --train-mode segments --segments 4 --segments-max 6 --deep-curriculum \
  --ticks-per-seg 2 --steps 10000 --lr 4.5e-4 --warmup-steps 400 \
  --batch-size 256 --train-samples 131072 --train-pool 2048 \
  --eval-samples 256 --eval-every 2000 --num-workers 4 --seed 42 \
  --inner-steps 1,1,2,2 --bal-weight 0.005 --eval-loops 2,4,6,8,12,16,32,64 \
  --save-dir outputs/sudoku9 --save-ckpt

# Read the archived scores, latencies and FLOP estimates without retraining.
python profiler.py runs/exp9_sudoku9_converged/results_sudoku9_base.json
```

## Checkpoints

The [v1.0.0 release](https://github.com/codejeet/cortical-loop-transformers/releases/tag/v1.0.0) contains two trained sets of cortical hubs. Both name **[`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)** as their frozen backbone. Each file contains hub weights and configuration for layers 11, 23 and 35. Download the backbone separately to run the graft. Earlier stages are represented in the metrics archive; separate weight files for those stages are not part of this release.

| Release asset | Contents | SHA-256 |
| --- | --- | --- |
| [qwen4_stageE_agentic_k20.pt][stage-e] | Stage E, 20 columns per hub | `a9a762191885b619bf9820bde1991c9d07a12c6afcb561c273abbb890ab89258` |
| [qwen4_stageH_arc_k32.pt][stage-h] | Stage H, 32 columns per hub | `57aec1eebaab2682e84892daa3c4b67f9f3838f4f5351669c40dec2008beda75` |
| [SHA256SUMS.txt][sums] | Checksums for both weight files | `84ab7a3f843457d3665e6bb11b4a9d640fa508d5237c9c1bd3f41c49695d3c86` |

[stage-e]: https://github.com/codejeet/cortical-loop-transformers/releases/download/v1.0.0/qwen4_stageE_agentic_k20.pt
[stage-h]: https://github.com/codejeet/cortical-loop-transformers/releases/download/v1.0.0/qwen4_stageH_arc_k32.pt
[sums]: https://github.com/codejeet/cortical-loop-transformers/releases/download/v1.0.0/SHA256SUMS.txt

```bash
gh release download v1.0.0 -R codejeet/cortical-loop-transformers -D checkpoints
(cd checkpoints && sha256sum -c SHA256SUMS.txt)
```

To inspect a verified hub file without loading the backbone:

```python
import torch
p = torch.load('checkpoints/qwen4_stageH_arc_k32.pt', weights_only=True, map_location='cpu', mmap=True)
print(p['model_id'], p['graft_layers'], p['meta'])
```

To train the next stage from E, use a CUDA system with enough memory for the frozen 35B FP8 model, its activations and the trainable hubs. Install `datasets`, `accelerate`, and a `transformers` build with `Qwen4MoeForConditionalGeneration` support. This example starts a spatial graft; see the [recorded stage F config](runs/exp12_qwen4_35b_blackwell/qwen4_stageF_rotation_metrics.json) for all settings used in the paper.

```bash
python qwen4_cortical_grow.py --stage stage_f \
  --model-id Qwen/Qwen4-35B-A3B-FP8 \
  --expand-from checkpoints/qwen4_stageE_agentic_k20.pt --add-cols 4 --freeze-old-cols \
  --save-ckpt outputs/qwen4_stageF_rotation_k24.pt --save-json outputs/stageF.json
```

The 11 scratch-training JSONs record `save_ckpt: false`. `stage2_graft.py` writes evaluation JSON, not weights. The Qwen trainer saves hub states and can resume or expand them. Seven archived metrics files have their machine-specific backup destination redacted; the scores and training settings are unchanged.

## Repository guide

- `models.py`, `tasks.py`, `train.py`: scratch architectures, puzzle generators and training loop.
- `smoke_test.py`, `profiler.py`: dataset and model checks, plus FLOP and latency comparisons.
- `stage2_graft.py`, `qwen4_cortical_grow.py`: frozen-backbone grafts and multi-stage hub growth.
- [`runs/`](runs/): 24 result JSONs, including depth sweeps, masking tests and stage comparisons.
- [`publication/`](publication/): [paper source](publication/paper.tex), [PDF](publication/paper.pdf), figures, evidence extraction, a standalone blog, social images and an AI-authored evidence review. Build the paper with two `pdflatex paper.tex` passes from that directory.

## Citation

```bibtex
@misc{corticallooplab2026,
  author = {{Cortical Loop Lab}},
  title  = {Cortical Loop Transformers: A Novel Multi-Lobe Architecture for Large Language Models},
  year   = {2026},
  url    = {https://ajeetk.com/blog/cortical-loop-transformers/paper.pdf}
}
```

[MIT license](LICENSE) for the project's software. External models and datasets retain their own terms. The historical cortex drawing is by Santiago Ramón y Cajal (1899); see the [source plate](https://commons.wikimedia.org/wiki/File:Cajal_cortex_drawings.png).
