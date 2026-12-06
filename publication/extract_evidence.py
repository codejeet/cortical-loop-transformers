"""Rebuild the compact, aggregate-only publication data from the experiment archive."""
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = OUT.parent
sys.path.insert(0, str(ROOT))
from models import build_model
from profiler import estimate_forward_flops
from tasks import get_task_spec

def read(pattern):
    matches = list((ROOT / "runs").glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected one archive for {pattern}, found {matches}")
    return json.loads(matches[0].read_text())

grid = read("exp9*/*.json")["results"]
spec = get_task_spec("sudoku9")
sudoku = {}
for arch, result in grid.items():
    model = build_model(arch, spec, size="base")
    sudoku[arch] = {
        tick: {
            "id": round(v["val_id"]["exact_match"] * 256),
            "ood": round(v["test_ood"]["exact_match"] * 256),
            "ms": v["test_ood"]["ms_per_batch"],
            "gf": estimate_forward_flops(model, spec, int(tick)) / 1e9,
        }
        for tick, v in result["scaling"].items()
    }
blocks = grid["cclt_v4"]["lesion_study"]["results"]
ablation = {}
for label, name in [("Full", "exp4"), ("No lateral", "exp7a"), ("Reset state", "exp7b"), ("One step each", "exp7c")]:
    scale = read(name + "*/*.json")["results"]["cclt_v4"]["scaling"]
    ablation[label] = {t: round(v["test_ood"]["exact_match"] * 256) for t, v in scale.items()}

stage_files = ["A_metrics", "B_metrics", "C_fable5_deep_shuffled_metrics", "D_math_metrics",
               "E_agentic_metrics", "F_rotation_metrics", "G_analogy_metrics", "H_arc_metrics"]
stages, routing = [], {}
for index, suffix in enumerate(stage_files):
    stage = chr(65 + index)
    run = read("exp12*/qwen4_stage" + suffix + ".json")
    stages.append({"id": stage, "params": run["total_hub_params"], "steps": run["config"]["steps"]})
    diag = run["lesions"]["intact_state"].get("diagnostics")
    if diag:
        routing[stage] = {}
        for layer, stats in diag.items():
            mat = stats["lateral_attn"]
            n = len(mat) // 4
            # Sum incoming mass over the four source columns, then average over recipients.
            routing[stage][layer] = [[sum(mat[i][j] for i in range(4*r,4*r+4)
                                             for j in range(4*s,4*s+4))/4
                                      for s in range(n)] for r in range(n)]
stage_h = run
metrics = {"state_id":"State tracking", "dag_id":"Modular DAG", "rot3d_id":"3D rotation",
           "spartqa":"SpartQA", "analogy_id":"Procedural analogy", "bb_analogy":"BIG-Bench analogy",
           "arc_chal":"ARC-Challenge", "kimi_val":"Kimi", "code_val":"OpenCodeReasoning",
           "fable_val":"FABLE.5", "math_val":"OpenR1-Math", "agentic_val":"Hermes",
           "stepgame_val":"StepGame", "word_analogy_val":"Word analogies",
           "rearc_val":"RE-ARC", "arc_agi2_val":"ARC-AGI-2"}
lesions = {}
for key, name in metrics.items():
    is_loss = key.endswith("_val")
    measure = "loss" if is_loss else "exact_acc"
    before = (stage_h["hf_eval"] if is_loss else stage_h["scaling"]["4"])[key][measure]
    after = [v[key][measure] for k,v in stage_h["lesions"].items() if k.startswith("lesion_stage")]
    assert len(after) == 8
    lesions[key] = {"name":name,"unit":"NLL" if is_loss else "accuracy","intact":before,"masked":after}
bundle = {"sudoku":sudoku,"ablations":ablation,"stages":stages,"routing":routing,
          "lesions":lesions,"fourBranch":blocks["intact"]["diagnostics"],
          "fair":read("exp12*/*fair_mcq*")}
(OUT / "evidence.json").write_text(json.dumps(bundle,indent=2) + "\n")
