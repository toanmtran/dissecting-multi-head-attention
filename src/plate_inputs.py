"""Collect the exact observations shown in the report and teaching illustrations."""
from pathlib import Path
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def collect():
    def read(rel):
        return json.loads((ROOT / rel).read_text(encoding="utf-8"))

    evaluation = read("results/evaluation.json")
    selection = read("results/selection.json")
    comparisons = read("results/analysis.json")
    masks = read("results/masks.json")
    counts = [0] + sorted(r["pruned"] for r in evaluation.values() if r["method"] == "iterative")
    curves = {}
    for method in ("iterative", "static", "random"):
        at_count = [[100 * evaluation["baseline"]["accuracy"]]]
        for k in counts[1:]:
            at_count.append([100*r["accuracy"] for r in evaluation.values()
                             if r["method"]==method and r["pruned"]==k and (method=="random" or r["seed"]==13)])
        curves[method] = {name:[float(fn(vals)) for vals in at_count]
                          for name,fn in (("mean",np.mean),("low",np.min),("high",np.max))}
    candidates = []
    changed = []
    for k in (43,58,72):
        name = f"iterative_s13_k{k}"
        mask = np.asarray(masks[name]["mask"], dtype=int)
        assert mask.shape==(12,12) and (mask==0).sum()==k
        candidates.append(dict(k=k, on=mask.tolist(), selected_correct=round(selection["results"][name]["accuracy"]*512)))
        row = next(r for r in comparisons["rows"] if r["name"]==name)
        changed.append(dict(k=k, lost=row["lost_correct"], repaired=row["recovered_errors"]))
    tokens = read("results/illustration_attention.json")["tokens"]
    with np.load(ROOT/"results/illustration_attention.npz") as a, np.load(ROOT/"results/scores/calibration_13.npz") as s:
        maps = []
        for layer in (5,11):
            head=int(s["raw"][layer].argmax())
            matrix=a["attention"][layer,head]
            np.testing.assert_allclose(matrix.sum(1),1,atol=3e-6)
            maps.append({"layer":layer+1,"head":head+1,"weights":matrix.tolist()})
    cases = [r for r in read("results/failure_analysis.json")["cases"] if r["category"] in ("New error","Recovered error")]
    team = read("results/integration/team_comparisons.json")
    return dict(tokens=tokens, maps=maps, cases=cases, counts=counts, curves=curves, candidates=candidates,
                transitions=changed, margin=comparisons["margin_mean_comparison"], roles=team["nmt_roles"],
                nmt_baseline=team["nmt_val_baseline"], batch=read("results/integration/bert_score_scaling.json"))
