"""Verify the team's pinned results and extract the comparisons used in the report."""
import argparse
import csv
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import spearmanr

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT / "team_study"
REPO = "https://github.com/Stevenlee206/project-58-dissecting-mha"
REV = "905699ad8b5feb800564ffa05cb1a3f3b9f162db"
NMT = "results/nmt_v2/output_nmt/"
FILES = {
    "nmt_metrics_summary.json": NMT + "nmt_metrics_summary.json",
    "nmt_importance_scores.csv": NMT + "nmt_importance_scores.csv",
    "nmt_attention_maps.png": NMT + "nmt_attention_maps.png",
    "bert_metrics_summary.json": "results/output/metrics_summary.json",
    "bert_head_scores.csv": "results/output/importance_scores.csv",
    **{f"upstream/{name}": name for name in
       ("nmt_experiments.py", "nmt_transformer.py", "pruner.py", "visualize.py")},
}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def import_commit(checkout):
    entries = {}
    for dest, source in FILES.items():
        data = subprocess.check_output(["git", "-C", str(checkout), "show", f"{REV}:{source}"])
        path = TEAM / dest
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_bytes(data)
        entries[dest] = {"upstream_path": source, "sha256": digest(data)}
    (TEAM / "provenance.json").write_text(json.dumps({"repo": REPO, "commit": REV, "files": entries}, indent=2))


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--import-from", type=Path, help="Refresh the pinned inputs from a local clone.")
    args = parser.parse_args()
    if args.import_from:
        import_commit(args.import_from)
    provenance = read_json(TEAM / "provenance.json")
    assert provenance["commit"] == REV and set(provenance["files"]) == set(FILES)
    for name, entry in provenance["files"].items():
        assert entry["upstream_path"] == FILES[name] and digest((TEAM / name).read_bytes()) == entry["sha256"]

    nmt = read_json(TEAM / "nmt_metrics_summary.json")
    types = ["Enc-Self", "Dec-Self", "Enc-Dec"]
    measures = nmt["pruning_by_type_val"]
    size = nmt["config"]["n_layers"] * nmt["config"]["n_heads"]
    assert size == 48 and nmt["total_heads"] == 3 * size
    baseline = nmt["baseline"]["val_bleu"]
    best = max((row for row in nmt["training_history"] if "val_bleu" in row), key=lambda r: r["val_bleu"])
    assert abs(best["val_bleu"] - baseline) < 1e-7
    with (TEAM / "nmt_importance_scores.csv").open(newline="") as f:
        records = list(csv.DictReader(f))
    assert len({(r["type"],r["layer"],r["head"]) for r in records}) == 144
    for row in records:
        idx = types.index(row["type"]), int(row["layer"]), int(row["head"])
        for name in ("taylor_raw", "taylor_normalized"):
            assert np.isclose(np.asarray(nmt[name])[idx], float(row[name]), rtol=1e-6)
        assert np.isclose(np.asarray(nmt["single_head_ablation"]["delta_bleu"])[idx], float(row["ablation_delta_bleu"]))
    raw = np.asarray(nmt["taylor_raw"])
    np.testing.assert_allclose(raw / np.linalg.norm(raw, axis=-1, keepdims=True),
                               nmt["taylor_normalized"], rtol=4e-7, atol=1e-7)
    roles = []
    for role in types:
        curve = measures[role]
        assert curve["n_pruned"] == [0,12,24,36,42,48] and abs(curve["bleu"][0] - baseline) < 1e-7
        index = curve["n_pruned"].index(24)
        roles.append({"family":role, "removed":curve["n_pruned"], "bleu":curve["bleu"],
                      "half_bleu":curve["bleu"][index], "half_loss_bleu":baseline - curve["bleu"][index]})
    scaling = {}
    for mode, mask_key, static_key, test_key in (
            ("scaled","iterative_masks","taylor_oneshot","test_bleu_iterative"),
            ("raw","iterative_masks_raw","taylor_raw_oneshot","test_bleu_iterative_raw")):
        last = np.ones((3, 6, 8))
        for pct in sorted(map(int,nmt[mask_key])):
            mask = np.asarray(nmt[mask_key][str(pct)])
            assert mask.shape == (3,6,8) and np.isin(mask,[0,1]).all() and (mask <= last).all()
            assert (mask == 0).sum() == round(pct / 100 * 144)
            last = mask
        halfmask = np.asarray(nmt[mask_key]["50"])
        curve = nmt["pruning_curves_val"][static_key]
        scaling[mode] = {"static_validation_bleu":curve["bleu"][curve["n_pruned"].index(72)],
                         "iterative_test_bleu":nmt[test_key]["50"],
                         "iterative_removed_by_family":(halfmask == 0).sum(axis=(1,2)).tolist()}
    with (TEAM / "bert_head_scores.csv").open(newline="") as f:
        heads=list(csv.DictReader(f))
    harm = [-float(h["ablation_delta_acc"]) for h in heads]
    bert = read_json(TEAM / "bert_metrics_summary.json")
    curve = bert["pruning_curves"]["taylor_iterative"]
    tolerated = bert["max_prunable_percent_within_tolerance"]["taylor_iterative"]["tol_1pp"]
    index = curve["percent"].index(tolerated)
    assert all(x >= bert["baseline"]["accuracy"] - .01 for x in curve["accuracy"][:index+1])
    assert curve["accuracy"][index+1] < bert["baseline"]["accuracy"] - .01
    research = {"commit": REV, "nmt_summary_sha256":provenance["files"]["nmt_metrics_summary.json"]["sha256"],
                "nmt_sizes": nmt["data_sizes"], "nmt_training_seed":nmt["config"]["seed"],
                "nmt_best_epoch":best["epoch"], "nmt_val_baseline":baseline, "nmt_test_baseline":nmt["baseline"]["test_bleu"],
                "nmt_roles":roles, "nmt_global_72":scaling,
                "peer_bert":{"dense_correct": round(872*bert["baseline"]["accuracy"]),
                    "prefix_heads_removed":curve["n_pruned"][index], "retained_correct":round(872*curve["accuracy"][index]),
                    "distinct_single_head_accuracy_changes":len(set(harm)),
                    "tied_spearman":float(spearmanr([float(h["taylor_raw"]) for h in heads],harm).statistic)}}
    dest = ROOT / "results/integration/team_comparisons.json"
    dest.parent.mkdir(exist_ok=True,parents=True)
    dest.write_text(json.dumps(research,indent=2))
    print("Verified pinned sources, 144 CSV rows, 22 nested global masks and three family curves.")
    print("Half-family BLEU losses:", [round(r["half_loss_bleu"],2) for r in roles])
    print("Half-global static, validation:", [round(x["static_validation_bleu"],2) for x in scaling.values()])


if __name__ == "__main__":
    main()
