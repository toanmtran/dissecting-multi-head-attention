"""Recompute the main comparisons offline. Only NumPy is required."""
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from uncertainty import paired_ci

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
SEEDS = (13, 37, 73)


def read(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_bert():
    with np.load(RESULTS / "predictions/baseline.npz", allow_pickle=False) as base:
        ids, labels = base["ids"], base["labels"]
    np.testing.assert_array_equal(ids, np.arange(872))
    check(labels.shape == (872,) and set(labels) == {0, 1}, "Unexpected labels")

    def correct(path, removed):
        with np.load(path, allow_pickle=False) as pred:
            np.testing.assert_array_equal(pred["ids"], ids, err_msg=path.name)
            np.testing.assert_array_equal(pred["labels"], labels, err_msg=path.name)
            mask, logits = pred["mask"], pred["logits"]
            check(mask.shape == (12, 12) and np.isin(mask, [0, 1]).all(), path.name)
            check((mask == 0).sum() == removed, path.name)
            check(logits.shape == (872, 2) and np.isfinite(logits).all(), path.name)
            return (logits.argmax(axis=1) == labels).astype(int)

    with (RESULTS / "evaluation_summary.csv").open(encoding="utf-8", newline="") as f:
        rows = {row["name"]: row for row in csv.DictReader(f)}
    check(len(rows) == 80, "Incomplete primary evaluation")
    predictions = {name: correct(RESULTS / f"predictions/{name}.npz", int(row["pruned"]))
                   for name, row in rows.items()}
    baseline = predictions["baseline"]
    for name, pred in predictions.items():
        delta = pred - baseline
        row = rows[name]
        np.testing.assert_allclose(pred.mean(), float(row["accuracy"]), atol=1e-12, rtol=0)
        check((delta == -1).sum() == int(row["lost_correct"]), name)
        check((delta == 1).sum() == int(row["recovered_errors"]), name)

    selection = read("results/selection.json")
    candidates = selection["results"]
    cutoff = candidates["baseline"]["accuracy"] - selection["allowed_drop_pp"] / 100
    eligible = [name for name, entry in candidates.items() if entry["accuracy"] >= cutoff]
    chosen = max(eligible, key=lambda key: int(rows[key]["pruned"]))
    check(chosen == selection["chosen"] == "iterative_s13_k58", "Selection mismatch")
    for name in ("baseline", "iterative_s13_k43", chosen):
        pred = predictions[name]
        print(f"{name:22} {pred.sum()}/872 correct ({100*pred.mean():.2f}%), "
              f"{(pred < baseline).sum()} new errors, {(pred > baseline).sum()} repairs")

    # Average the three paired differences for each sentence before resampling.
    comparisons = read("results/analysis.json")["margin_mean_comparison"]
    check([row["pruned"] for row in comparisons] == [72, 115], "Missing margin results")
    for row in comparisons:
        k = row["pruned"]
        deltas = [predictions[f"margin_s{s}_k{k}"] - predictions[f"static_s{s}_k{k}"]
                  for s in SEEDS]
        diff = np.mean(deltas, axis=0)
        gain, lo, hi = 100 * np.array([diff.mean(), *paired_ci(diff)])
        np.testing.assert_allclose([gain, lo, hi], [row["gain_pp"], row["ci_low_pp"], row["ci_high_pp"]])
        print(f"Margin minus loss at {k} removals: {gain:+.2f} pp, 95% CI [{lo:+.2f}, {hi:+.2f}]")

    follow_up = read("results/integration/bert_score_scaling.json")
    folder = RESULTS / "integration/predictions"
    diff = 100 * np.mean([correct(folder / f"raw_s{s}.npz", 72) -
                          correct(folder / f"scaled_s{s}.npz", 72) for s in SEEDS], axis=0)
    np.testing.assert_allclose(diff.mean(), follow_up["mean_raw_minus_scaled_pp"])
    np.testing.assert_allclose(paired_ci(diff), follow_up["paired_95_pp"])
    print(f"Raw minus layer-scaled at 72 removals: {diff.mean():+.2f} pp")


def check_translation():
    origin = read("team_study/provenance.json")
    for name, meta in origin["files"].items():
        digest = hashlib.sha256((ROOT / "team_study" / name).read_bytes()).hexdigest()
        check(digest == meta["sha256"], f"Changed source file: {name}")
    released = read("team_study/nmt_metrics_summary.json")["pruning_by_type_val"]
    summary = read("results/integration/team_comparisons.json")
    check(summary["commit"] == origin["commit"], "Translation source mismatch")
    roles = {row["family"]: row for row in summary["nmt_roles"]}
    for name in ("Enc-Self", "Dec-Self", "Enc-Dec"):
        row = released[name]
        full, half = [row["bleu"][row["n_pruned"].index(k)] for k in (0, 24)]
        np.testing.assert_allclose([full, half, full - half],
                                   [summary["nmt_val_baseline"], roles[name]["half_bleu"],
                                    roles[name]["half_loss_bleu"]])
        print(f"{name:10} recorded validation BLEU: {full:.2f} to {half:.2f} ({half-full:+.2f})")


if __name__ == "__main__":
    check_bert()
    check_translation()
    print("Verified 86 BERT configurations and the archived translation comparisons.")
