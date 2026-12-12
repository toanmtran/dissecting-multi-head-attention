"""Evaluate six matched BERT masks using the Multi30k batch-gradient convention."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from uncertainty import paired_ci
from attention import normalized_importance, remove_lowest
from common import ROOT, configure, file_hash, load_model, load_subset, predict, save_json, tokenizer

OUT = ROOT / "results/integration"
PROTOCOL = ROOT / "research/integration_protocol.json"


def make_masks(seed, config, split_ids):
    path = ROOT / f"results/scores/calibration_{seed}.npz"
    with np.load(path) as record:
        gradients = record["gradient"].astype(np.float64)
        assert np.array_equal(record["ids"], split_ids)
        assert np.all(record["mask"] == 1)
    size = config["batch_size"]
    assert gradients.shape == (128, 12, 12) and len(gradients) % size == 0
    batch_means = gradients.reshape(-1, size, 12, 12).mean(axis=1)
    raw = torch.from_numpy(np.abs(batch_means).mean(axis=0))
    full = torch.ones_like(raw, dtype=torch.float32)
    masks = {}
    for name, scores in (("scaled", normalized_importance(raw)), ("raw", raw)):
        masks[name], _ = remove_lowest(full, scores, config["remove"])
    return masks, file_hash(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evaluate", action="store_true", help="Run CPU inference for missing masks.")
    args = parser.parse_args()
    configure()
    config = json.loads(PROTOCOL.read_text())["bert"]
    splits = json.loads((ROOT / "data/splits.json").read_text())
    manifest = json.loads((ROOT / "data/input_manifest.json").read_text())
    frame = load_subset("evaluation")
    labels = frame.label.to_numpy()
    predictions = OUT / "predictions"
    predictions.mkdir(exist_ok=True, parents=True)
    rows, differences = [], []
    model = tok = None
    for seed in config["calibration_seeds"]:
        masks, score_hash = make_masks(seed, config, splits[f"calibration_{seed}"])
        correct = {}
        row = {"seed": seed, "calibration_sha256": score_hash}
        for method, mask in masks.items():
            path = predictions / f"{method}_s{seed}.npz"
            identity = hashlib.sha256((file_hash(PROTOCOL) + score_hash + json.dumps(manifest, sort_keys=True)).encode()).hexdigest()
            if not path.exists():
                if not args.evaluate:
                    raise RuntimeError(f"Missing {path.name}. Run with --evaluate to generate its predictions.")
                if model is None:
                    model, tok = load_model(), tokenizer()
                result = predict(model, frame, tok, mask)
                tmp = path.with_suffix(".partial.npz")
                np.savez_compressed(tmp, ids=frame.idx.to_numpy(), labels=labels, mask=mask.numpy(),
                                    logits=result["logits"], losses=result["losses"], identity=identity)
                tmp.replace(path)
                print(f"Evaluated {method}, seed {seed}, on {len(frame)} sentences.", flush=True)
            with np.load(path) as record:
                assert record["identity"].item() == identity and np.array_equal(record["mask"], mask.numpy())
                assert np.array_equal(record["ids"], frame.idx) and np.array_equal(record["labels"], labels)
                logits = record["logits"]
                assert logits.shape == (872, 2) and np.isfinite(logits).all()
                correct[method] = (logits.argmax(axis=1) == labels).astype(int)
                row[method] = {"correct": int(correct[method].sum()), "accuracy_pct": float(100 * correct[method].mean()),
                               "mean_loss": float(record["losses"].mean()), "prediction_sha256": file_hash(path)}
        delta = correct["raw"] - correct["scaled"]
        row.update(raw_minus_scaled_pp=float(100 * delta.mean()), paired_95_pp=paired_ci(100 * delta),
                   shared_removed_heads=int(((masks["raw"] == 0) & (masks["scaled"] == 0)).sum()))
        rows.append(row)
        differences.append(delta)
    paired = np.mean(differences, axis=0) * 100
    summary = {"rows": rows, "n": len(labels), "budget": config["remove"], "mean_raw_minus_scaled_pp": float(paired.mean()),
               "paired_95_pp": paired_ci(paired), "mean_accuracy_pct": {
                   m: float(np.mean([row[m]["accuracy_pct"] for row in rows])) for m in ("scaled", "raw")}}
    save_json(OUT / "bert_score_scaling.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
