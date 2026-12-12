"""Fix calibration/selection sets before evaluating any pruning strategy."""
import json
import re

import numpy as np

from common import ROOT, read_data, save_json, tokenizer


def canonical(text):
    return re.sub(r"\s+", " ", text.lower()).strip()


def main():
    train, val = read_data("train"), read_data("validation")
    # Avoid exact text duplicates within/between our subsets and validation.
    val_keys = {canonical(x) for x in val.sentence}
    train["key"] = train.sentence.map(canonical)
    pool = train[~train.key.isin(val_keys)].drop_duplicates("key").copy()
    # Sentiment phrases are part of SST-2; use sentence-like rows to reduce the
    # calibration/evaluation length mismatch, fixed independently of predictions.
    pool = pool[pool.sentence.str.split().str.len() >= 8]
    used = set()
    manifest = {}
    for name, size, seed in [("selection", 512, 901), ("calibration_13", 128, 13),
                             ("calibration_37", 128, 37), ("calibration_73", 128, 73)]:
        rng = np.random.default_rng(seed)
        ids = []
        for label in [0, 1]:
            candidates = pool[(pool.label == label) & ~pool.idx.isin(used)].idx.to_numpy()
            chosen = rng.choice(candidates, size // 2, replace=False).tolist()
            ids.extend(chosen)
            used.update(chosen)
        rng.shuffle(ids)
        manifest[name] = ids
    save_json("data/splits.json", manifest)
    tok = tokenizer()
    lengths = [len(x) for x in tok(val.sentence.tolist(), truncation=False)["input_ids"]]
    save_json("data/data_summary.json", {
        "train_count": len(train), "validation_count": len(val),
        "validation_labels": val.label.value_counts().sort_index().to_dict(),
        "eligible_unique_train_rows": len(pool), "minimum_calibration_words": 8,
        "validation_token_lengths": {"min": min(lengths), "median": float(np.median(lengths)),
                                      "max": max(lengths), "over_128": sum(x > 128 for x in lengths)},
        "selection_n": 512, "calibration_n_per_seed": 128, "seeds": [13, 37, 73],
        "notes": "No exact normalized text overlap. Related SST phrases can share source sentences; original tree IDs are absent in GLUE."})
    print((ROOT / "data/data_summary.json").read_text())


if __name__ == "__main__":
    main()
