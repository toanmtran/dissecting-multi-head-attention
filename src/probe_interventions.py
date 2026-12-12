"""Repeat the two pictured single-head interventions on the constructed BERT sentence."""
import json

import numpy as np
import torch

from attention import set_gates
from common import ROOT, configure, load_model, save_json, tokenizer


def main():
    configure(4)
    probe = json.loads((ROOT / "results/illustration_attention.json").read_text())
    model, tokenize = load_model(), tokenizer()
    inputs = tokenize(probe["text"], return_tensors="pt")
    tokens = tokenize.convert_ids_to_tokens(inputs["input_ids"][0])
    assert tokens == probe["tokens"]
    with np.load(ROOT / "results/scores/calibration_13.npz") as scores:
        positions = [(layer, int(scores["raw"][layer].argmax())) for layer in (5, 11)]

    results = []
    with torch.inference_mode(), np.load(ROOT / "results/illustration_attention.npz") as reference:
        baseline = model(**inputs, output_attentions=True)
        np.testing.assert_allclose(baseline.logits.numpy(), reference["logits"], atol=2e-5, rtol=0)
        for layer, head in positions:
            np.testing.assert_allclose(baseline.attentions[layer][0, head].numpy(),
                                       reference["attention"][layer, head], atol=2e-6, rtol=0)
        for position in [None, *positions]:
            mask = torch.ones(1, 12, 12)
            if position is not None:
                layer, head = position
                mask[0, layer, head] = 0
            set_gates(model, mask)
            logits = model(**inputs).logits[0]
            results.append({
                "removed": [v + 1 for v in position] if position else None,
                "logits": logits.tolist(),
                "margin": float(logits[1] - logits[0]),
                "positive_probability": float(logits.softmax(dim=-1)[1]),
            })
    save_json("results/probe_interventions.json", {
        "sentence": probe["text"], "selection": "Largest seed-13 raw Taylor score within layers 6 and 12",
        "cases": results, "scope": "Constructed, unlabelled illustration; one head removed per intervention."
    })
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
