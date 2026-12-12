"""Trace the loss for the largest single gate derivative in calibration draw 13."""
import numpy as np
import torch
from torch.nn.functional import cross_entropy
from attention import set_gates
from common import ROOT, configure, load_model, load_subset, save_json, tokenizer


def main():
    configure()
    with np.load(ROOT / 'results/scores/calibration_13.npz') as archive:
        grad = archive['gradient']
        i, layer, head = map(int, np.unravel_index(abs(grad).argmax(), grad.shape))
        row = load_subset('calibration_13').iloc[i]
        assert row.idx == archive['ids'][i]
    model = load_model()
    inputs = tokenizer()(row.sentence, return_tensors='pt', truncation=True, max_length=128)
    label = torch.tensor([int(row.label)])
    gates = torch.ones(1, 12, 12, requires_grad=True)
    set_gates(model, gates)
    loss = cross_entropy(model(**inputs).logits, label)
    slope = float(torch.autograd.grad(loss, gates)[0][0, layer, head])
    np.testing.assert_allclose(slope, grad[i, layer, head], rtol=.001)
    levels = np.linspace(0, 1, 41)
    measured = []
    with torch.inference_mode():
        for level in levels:
            m = torch.ones(1, 12, 12)
            m[0, layer, head] = float(level)
            set_gates(model, m)
            measured.append(float(cross_entropy(model(**inputs).logits, label)))
    result = dict(seed=13, training_id=int(row.idx), layer=layer+1, head=head+1,
                  gate=levels.tolist(), loss=measured, slope_at_one=slope)
    save_json('results/gate_trace.json', result)
    print(row.sentence, result)


if __name__ == '__main__':
    main()
