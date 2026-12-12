"""Confidence-weighting ablation, motivated by calibration-only diagnostics."""
from __future__ import annotations
import json
import time

import numpy as np
import torch

from attention import normalized_importance, remove_lowest, set_gates
from common import ROOT, batches, configure, load_model, load_subset, save_json, tokenizer


def main():
    configure(4)
    model,tok=load_model(),tokenizer()
    masks=json.loads((ROOT/'results/masks.json').read_text())
    metadata={}
    for seed in [13,37,73]:
        frame=load_subset(f'calibration_{seed}')
        dest=ROOT/f'results/scores/margin_{seed}.npz'
        if dest.exists():
            raw=np.load(dest)['raw']
        else:
            start=time.perf_counter()
            gradients=np.zeros((len(frame),12,12),dtype=np.float32)
            logits=np.zeros((len(frame),2),dtype=np.float32)
            for ix,enc,_ in batches(frame,tok):
                gates=torch.ones(len(ix),12,12,requires_grad=True)
                set_gates(model,gates)
                z=model(**enc).logits
                g=torch.autograd.grad((z[:,1]-z[:,0]).sum(),gates)[0]
                gradients[ix]=g.detach().numpy()
                logits[ix]=z.detach().numpy()
            raw=np.abs(gradients).mean(0)
            np.savez_compressed(dest,gradient=gradients,raw=raw,logits=logits,
                                ids=frame.idx.to_numpy(),seconds=time.perf_counter()-start)
        ranked=normalized_importance(torch.from_numpy(raw))
        for count in [72,115]:
            mask,_=remove_lowest(torch.ones(12,12),ranked,count)
            masks[f'margin_s{seed}_k{count}']={
                'method':'margin','seed':seed,'pruned':count,'mask':mask.tolist()}
        z=np.load(dest)
        ce=np.load(ROOT/f'results/scores/calibration_{seed}.npz')
        p=torch.from_numpy(z['logits']).softmax(-1).numpy()
        labels=frame.label.to_numpy()
        scale=p[np.arange(len(frame)),1-labels]
        predicted=scale[:,None,None]*np.abs(z['gradient'])
        abs_error=float(np.max(np.abs(predicted-np.abs(ce['gradient']))))
        assert abs_error < 1e-4,abs_error
        contributions=np.abs(z['gradient']).sum((1,2))
        ce_contributions=np.abs(ce['gradient']).sum((1,2))
        metadata[str(seed)]={
            'ce_top5_share':float(np.sort(ce_contributions)[-5:].sum()/ce_contributions.sum()),
            'margin_top5_share':float(np.sort(contributions)[-5:].sum()/contributions.sum()),
            'ce_margin_identity_max_abs_error':abs_error,
            'calibration_accuracy':float(np.mean(z['logits'].argmax(-1)==labels))}
        print(seed,metadata[str(seed)],flush=True)
    save_json('results/masks.json',masks)
    save_json('results/margin_diagnostics.json',metadata)
    print('Added six fixed margin masks. Evaluate with run_experiments.py --stage evaluate.',flush=True)


if __name__=='__main__': main()
