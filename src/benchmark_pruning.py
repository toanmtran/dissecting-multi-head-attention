"""Physical pruning, exact logit checks, and interleaved CPU timing.

Run after the experiment suite finishes, without another model workload.
"""
from __future__ import annotations

import copy
import gc
import json
import time

import numpy as np
import torch

from common import ROOT, configure, environment, load_model, load_subset, save_json, tokenizer
from attention import set_gates


def main():
    configure(4)
    selection=json.loads((ROOT/'results/selection.json').read_text())
    masks=json.loads((ROOT/'results/masks.json').read_text())
    chosen=selection['chosen']
    mask=torch.tensor(masks[chosen]['mask'])
    if (mask.sum(-1)==0).any():
        raise ValueError('The selected physical benchmark needs at least one head in every layer.')
    tok=tokenizer()
    dense=load_model(gated=False)
    physical=load_model(gated=False)
    remove={l:torch.where(mask[l]==0)[0].tolist() for l in range(12)}
    physical.prune_heads({l:hs for l,hs in remove.items() if hs})
    n_dense=sum(p.numel() for p in dense.parameters())
    n_physical=sum(p.numel() for p in physical.parameters())
    assert n_dense-n_physical==int((mask==0).sum())*(4*768*64+3*64)
    frame=load_subset('evaluation')
    saved=np.load(ROOT/f'results/predictions/{chosen}.npz')
    assert np.array_equal(saved['ids'],frame.idx.to_numpy())
    # Check the actual operating mask over all validation examples. This checks
    # more than the toy mask in verify_core.py and preserves evaluation IDs.
    maxerr=0.;saved_error=0.;same_predictions=True;same_saved_predictions=True
    with torch.inference_mode():
        for start in range(0,len(frame),8):
            enc=tok(frame.iloc[start:start+8].sentence.tolist(),padding=True,truncation=True,max_length=128,return_tensors='pt')
            a=dense(**enc,head_mask=mask).logits
            b=physical(**enc).logits
            maxerr=max(maxerr,float((a-b).abs().max()))
            same_predictions &= bool(torch.equal(a.argmax(-1),b.argmax(-1)))
            original=torch.from_numpy(saved['logits'][start:start+len(b)])
            saved_error=max(saved_error,float((original-b).abs().max()))
            same_saved_predictions &= bool(torch.equal(original.argmax(-1),b.argmax(-1)))
    assert maxerr<1e-4 and same_predictions,(maxerr,same_predictions)
    assert saved_error<1e-4 and same_saved_predictions,(saved_error,same_saved_predictions)
    physical.save_pretrained(ROOT/'data/pruned_model',safe_serialization=True)
    tok.save_pretrained(ROOT/'data/pruned_model')
    rng=np.random.default_rng(2026)
    rows=[]
    sentence='The movie is not perfect, but it is worth watching.'
    gc.disable()
    try:
        with torch.inference_mode():
            for batch_size,length in [(1,32),(8,32),(1,64),(8,64)]:
                enc=tok([sentence]*batch_size,padding='max_length',truncation=True,max_length=length,return_tensors='pt')
                functions={'dense':lambda:dense(**enc),
                           'masked':lambda:dense(**enc,head_mask=mask),
                           'physical':lambda:physical(**enc)}
                for fn in functions.values():
                    for _ in range(8):fn()
                samples={k:[] for k in functions}
                order_log=[]
                for repeat in range(40):
                    order=rng.permutation(list(functions)).tolist();order_log.append(order)
                    for name in order:
                        start=time.perf_counter_ns();functions[name]();elapsed=(time.perf_counter_ns()-start)/1e6
                        samples[name].append(elapsed)
                for name,times in samples.items():
                    rows.append({'implementation':name,'batch_size':batch_size,'padded_length':length,
                                 'median_ms':float(np.median(times)),
                                 'p25_ms':float(np.quantile(times,.25)),
                                 'p75_ms':float(np.quantile(times,.75)),
                                 'times_ms':times,'interleaved_orders':order_log})
                print(batch_size,length,{n:round(float(np.median(v)),2) for n,v in samples.items()},flush=True)
    finally:gc.enable()
    host=environment()
    result={'mask':chosen,'pruned_heads':int((mask==0).sum()),'dense_parameters':n_dense,
            'physical_parameters':n_physical,'parameter_reduction_fraction':1-n_physical/n_dense,
            'dense_weights_mib':n_dense*4/2**20,'physical_weights_mib':n_physical*4/2**20,
            'max_validation_logit_error':maxerr,'all_validation_predictions_equal':same_predictions,
            'max_saved_prediction_logit_error':saved_error,'all_saved_predictions_equal':same_saved_predictions,
            'warmup_per_condition':8,'repetitions':40,'random_order_seed':2026,
            'hardware':f"{host['cpu_model']}; {host['logical_cpus']} logical CPUs; {host['ram_gib']:.1f} GiB RAM",
            'environment':host,'rows':rows,
            'scope':'Model forward only; fixed padded shapes; excludes tokenization, loading and I/O. IQR is timing spread, not an accuracy confidence interval.'}
    save_json('results/benchmark.json',result)
    print('Saved physically pruned checkpoint to data/pruned_model.',flush=True)


if __name__=='__main__': main()
