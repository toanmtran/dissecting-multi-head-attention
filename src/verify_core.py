"""Numerical checks that could invalidate the scientific conclusions."""
import copy
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from attention import install_gates, set_gates
from common import configure, environment, load_model, save_json, tokenizer


def main():
    configure()
    tok = tokenizer()
    texts = ["The film was moving, funny and beautifully acted.",
             "The story is dull and painfully predictable.",
             "It is not a great movie, but it is enjoyable."]
    # A deliberately opposed label prevents saturated, nearly-zero CE gradients
    # from making the finite-difference check vacuous. This is a numerical test.
    labels = torch.tensor([0, 0, 1])
    enc = tok(texts, padding=True, return_tensors="pt")
    model = load_model(gated=False)
    with torch.inference_mode():
        reference = model(**enc, output_attentions=True)
    install_gates(model)
    with torch.inference_mode():
        custom = model(**enc, output_attentions=True)
    parity = float((reference.logits - custom.logits).abs().max())
    attention_parity = max(float((a-b).abs().max()) for a,b in zip(reference.attentions,custom.attentions))
    assert parity < 2e-5, parity
    assert attention_parity < 2e-6, attention_parity
    gates = torch.ones(3, 12, 12, requires_grad=True)
    set_gates(model, gates)
    logits = model(**enc).logits
    grads = torch.autograd.grad(F.cross_entropy(logits, labels, reduction="sum"), gates)[0]
    # Sum loss plus independent per-example gates must equal separate forwards.
    single_grad = []
    for i in range(3):
        one = torch.ones(1, 12, 12, requires_grad=True)
        set_gates(model, one)
        loss = F.cross_entropy(model(**{k:v[i:i+1] for k,v in enc.items()}).logits, labels[i:i+1])
        single_grad.append(torch.autograd.grad(loss,one)[0][0])
    independent_error = float((torch.stack(single_grad)-grads).abs().max())
    assert independent_error < 3e-5, independent_error
    flat = int(grads[0].abs().argmax())
    layer, head = divmod(flat,12)
    eps = 0.005
    values=[]
    for delta in [-eps,eps]:
        m = torch.ones(3,12,12)
        m[0,layer,head] += delta
        set_gates(model,m)
        with torch.inference_mode():
            values.append(float(F.cross_entropy(model(**enc).logits,labels,reduction="none")[0]))
    numerical = (values[1]-values[0])/(2*eps)
    analytical = float(grads[0,layer,head])
    assert abs(analytical) > 1e-3, analytical
    assert abs(numerical-analytical) < abs(analytical)*0.02, (numerical,analytical)
    # Arbitrary structured pruning should match masking, without retraining.
    mask = torch.ones(12,12)
    prune = {0:[0,3,5], 5:[2,4,7,9], 11:[1,8]}
    for l,heads in prune.items():
        mask[l,heads]=0
    set_gates(model,mask[None].expand(3,-1,-1))
    with torch.inference_mode():
        masked_logits=model(**enc).logits
    physical = load_model(gated=False)
    physical.prune_heads(prune)
    with torch.inference_mode():
        physical_logits=physical(**enc).logits
    physical_error=float((masked_logits-physical_logits).abs().max())
    assert physical_error < 2e-5,physical_error
    del physical
    set_gates(model,None)
    timings={}
    bench=tok([texts[0]]*8,padding="max_length",max_length=32,return_tensors="pt")
    for threads in [2,4,8]:
        torch.set_num_threads(threads)
        with torch.inference_mode():
            for _ in range(2): model(**bench)
            samples=[]
            for _ in range(4):
                t=time.perf_counter(); model(**bench); samples.append(time.perf_counter()-t)
        timings[str(threads)]=float(np.median(samples))
        print('TIMING',threads,timings[str(threads)],flush=True)
    result={"all_passed":True,"max_logit_error_custom":parity,
            "max_attention_error_custom":attention_parity,"max_gradient_error_batch_vs_independent":independent_error,
            "finite_difference":{"layer_1based":layer+1,"head_1based":head+1,"epsilon":eps,
                                 "analytical":analytical,"numerical":numerical},
            "max_logit_error_physical":physical_error,"thread_benchmark_batch8_len32_seconds":timings,
            "environment":environment()}
    save_json("results/verification.json",result)
    print(json.dumps(result,indent=2),flush=True)


if __name__ == "__main__": main()
