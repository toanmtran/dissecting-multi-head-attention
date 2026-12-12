"""Save actual attention tensors for a transparent, fixed illustration."""
from __future__ import annotations
import json

import numpy as np
import torch

from common import ROOT, configure, load_model, save_json, tokenizer


def main():
    configure(4)
    tok=tokenizer()
    model=load_model()
    # Constructed illustration, not a benchmark item or evidence of accuracy.
    text='The movie is not perfect, but it is worth watching.'
    encoded=tok(text,return_tensors='pt')
    tokens=tok.convert_ids_to_tokens(encoded['input_ids'][0])
    with torch.inference_mode():
        out=model(**encoded,output_attentions=True)
    attention=np.stack([a[0].numpy() for a in out.attentions])
    assert np.max(np.abs(attention.sum(-1)-1))<1e-5
    np.savez_compressed(ROOT/'results/illustration_attention.npz',attention=attention,logits=out.logits.numpy())
    save_json('results/illustration_attention.json',{
        'text':text,'tokens':tokens,'source':'Constructed illustrative sentence',
        'layers_in_detail':[6,12],
        'head_selection':'Largest seed-13 raw Taylor score within layers 6 and 12'})
    print(text,tokens,attention.shape,flush=True)


if __name__=='__main__': main()
