"""Run the fixed-protocol CPU reproduction. Every stage is restartable.

Usage: python src/run_experiments.py --stage all
No fine-tuning or weight updates occur. The only backward pass differentiates
the supervised loss with respect to independent per-example head gates.
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
from torch.nn import functional as F

from attention import normalized_importance, remove_lowest, set_gates
from common import (ROOT, batches, configure, environment, load_model, load_subset,
                    predict, save_json, save_prediction, tokenizer)

COUNTS = [0, 14, 29, 43, 58, 72, 86, 101, 115, 126]
SEEDS = [13, 37, 73]


def log(message):
    line = time.strftime("%Y-%m-%d %H:%M:%S") + " " + message
    print(line, flush=True)
    with (ROOT / "results/run.log").open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def importance(model, frame, tok, mask, name, with_attention=False):
    dest = ROOT / f"results/scores/{name}.npz"
    if dest.exists():
        return dict(np.load(dest))
    start = time.perf_counter()
    gradient = np.zeros((len(frame), 12, 12), dtype=np.float32)
    losses = np.zeros(len(frame), dtype=np.float32)
    entropy = np.zeros((len(frame), 12, 12), dtype=np.float32)
    special = np.zeros_like(entropy)
    diagonal = np.zeros_like(entropy)
    neighbor = np.zeros_like(entropy)
    for ix, enc, labels in batches(frame, tok, batch_size=8):
        gates = mask[None].expand(len(ix), -1, -1).clone().requires_grad_()
        set_gates(model, gates)
        out = model(**enc, output_attentions=with_attention)
        loss = F.cross_entropy(out.logits, labels, reduction="none")
        grad = torch.autograd.grad(loss.sum(), gates)[0]
        gradient[ix] = grad.detach().numpy()
        losses[ix] = loss.detach().numpy()
        if with_attention:
            for b, row in enumerate(ix):
                n = int(enc["attention_mask"][b].sum())
                for layer, att in enumerate(out.attentions):
                    # Content query rows only; all valid key columns retained.
                    p = att[b, :, 1:n-1, :n].detach()
                    entropy[row, layer] = (-(p*p.clamp_min(1e-12).log()).sum(-1).mean(-1)/np.log(n)).numpy()
                    special[row, layer] = (p[:, :, 0]+p[:, :, -1]).mean(-1).numpy()
                    q = torch.arange(n-2)
                    diagonal[row, layer] = p[:,q,q+1].mean(-1).numpy()
                    neighbor[row, layer] = (p[:,q,q]+p[:,q,q+2]).mean(-1).numpy()
        del out, loss, grad, gates
    raw = np.abs(gradient).mean(0) * mask.numpy()
    cancelled = np.abs(gradient.mean(0)) * mask.numpy()
    data = {"gradient": gradient, "raw": raw, "cancelled": cancelled,
            "entropy": entropy, "special_mass": special, "self_mass": diagonal,
            "neighbor_mass": neighbor, "losses": losses, "mask": mask.numpy(),
            "attention_statistics_measured": np.array(with_attention),
            "ids": frame.idx.to_numpy(), "seconds": np.array(time.perf_counter()-start)}
    dest.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dest, **data)
    log(f"Scored {name}: {len(frame)} examples in {float(data['seconds']):.1f}s")
    return data


def build_masks(model, tok):
    dest = ROOT / "results/masks.json"
    if dest.exists():
        return json.loads(dest.read_text())
    full = torch.ones(12,12)
    masks = {"baseline": {"method":"baseline","seed":0,"pruned":0,"mask":full.tolist()}}
    for seed in SEEDS:
        cal = load_subset(f"calibration_{seed}")
        score = importance(model,cal,tok,full,f"calibration_{seed}",with_attention=(seed==13))
        normalized = normalized_importance(torch.from_numpy(score["raw"]))
        # Primary static curve uses the first fixed seed. Other seeds repeat the
        # two prespecified ablation budgets, without selecting the best seed.
        for count in (COUNTS[1:] if seed==13 else [72,115]):
            mask,_ = remove_lowest(full,normalized,count)
            masks[f"static_s{seed}_k{count}"] = {
                "method":"static","seed":seed,"pruned":count,"mask":mask.tolist()}
        for method in ["raw","cancelled","floor1","reverse"]:
            if method == "raw": ranking=torch.from_numpy(score["raw"])
            elif method == "cancelled": ranking=normalized_importance(torch.from_numpy(score["cancelled"]))
            elif method == "reverse": ranking=-normalized
            else: ranking=normalized
            for count in [72,115]:
                mask,_ = remove_lowest(full,ranking,count,minimum_per_layer=int(method=="floor1"))
                masks[f"{method}_s{seed}_k{count}"] = {
                    "method":method,"seed":seed,"pruned":count,"mask":mask.tolist()}
    # Random masks are nested as the pruning budget grows.
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        rank=torch.from_numpy(rng.random((12,12)))
        for count in COUNTS[1:]:
            mask,_=remove_lowest(full,rank,count)
            masks[f"random_s{seed}_k{count}"]={
                "method":"random","seed":seed,"pruned":count,"mask":mask.tolist()}
    mask=full.clone()
    cal=load_subset("calibration_13")
    for previous,count in zip(COUNTS[:-1],COUNTS[1:]):
        score=importance(model,cal,tok,mask,f"iterative_k{previous}")
        ranked=normalized_importance(torch.from_numpy(score["raw"]))
        mask,removed=remove_lowest(mask,ranked,count-previous)
        masks[f"iterative_s13_k{count}"]={"method":"iterative","seed":13,"pruned":count,
                                               "mask":mask.tolist(),"newly_removed":removed}
        save_json("results/masks_in_progress.json",masks)
    save_json("results/masks.json",masks)
    log(f"Fixed {len(masks)} masks before evaluation")
    return masks


def select_budget(model,tok,masks):
    dest=ROOT/"results/selection.json"
    if dest.exists(): return json.loads(dest.read_text())
    selection=load_subset("selection")
    results={}
    names=["baseline"]+[f"iterative_s13_k{k}" for k in COUNTS[1:]]
    for name in names:
        mask=torch.tensor(masks[name]["mask"])
        pred=predict(model,selection,tok,mask)
        results[name]=save_prediction("selection_"+name,pred,selection,mask)
        log(f"Selection {name}: acc={pred['accuracy']:.4f}, CE={pred['loss']:.4f}")
    threshold=results["baseline"]["accuracy"]-0.01
    eligible=[name for name in names if results[name]["accuracy"] >= threshold]
    chosen=max(eligible,key=lambda n:masks[n]["pruned"])
    output={"threshold":threshold,"allowed_drop_pp":1.0,"chosen":chosen,
            "chosen_pruned":masks[chosen]["pruned"],"results":results}
    save_json("results/selection.json",output)
    log(f"Selection rule chose {chosen}")
    return output


def evaluate_masks(model,tok,masks):
    dest=ROOT/"results/evaluation.json"
    summary=json.loads(dest.read_text()) if dest.exists() else {}
    frame=load_subset("evaluation")
    # Main curves appear first, followed by seed repeats and focused ablations.
    priority={"baseline":0,"iterative":1,"static":2,"margin":3,"random":4,"raw":5,
              "cancelled":6,"floor1":7,"reverse":8}
    items=sorted(masks.items(),key=lambda z:(priority[z[1]['method']],z[1]['seed'],z[1]['pruned']))
    cache={}
    for name,meta in items:
        mask=torch.tensor(meta["mask"])
        key=tuple(mask.flatten().tolist())
        if name in summary:
            cache[key]=name
            continue
        if key in cache:
            prior=cache[key]
            src=ROOT/f"results/predictions/{prior}.npz"
            (ROOT/f"results/predictions/{name}.npz").write_bytes(src.read_bytes())
            summary[name]={**summary[prior],"method":meta["method"],"seed":meta["seed"],
                           "pruned":meta["pruned"],"identical_mask_to":prior}
            log(f"Evaluation {name}: identical mask to {prior}")
        else:
            pred=predict(model,frame,tok,mask)
            summary[name]={**save_prediction(name,pred,frame,mask),"method":meta["method"],
                           "seed":meta["seed"],"pruned":meta["pruned"]}
            log(f"Evaluation {name}: acc={pred['accuracy']:.4f}, CE={pred['loss']:.4f}, {pred['seconds']:.1f}s")
        cache[key]=name
        save_json("results/evaluation.json",summary)
    return summary


def diagnose_heads(model,tok):
    dest=ROOT/"results/single_head.npz"
    if dest.exists(): return
    frame=load_subset("selection")
    # Class-balanced fixed subset, unrelated to model predictions.
    frame=__import__('pandas').concat([frame[frame.label==y].iloc[:32] for y in [0,1]],ignore_index=True)
    base=predict(model,frame,tok)
    loss_changes=np.zeros((12,12,len(frame)),dtype=np.float32)
    acc_changes=np.zeros((12,12),dtype=np.float32)
    for layer in range(12):
        for head in range(12):
            mask=torch.ones(12,12);mask[layer,head]=0
            pred=predict(model,frame,tok,mask)
            loss_changes[layer,head]=pred['losses']-base['losses']
            acc_changes[layer,head]=pred['accuracy']-base['accuracy']
        log(f"Single-head interventions finished layer {layer+1}/12")
    np.savez_compressed(dest,loss_changes=loss_changes,accuracy_changes=acc_changes,
                        baseline_losses=base['losses'],baseline_logits=base['logits'],ids=frame.idx.to_numpy())


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["all","masks","evaluate","diagnose"],default="all")
    args=parser.parse_args()
    configure(4)
    (ROOT/"results").mkdir(exist_ok=True)
    save_json("results/environment.json",environment())
    model,tok=load_model(),tokenizer()
    log(f"Starting stage={args.stage}; parameters={sum(p.numel() for p in model.parameters()):,}")
    if args.stage in ["all","masks"]:
        masks=build_masks(model,tok)
        select_budget(model,tok,masks)
    if args.stage in ["all","evaluate"]:
        masks=json.loads((ROOT/"results/masks.json").read_text())
        if not (ROOT/"results/selection.json").exists():
            raise RuntimeError("Selection must finish before evaluation")
        evaluate_masks(model,tok,masks)
    if args.stage in ["all","diagnose"]:
        diagnose_heads(model,tok)
    log("Completed requested stage")


if __name__ == "__main__":main()
