"""Secondary benchmark of Project 58: head pruning in an NMT Transformer (Multi30k En->De).

[1] data + joint BPE  ->  [2] train 6-layer / 8-head enc-dec Transformer  ->
[3] Taylor importance of all 3 x 6 x 8 = 144 heads  ->  [4] pruning benchmarks:
global curves, per-attention-type curves, single-head / whole-layer ablation,
attention patterns, physical pruning (decoding speed)  ->  [5] artefacts.

    python nmt_experiments.py --smoke          # local functional test (CPU, ~1 min)
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import os
import platform
import random
import string
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import pruner as PR
import visualize as VZ
from nmt_transformer import ATTN_TYPES, BOS, EOS, PAD, Seq2SeqTransformer, count_parameters, physically_prune


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def safe(name, fn, *a, **kw):
    try:
        return fn(*a, **kw)
    except Exception:
        import traceback
        log(f"WARNING: step '{name}' failed:\n{traceback.format_exc()}")
        return None


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def spearman(a, b):
    ra = np.argsort(np.argsort(a)).astype(float)
    rb = np.argsort(np.argsort(b)).astype(float)
    return float(np.corrcoef(ra, rb)[0, 1])


# ============================================================================ data
def load_multi30k():
    from datasets import load_dataset
    ds = load_dataset("bentrevett/multi30k")
    log(f"Multi30k: train={len(ds['train'])} val={len(ds['validation'])} test={len(ds['test'])}")
    return ds


def train_bpe(sentences, vocab_size):
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE(unk_token="<unk>"))
    tok.normalizer = normalizers.NFKC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([pre_tokenizers.Metaspace(), pre_tokenizers.Punctuation()])
    tok.decoder = decoders.Metaspace()
    trainer = trainers.BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                                  special_tokens=["<pad>", "<bos>", "<eos>", "<unk>"])
    tok.train_from_iterator(sentences, trainer)
    assert tok.token_to_id("<pad>") == PAD and tok.token_to_id("<eos>") == EOS
    return tok


class Batcher:
    """Length-bucketed batches of (src, tgt) id lists."""

    def __init__(self, pairs, batch_size, shuffle, seed=0):
        self.pairs, self.bs, self.shuffle = pairs, batch_size, shuffle
        self.rng = np.random.RandomState(seed)

    def __len__(self):
        return (len(self.pairs) + self.bs - 1) // self.bs

    @staticmethod
    def collate(chunk, device):
        S = max(len(s) for s, _ in chunk)
        T = max(len(t) for _, t in chunk)
        src = torch.full((len(chunk), S), PAD, dtype=torch.long)
        tgt = torch.full((len(chunk), T), PAD, dtype=torch.long)
        for i, (s, t) in enumerate(chunk):
            src[i, :len(s)] = torch.tensor(s)
            tgt[i, :len(t)] = torch.tensor(t)
        return src.to(device), tgt.to(device)

    def iterate(self, device):
        idx = np.arange(len(self.pairs))
        if self.shuffle:
            # sort by length inside random mega-chunks -> little padding, still random
            self.rng.shuffle(idx)
            mega = self.bs * 50
            idx = np.concatenate([sorted(idx[i:i + mega], key=lambda j: len(self.pairs[j][0]))
                                  for i in range(0, len(idx), mega)])
            batches = [idx[i:i + self.bs] for i in range(0, len(idx), self.bs)]
            self.rng.shuffle(batches)
        else:
            batches = [idx[i:i + self.bs] for i in range(0, len(idx), self.bs)]
        for b in batches:
            yield self.collate([self.pairs[j] for j in b], device)


def encode_pairs(tok, en, de, max_len=100):
    pairs = []
    for s, t in zip(en, de):
        si = tok.encode(s).ids[:max_len] + [EOS]
        ti = [BOS] + tok.encode(t).ids[:max_len] + [EOS]
        pairs.append((si, ti))
    return pairs


# ============================================================================ train / eval
def amp_ctx(device):
    return torch.autocast("cuda", dtype=torch.float16, enabled=device.type == "cuda")


def seq_loss(model, src, tgt, label_smoothing=0.0):
    logits = model(src, tgt[:, :-1])
    return F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), tgt[:, 1:].reshape(-1),
                           ignore_index=PAD, label_smoothing=label_smoothing)


def ids_to_text(tok, ids):
    out = []
    for i in ids:
        if i == EOS:
            break
        if i not in (PAD, BOS):
            out.append(i)
    return tok.decode(out)


def translate(model, tok, src_sents, device, batch_size=200):
    """Greedy translations of a list of source sentences (order preserved)."""
    pairs = [(tok.encode(s).ids[:100] + [EOS], [BOS, EOS]) for s in src_sents]
    order = sorted(range(len(pairs)), key=lambda i: len(pairs[i][0]))
    hyps = [None] * len(pairs)
    model.eval()
    for i in range(0, len(order), batch_size):
        chunk = order[i:i + batch_size]
        src, _ = Batcher.collate([pairs[j] for j in chunk], device)
        with amp_ctx(device):
            out = model.greedy_decode(src)
        for j, row in zip(chunk, out.tolist()):
            hyps[j] = ids_to_text(tok, row)
    return hyps


def bleu(hyps, refs):
    import sacrebleu
    return float(sacrebleu.corpus_bleu(hyps, [refs]).score)


@torch.no_grad()
def eval_loss(model, batcher, device):
    model.eval()
    tot, n = 0.0, 0
    for src, tgt in batcher.iterate(device):
        with amp_ctx(device):
            logits = model(src, tgt[:, :-1])
        y = tgt[:, 1:]
        tot += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1),
                               ignore_index=PAD, reduction="sum").item()
        n += int(y.ne(PAD).sum())
    return tot / max(n, 1)


def train(model, train_b, val_b, val_src, val_ref, tok, device, epochs, lr, warmup, eval_every, label_smoothing):
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / warmup, (warmup / (s + 1)) ** 0.5))
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    hist, best, best_state, t0 = [], -1.0, None, time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tot, nb = 0.0, 0
        for src, tgt in train_b.iterate(device):
            with amp_ctx(device):
                loss = seq_loss(model, src, tgt, label_smoothing)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update(); sched.step()
            tot += loss.item(); nb += 1
        rec = {"epoch": ep, "train_loss": tot / nb, "val_loss": eval_loss(model, val_b, device),
               "lr": sched.get_last_lr()[0], "time_s": time.time() - t0}
        if ep % eval_every == 0 or ep == epochs:
            rec["val_bleu"] = bleu(translate(model, tok, val_src, device), val_ref)
            if rec["val_bleu"] > best:
                best = rec["val_bleu"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                rec["best"] = True
        log(f"[train] {rec}")
        hist.append(rec)
    model.load_state_dict(best_state)
    return hist


# ============================================================================ importance
def taylor_importance(model, imp_b, device, normalize=True):
    """|dL/dxi| averaged over batches, shape [3, L, H]; +inf for already-pruned heads."""
    model.eval()
    gates = model.gates
    current = gates.mask.detach().clone()
    gates.requires_grad_(True)
    for p in model.parameters():
        p.requires_grad_(False)
    acc = torch.zeros_like(current)
    n = 0
    for src, tgt in imp_b.iterate(device):
        gates.mask.grad = None
        with amp_ctx(device):
            loss = seq_loss(model, src, tgt)
        (loss * 1024.0).backward()  # static scaling against FP16 gradient underflow
        acc += gates.mask.grad.detach().abs().float() / 1024.0
        n += 1
    gates.requires_grad_(False)
    gates.mask.grad = None
    gates.set(current)
    for p in model.parameters():
        p.requires_grad_(True)
    raw = acc / max(n, 1)
    sc = raw.clone()
    if normalize:
        sc = sc / sc.pow(2).sum(-1, keepdim=True).sqrt().clamp_min(1e-20)
    sc[current == 0] = float("inf")
    return sc.cpu(), raw.cpu()


def flat_ranking(scores3, allowed_types=None, ascending=True):
    """Rank (t, l, h) triples; heads of non-allowed types are excluded."""
    T, L, H = scores3.shape
    s = scores3.clone().float()
    if allowed_types is not None:
        for t in range(T):
            if t not in allowed_types:
                s[t] = float("inf") if ascending else float("-inf")
    rk = PR.ranking_from_scores(s.view(T * L, H), ascending=ascending)
    out = [(r // L, r % L, h) for r, h in rk]
    if allowed_types is not None:
        out = [x for x in out if x[0] in allowed_types]
    return out


def mask_from_triples(triples, n, shape):
    m = torch.ones(shape)
    for t, l, h in triples[:n]:
        m[t, l, h] = 0
    return m


# ============================================================================ attention patterns
@torch.no_grad()
def capture_attention(model, src, tgt_in):
    mods = model.attention_modules()
    for row in mods:
        for m in row:
            m.store_attention = True
    model.eval()
    model(src, tgt_in)
    maps = [[m.last_attention.float().cpu() for m in row] for row in mods]  # [type][layer] -> [B,H,Tq,Tk]
    for row in mods:
        for m in row:
            m.store_attention, m.last_attention = False, None
    return maps


@torch.no_grad()
def head_statistics(model, batcher, tok, device, max_batches=6):
    """Average attention mass on prev/next/self/EOS/punctuation + normalised entropy, per head."""
    punct = {i for t, i in tok.get_vocab().items() if t.replace("▁", "") and
             all(c in string.punctuation for c in t.replace("▁", ""))}
    L, H = model.cfg["n_layers"], model.cfg["n_heads"]
    keys = ["prev", "next", "self", "eos", "punct", "entropy", "max"]
    acc = {k: torch.zeros(3, L, H) for k in keys}
    cnt = torch.zeros(3)
    for b, (src, tgt) in enumerate(batcher.iterate(device)):
        if b >= max_batches:
            break
        tgt_in = tgt[:, :-1]
        maps = capture_attention(model, src, tgt_in)
        for t in range(3):
            q_ids = src if t == 0 else tgt_in
            k_ids = src if t in (0, 2) else tgt_in
            q_valid = q_ids.ne(PAD).float().cpu()                               # [B, Tq]
            k_eos = k_ids.eq(EOS).float().cpu()
            k_pun = torch.zeros_like(k_ids, dtype=torch.float).cpu()
            for p in punct:
                k_pun += k_ids.eq(p).float().cpu()
            n_valid_k = k_ids.ne(PAD).float().sum(-1).clamp_min(2).cpu()        # [B]
            for l in range(L):
                A = maps[t][l]                                                  # [B,H,Tq,Tk]
                Tq, Tk = A.shape[-2:]
                w = q_valid[:, None, :]                                          # [B,1,Tq]
                vals = {"eos": (A * k_eos[:, None, None, :]).sum(-1),
                        "punct": (A * k_pun[:, None, None, :]).sum(-1),
                        "max": A.max(-1).values,
                        "entropy": -(A.clamp_min(1e-12).log() * A).sum(-1) / n_valid_k.log()[:, None, None]}
                if t != 2:
                    i = torch.arange(Tq)
                    diag = A.diagonal(dim1=-2, dim2=-1)
                    prev = torch.zeros_like(diag); prev[..., 1:] = A[..., i[1:], i[:-1]]
                    nxt = torch.zeros_like(diag); nxt[..., :-1] = A[..., i[:-1], i[1:]]
                    vals.update(prev=prev, next=nxt, self=diag)
                for k, v in vals.items():
                    acc[k][t, l] += (v * w).sum(dim=(0, 2))
            cnt[t] += float(q_valid.sum())
    return {k: (v / cnt[:, None, None]) for k, v in acc.items()}


def classify_heads(stats, threshold=0.4):
    L, H = stats["eos"].shape[1:]
    labels = []
    for t in range(3):
        rows = []
        for l in range(L):
            row = []
            for h in range(H):
                if t == 2:
                    if stats["eos"][t, l, h] >= threshold:
                        row.append("EOS-sink")
                    elif stats["entropy"][t, l, h] < 0.35:
                        row.append("Alignment (focused)")
                    else:
                        row.append("Broad")
                    continue
                cands = [("prev", "Previous-token"), ("self", "Self"), ("eos", "EOS-sink"), ("punct", "Punctuation")]
                if t == 0:
                    cands.insert(1, ("next", "Next-token"))
                v, name = max((float(stats[k][t, l, h]), nm) for k, nm in cands)
                if v >= threshold:
                    row.append(name)
                elif float(stats["entropy"][t, l, h]) >= 0.75:
                    row.append("Broad")
                else:
                    row.append("Syntactic/Mixed")
            rows.append(row)
        labels.append(rows)
    return labels


# ============================================================================ main
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", default="./output_nmt")
    ap.add_argument("--vocab", type=int, default=8000)
    ap.add_argument("--d_model", type=int, default=512)
    ap.add_argument("--n_heads", type=int, default=8)
    ap.add_argument("--n_layers", type=int, default=6)
    ap.add_argument("--d_ff", type=int, default=2048)
    ap.add_argument("--dropout", type=float, default=0.3)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=7e-4)
    ap.add_argument("--warmup", type=int, default=1500)
    ap.add_argument("--label_smoothing", type=float, default=0.1)
    ap.add_argument("--eval_every", type=int, default=2)
    ap.add_argument("--importance_size", type=int, default=1000)
    ap.add_argument("--prune_step", type=int, default=10)
    ap.add_argument("--random_seeds", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--train_limit", type=int, default=None)
    ap.add_argument("--eval_limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args(argv)
    if args.smoke:
        args.vocab, args.d_model, args.d_ff, args.n_layers, args.n_heads = 2000, 64, 128, 2, 4
        args.epochs, args.train_limit, args.eval_limit, args.importance_size = 2, 3000, 100, 128
        args.eval_every, args.prune_step, args.random_seeds, args.warmup = 1, 30, 2, 100

    T0 = time.time(); timings = {}
    out = Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = {"torch": torch.__version__, "python": platform.python_version(), "device": str(device),
           "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else None}
    try:
        import sacrebleu, tokenizers
        env.update(sacrebleu=sacrebleu.__version__, tokenizers=tokenizers.__version__)
    except Exception:
        pass
    log(f"env: {env}")

    # ------------------------------------------------------------------ [1] data
    ds = load_multi30k()
    tr = ds["train"]
    perm = np.random.RandomState(args.seed).permutation(len(tr))
    imp_idx, tr_idx = perm[:args.importance_size], perm[args.importance_size:]
    if args.train_limit:
        tr_idx = tr_idx[:args.train_limit]
    tr_en, tr_de = [tr[int(i)]["en"] for i in tr_idx], [tr[int(i)]["de"] for i in tr_idx]
    im_en, im_de = [tr[int(i)]["en"] for i in imp_idx], [tr[int(i)]["de"] for i in imp_idx]
    va, te = ds["validation"], ds["test"]
    n_val = min(args.eval_limit or len(va), len(va)); n_test = min(args.eval_limit or len(te), len(te))
    va_en, va_de = list(va[:n_val]["en"]), list(va[:n_val]["de"])
    te_en, te_de = list(te[:n_test]["en"]), list(te[:n_test]["de"])
    tok = train_bpe(tr_en + tr_de, args.vocab)
    V = tok.get_vocab_size()
    train_b = Batcher(encode_pairs(tok, tr_en, tr_de), args.batch_size, True, args.seed)
    imp_b = Batcher(encode_pairs(tok, im_en, im_de), 64, False)
    val_b = Batcher(encode_pairs(tok, va_en, va_de), 128, False)
    log(f"BPE vocab={V}; train pairs={len(tr_en)} importance={len(im_en)} val={n_val} test={n_test}")

    # ------------------------------------------------------------------ [2] model + training
    model = Seq2SeqTransformer(V, args.d_model, args.n_heads, args.n_layers, args.d_ff, args.dropout).to(device)
    L, H = args.n_layers, args.n_heads
    shape = (3, L, H); N = 3 * L * H
    n_params = count_parameters(model)
    log(f"model: {n_params / 1e6:.1f}M params, {N} heads")
    t = time.time()
    history = train(model, train_b, val_b, va_en, va_de, tok, device, args.epochs, args.lr, args.warmup,
                    args.eval_every, args.label_smoothing)
    timings["train_s"] = time.time() - t
    gates = model.gates
    val_bleu = lambda: bleu(translate(model, tok, va_en, device), va_de)  # noqa: E731
    test_bleu = lambda: bleu(translate(model, tok, te_en, device), te_de)  # noqa: E731
    t = time.time()
    base_val = val_bleu()
    timings["one_val_eval_s"] = time.time() - t
    base_test = test_bleu()
    log(f"baseline BLEU: val {base_val:.2f} | test2016 {base_test:.2f}  (eval {timings['one_val_eval_s']:.1f}s)")

    # ------------------------------------------------------------------ [3] importance + ablation
    t = time.time()
    taylor, taylor_raw = taylor_importance(model, imp_b, device)
    timings["importance_s"] = time.time() - t
    t = time.time()
    delta = torch.zeros(shape)
    for tt in range(3):
        for l in range(L):
            for h in range(H):
                m = torch.ones(shape); m[tt, l, h] = 0
                gates.set(m)
                delta[tt, l, h] = val_bleu() - base_val
        log(f"single-head ablation {ATTN_TYPES[tt]}: min {delta[tt].min():+.2f} max {delta[tt].max():+.2f}")
    gates.reset()
    timings["single_head_ablation_s"] = time.time() - t
    rho = spearman(taylor_raw.flatten().numpy(), -delta.flatten().numpy())
    log(f"Spearman(taylor, -ablation) = {rho:.3f}")

    records = [{"type": ATTN_TYPES[tt], "layer": l, "head": h, "taylor_normalized": float(taylor[tt, l, h]),
                "taylor_raw": float(taylor_raw[tt, l, h]), "ablation_delta_bleu": float(delta[tt, l, h])}
               for tt in range(3) for l in range(L) for h in range(H)]
    with open(out / "nmt_importance_scores.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)

    # ------------------------------------------------------------------ [4a] global pruning curves
    percents = list(range(0, 91, args.prune_step))
    n_of = lambda p: int(round(p / 100 * N))  # noqa: E731
    curves = {}

    def curve(triples):
        res = {"percent": [], "n_pruned": [], "bleu": []}
        for p in percents:
            gates.set(mask_from_triples(triples, n_of(p), shape))
            res["percent"].append(p); res["n_pruned"].append(n_of(p)); res["bleu"].append(val_bleu())
        gates.reset()
        return res

    t = time.time()
    curves["taylor_oneshot"] = curve(flat_ranking(taylor))
    curves["ablation_oracle"] = curve(flat_ranking(delta, ascending=False))
    rand = []
    for s in range(args.random_seeds):
        order = np.random.RandomState(1000 + s).permutation(N)
        rand.append(curve([(int(i) // (L * H), (int(i) // H) % L, int(i) % H) for i in order]))
    curves["random"] = {"percent": percents, "n_pruned": [n_of(p) for p in percents],
                        "bleu": np.mean([r["bleu"] for r in rand], 0).tolist(),
                        "std": np.std([r["bleu"] for r in rand], 0).tolist(), "runs": [r["bleu"] for r in rand]}

    def iterative(allowed=None, levels=None, total=N, normalize=True):
        gates.reset()
        res = {"percent": [], "n_pruned": [], "bleu": []}
        masks = {}
        for p in levels:
            target = int(round(p / 100 * total))
            pruned = int((gates.mask == 0).sum())
            if target > pruned:
                sc, _ = taylor_importance(model, imp_b, device, normalize=normalize)
                cand = flat_ranking(sc, allowed)
                cur = gates.mask.detach().cpu().clone()
                for tt, l, h in cand[:target - pruned]:
                    cur[tt, l, h] = 0
                gates.set(cur)
            b = val_bleu()
            res["percent"].append(p); res["n_pruned"].append(target); res["bleu"].append(b)
            masks[p] = gates.mask.detach().cpu().clone()
        gates.reset()
        return res, masks

    curves["taylor_iterative"], it_masks = iterative(None, percents)
    for p, b in zip(curves["taylor_iterative"]["percent"], curves["taylor_iterative"]["bleu"]):
        log(f"iterative taylor {p}% -> val BLEU {b:.2f}")
    # ablation of Michel et al.'s per-layer L2 normalisation: raw (un-normalised) Taylor scores
    curves["taylor_raw_oneshot"] = curve(flat_ranking(taylor_raw))
    curves["taylor_raw_iterative"], raw_masks = iterative(None, percents, normalize=False)
    for p, b in zip(curves["taylor_raw_iterative"]["percent"], curves["taylor_raw_iterative"]["bleu"]):
        log(f"iterative RAW taylor {p}% -> val BLEU {b:.2f}")
    timings["global_curves_s"] = time.time() - t

    # ------------------------------------------------------------------ [4b] per-type pruning
    t = time.time()
    type_levels = [0, 25, 50, 75, 87.5, 100]
    by_type = {}
    for tt in range(3):
        res, _ = iterative([tt], type_levels, total=L * H)
        by_type[ATTN_TYPES[tt]] = res
        log(f"type {ATTN_TYPES[tt]}: {[round(b, 2) for b in res['bleu']]}")
    timings["type_curves_s"] = time.time() - t

    # ------------------------------------------------------------------ [4c] layer-wise sensitivity
    t = time.time()
    layer_rows = []
    for tt in range(3):
        for l in range(L):
            m = torch.ones(shape); m[tt, l] = 0
            gates.set(m); b_all = val_bleu()
            best_h = int(taylor_raw[tt, l].argmax())
            m[tt, l, best_h] = 1
            gates.set(m); b_best = val_bleu()
            layer_rows.append({"type": ATTN_TYPES[tt], "layer": l, "bleu_layer_pruned": b_all,
                               "delta_layer_pruned": b_all - base_val, "best_head": best_h,
                               "bleu_only_best_head": b_best, "delta_only_best_head": b_best - base_val})
            log(f"{ATTN_TYPES[tt]} L{l + 1}: all pruned {b_all - base_val:+.2f} | best head only {b_best - base_val:+.2f}")
    gates.reset()
    timings["layer_sensitivity_s"] = time.time() - t

    # ------------------------------------------------------------------ [4d] test BLEU of pruned models
    test_curve = {}
    test_curve_raw = {}
    for p in (0, 20, 30, 40, 50, 60, 70, 80, 90):
        if p in it_masks:
            gates.set(it_masks[p]); test_curve[p] = test_bleu()
            gates.set(raw_masks[p]); test_curve_raw[p] = test_bleu()
    gates.reset()
    log(f"test BLEU (iterative masks): {test_curve}")
    log(f"test BLEU (iterative RAW masks): {test_curve_raw}")

    # ------------------------------------------------------------------ [4e] attention patterns + maps
    stats = head_statistics(model, val_b, tok, device)
    labels = classify_heads(stats)
    counts = {}
    for tt in range(3):
        for row in labels[tt]:
            for lab in row:
                counts.setdefault(ATTN_TYPES[tt], {}).setdefault(lab, 0)
                counts[ATTN_TYPES[tt]][lab] += 1
    log(f"head types: {counts}")

    def attention_figure():
        cand = [i for i, s in enumerate(te_en) if 8 <= len(tok.encode(s).ids) <= 13] or [0]
        i = cand[0]
        src = torch.tensor([tok.encode(te_en[i]).ids + [EOS]], device=device)
        hyp = model.greedy_decode(src)[0].tolist()
        hyp = hyp[:hyp.index(EOS) + 1] if EOS in hyp else hyp
        tgt_in = torch.tensor([[BOS] + hyp[:-1]], device=device)
        maps = capture_attention(model, src, tgt_in)
        s_tok = [tok.id_to_token(x) for x in src[0].tolist()]
        q_tok = [tok.id_to_token(x) for x in tgt_in[0].tolist()]
        panels, titles, rows, cols = [], [], [], []
        for tt in range(3):
            order = flat_ranking(taylor, [tt], ascending=False)
            for (a, l, h) in order[:2] + order[-2:][::-1]:
                panels.append(maps[tt][l][0, h].numpy())
                titles.append(f"{ATTN_TYPES[tt]} L{l + 1}-H{h + 1}\nI={taylor[tt, l, h]:.2f}  {labels[tt][l][h]}")
                rows.append(s_tok if tt == 0 else q_tok)
                cols.append(s_tok if tt in (0, 2) else q_tok)
        VZ.plot_attention_grid_xy(panels, titles, rows, cols, str(out / "nmt_attention_maps.png"),
                                  suptitle="Per attention type: 2 most important (left) vs. 2 least important heads (right)")
        return {"source": te_en[i], "reference": te_de[i], "hypothesis": ids_to_text(tok, hyp)}

    sample = safe("attention_maps", attention_figure)

    # ------------------------------------------------------------------ [4f] efficiency (physical pruning)
    def efficiency():
        eff = []
        sub = te_en[:1000]
        for p in (0, 30, 50, 70, 90):
            if p not in it_masks:
                continue
            m2 = copy.deepcopy(model)
            physically_prune(m2, it_masks[p])
            hyps = translate(m2, tok, sub, device)  # warm-up + correctness
            b = bleu(hyps, te_de[:len(sub)])
            hyp_len = float(np.mean([len(tok.encode(x).ids) for x in hyps]))
            # teacher-forced throughput: fixed amount of work, independent of output length
            tf_b = Batcher(encode_pairs(tok, sub, te_de[:len(sub)]), 128, False)
            batches = list(tf_b.iterate(device))
            n_tok = sum(int(t[:, 1:].ne(PAD).sum()) for _, t in batches)
            with torch.no_grad():
                for s_, t_ in batches[:2]:
                    with amp_ctx(device):
                        m2(s_, t_[:, :-1])
                tf_times = []
                for _ in range(5):
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    t1 = time.perf_counter()
                    for _rep in range(3):  # 3 passes over the test set per measurement
                        for s_, t_ in batches:
                            with amp_ctx(device):
                                m2(s_, t_[:, :-1])
                    if device.type == "cuda":
                        torch.cuda.synchronize()
                    tf_times.append((time.perf_counter() - t1) / 3)
            tf_t = float(np.median(tf_times))
            if device.type == "cuda":
                torch.cuda.synchronize(); torch.cuda.reset_peak_memory_stats()
            times = []
            for _ in range(3):
                t1 = time.perf_counter()
                translate(m2, tok, sub, device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                times.append(time.perf_counter() - t1)
            tm = float(np.median(times))
            rec = {"percent": p, "params": count_parameters(m2), "test_bleu": b, "test_bleu_masked": test_curve.get(p),
                   "greedy_time_s": tm, "greedy_sentences_per_s": len(sub) / tm, "mean_hyp_len_tokens": hyp_len,
                   "time_s": tf_t, "teacher_forced_tokens_per_s": n_tok / tf_t}
            if device.type == "cuda":
                rec["peak_mem_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
            eff.append(rec)
            log(f"efficiency {rec}")
            del m2
        for e in eff:
            e["speedup"] = eff[0]["time_s"] / e["time_s"]  # teacher-forced
            e["greedy_speedup"] = eff[0]["greedy_time_s"] / e["greedy_time_s"]
            e["param_reduction_pct"] = 100 * (1 - e["params"] / eff[0]["params"])
            e["accuracy"] = e["test_bleu"] / 100  # for the shared efficiency plot
        return eff

    t = time.time()
    eff = safe("efficiency", efficiency) or []
    timings["efficiency_s"] = time.time() - t

    # ------------------------------------------------------------------ [5] json + figures
    ranked = sorted(records, key=lambda r: r["taylor_normalized"])
    tol = {k: {f"tol_{x}bleu": max([0] + [p for p, b in zip(c["percent"], c["bleu"])
                                          if all(bb >= base_val - x for bb in c["bleu"][:c["percent"].index(p) + 1])])
               for x in (0.5, 1, 2)} for k, c in curves.items()}
    summary = {
        "config": vars(args), "env": env, "n_params": n_params, "vocab": V, "total_heads": N,
        "data_sizes": {"train": len(tr_en), "importance": len(im_en), "val": n_val, "test": n_test},
        "training_history": history, "baseline": {"val_bleu": base_val, "test_bleu": base_test},
        "spearman_taylor_vs_ablation": rho,
        "single_head_ablation": {"delta_bleu": delta.tolist(),
                                 "per_type": {ATTN_TYPES[tt]: {"min": float(delta[tt].min()), "max": float(delta[tt].max()),
                                                               "mean": float(delta[tt].mean()),
                                                               "n_hurt_gt_0.5": int((delta[tt] < -0.5).sum())}
                                              for tt in range(3)}},
        "taylor_normalized": taylor.tolist(), "taylor_raw": taylor_raw.tolist(),
        "mean_taylor_raw_per_type": {ATTN_TYPES[tt]: float(taylor_raw[tt].mean()) for tt in range(3)},
        "pruning_curves_val": curves, "max_prunable_within_tolerance": tol,
        "pruning_by_type_val": by_type, "layer_ablation": layer_rows,
        "test_bleu_iterative": {str(k): v for k, v in test_curve.items()},
        "test_bleu_iterative_raw": {str(k): v for k, v in test_curve_raw.items()},
        "iterative_masks_raw": {str(p): m.int().tolist() for p, m in raw_masks.items()},
        "iterative_masks": {str(p): m.int().tolist() for p, m in it_masks.items()},
        "pruned_per_type_iterative": {str(p): {ATTN_TYPES[tt]: int((m[tt] == 0).sum()) for tt in range(3)}
                                      for p, m in it_masks.items()},
        "least_important_heads": ranked[:10], "most_important_heads": ranked[::-1][:10],
        "head_types": {"labels": labels, "counts": counts, "stats": {k: v.tolist() for k, v in stats.items()}},
        "attention_sample": sample, "efficiency": eff, "timings_s": timings, "total_runtime_s": time.time() - T0,
    }
    with open(out / "nmt_metrics_summary.json", "w") as f:
        json.dump(summary, f, indent=1)

    def figures():
        VZ.plot_nmt_training(history, str(out / "nmt_training_curve.png"))
        VZ.plot_nmt_pruning_curves(curves, base_val, str(out / "nmt_pruning_curve.png"))
        VZ.plot_nmt_type_curves(by_type, base_val, str(out / "nmt_pruning_by_type.png"))
        VZ.plot_nmt_sensitivity(delta.numpy(), layer_rows, ATTN_TYPES, str(out / "nmt_layer_sensitivity.png"))
        VZ.plot_nmt_importance(taylor.numpy(), ATTN_TYPES, str(out / "nmt_importance_heatmap.png"))
        VZ.plot_nmt_pruned_per_layer({p: it_masks[p].numpy() for p in (30, 50, 70) if p in it_masks}, ATTN_TYPES,
                                     str(out / "nmt_pruned_heads_per_layer.png"),
                                     title="Heads removed by global iterative Taylor pruning (layer-normalised)")
        VZ.plot_nmt_pruned_per_layer({p: raw_masks[p].numpy() for p in (30, 50, 70) if p in raw_masks}, ATTN_TYPES,
                                     str(out / "nmt_pruned_heads_per_layer_raw.png"),
                                     title="Heads removed by global iterative Taylor pruning (raw scores, no layer-norm)")
        if len(eff) > 1:
            VZ.plot_efficiency(eff, str(out / "nmt_efficiency.png"), ylabel="Test BLEU",
                               speed_label="teacher-forced speed-up")

    safe("figures", figures)
    log(f"DONE in {time.time() - T0:.0f}s; artefacts in {out.resolve()}")
    return summary


if __name__ == "__main__":
    main()
