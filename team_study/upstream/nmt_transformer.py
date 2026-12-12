"""Encoder-decoder Transformer for NMT with gated attention heads.

Three kinds of multi-head attention are gated separately, as in Michel et al. (2019):

    type 0: encoder self-attention       (Enc-Self)
    type 1: decoder self-attention       (Dec-Self, causal)
    type 2: encoder-decoder attention    (Enc-Dec)

All gates live in one tensor ``model.gates.mask`` of shape [3, L, H].  Head h of
an attention block computes ``xi_h * softmax(Q_h K_h^T / sqrt(d_k)) V_h`` before
the output projection W^O, i.e. exactly Eq. (gated MHA).  With
``mask.requires_grad = True`` the gradient dL/dxi_h is the first-order Taylor
importance of the head.

``physically_prune(model, mask)`` slices the projection matrices of pruned heads
so that decoding speed and parameter counts can be measured.
"""
from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ATTN_TYPES = ["Enc-Self", "Dec-Self", "Enc-Dec"]
PAD, BOS, EOS, UNK = 0, 1, 2, 3


class GateHolder:
    """Shared container of head gates xi, shape [n_types, n_layers, n_heads]."""

    def __init__(self, n_layers: int, n_heads: int, device=None):
        self.mask = torch.ones(len(ATTN_TYPES), n_layers, n_heads, device=device)

    def reset(self):
        with torch.no_grad():
            self.mask.fill_(1.0)
        self.mask.grad = None

    def set(self, mask: torch.Tensor):
        with torch.no_grad():
            self.mask.copy_(mask.view_as(self.mask).to(self.mask.device))

    def requires_grad_(self, flag: bool = True):
        self.mask.requires_grad_(flag)
        return self


class GatedMultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, attn_dropout: float, gates: GateHolder, a_type: int, layer: int):
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.head_dim = d_model // n_heads
        inner = n_heads * self.head_dim
        self.q = nn.Linear(d_model, inner)
        self.k = nn.Linear(d_model, inner)
        self.v = nn.Linear(d_model, inner)
        self.o = nn.Linear(inner, d_model)
        self.dropout = nn.Dropout(attn_dropout)
        self._gates, self.a_type, self.layer = gates, a_type, layer
        self.use_gates = True
        self.store_attention = False
        self.last_attention: Optional[torch.Tensor] = None

    def forward(self, x_q, x_kv, key_padding_mask=None, causal: bool = False):
        B, Tq, _ = x_q.shape
        Tk = x_kv.shape[1]
        h, d = self.n_heads, self.head_dim
        if h == 0:  # every head physically pruned: only the bias of W^O remains
            return self.o.bias.view(1, 1, -1).expand(B, Tq, -1)
        q = self.q(x_q).view(B, Tq, h, d).transpose(1, 2)
        k = self.k(x_kv).view(B, Tk, h, d).transpose(1, 2)
        v = self.v(x_kv).view(B, Tk, h, d).transpose(1, 2)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        if key_padding_mask is not None:  # True = padding
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        if causal:
            cm = torch.ones(Tq, Tk, dtype=torch.bool, device=x_q.device).triu(1)
            scores = scores.masked_fill(cm, float("-inf"))
        attn = torch.softmax(scores.float(), dim=-1).to(q.dtype)
        if self.store_attention:
            self.last_attention = attn.detach()
        ctx = self.dropout(attn) @ v  # [B, h, Tq, d]
        if self.use_gates:
            g = self._gates.mask[self.a_type, self.layer]
            if g.requires_grad or not bool(torch.all(g == 1)):
                ctx = ctx * g.to(ctx.dtype).view(1, h, 1, 1)
        return self.o(ctx.transpose(1, 2).reshape(B, Tq, h * d))


class FeedForward(nn.Sequential):
    def __init__(self, d_model, d_ff, dropout):
        super().__init__(nn.Linear(d_model, d_ff), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_ff, d_model))


class EncoderLayer(nn.Module):
    def __init__(self, cfg, gates, layer):
        super().__init__()
        self.self_attn = GatedMultiHeadAttention(cfg["d_model"], cfg["n_heads"], cfg["attn_dropout"], gates, 0, layer)
        self.ff = FeedForward(cfg["d_model"], cfg["d_ff"], cfg["dropout"])
        self.ln1, self.ln2 = nn.LayerNorm(cfg["d_model"]), nn.LayerNorm(cfg["d_model"])
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x, src_pad):
        y = self.ln1(x)
        x = x + self.drop(self.self_attn(y, y, src_pad))
        return x + self.drop(self.ff(self.ln2(x)))


class DecoderLayer(nn.Module):
    def __init__(self, cfg, gates, layer):
        super().__init__()
        d = cfg["d_model"]
        self.self_attn = GatedMultiHeadAttention(d, cfg["n_heads"], cfg["attn_dropout"], gates, 1, layer)
        self.cross_attn = GatedMultiHeadAttention(d, cfg["n_heads"], cfg["attn_dropout"], gates, 2, layer)
        self.ff = FeedForward(d, cfg["d_ff"], cfg["dropout"])
        self.ln1, self.ln2, self.ln3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(cfg["dropout"])

    def forward(self, x, memory, src_pad, tgt_pad):
        y = self.ln1(x)
        x = x + self.drop(self.self_attn(y, y, tgt_pad, causal=True))
        x = x + self.drop(self.cross_attn(self.ln2(x), memory, src_pad))
        return x + self.drop(self.ff(self.ln3(x)))


def sinusoidal_positions(max_len: int, d: int) -> torch.Tensor:
    pos = torch.arange(max_len).unsqueeze(1)
    div = torch.exp(torch.arange(0, d, 2) * (-math.log(10000.0) / d))
    pe = torch.zeros(max_len, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(pos * div), torch.cos(pos * div)
    return pe


class Seq2SeqTransformer(nn.Module):
    """Pre-LN Transformer with shared (tied) source/target/output embeddings."""

    def __init__(self, vocab_size: int, d_model=512, n_heads=8, n_layers=6, d_ff=2048, dropout=0.3,
                 attn_dropout=0.1, max_len=256):
        super().__init__()
        self.cfg = dict(vocab_size=vocab_size, d_model=d_model, n_heads=n_heads, n_layers=n_layers, d_ff=d_ff,
                        dropout=dropout, attn_dropout=attn_dropout, max_len=max_len)
        self.gates = GateHolder(n_layers, n_heads)
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=PAD)
        nn.init.normal_(self.embed.weight, 0, d_model ** -0.5)
        with torch.no_grad():
            self.embed.weight[PAD].zero_()
        self.register_buffer("pos", sinusoidal_positions(max_len, d_model), persistent=False)
        self.drop = nn.Dropout(dropout)
        self.encoder = nn.ModuleList([EncoderLayer(self.cfg, self.gates, l) for l in range(n_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(self.cfg, self.gates, l) for l in range(n_layers)])
        self.enc_ln, self.dec_ln = nn.LayerNorm(d_model), nn.LayerNorm(d_model)
        self.scale = math.sqrt(d_model)

    # -- gates follow the module's device -------------------------------------------------
    def to(self, *args, **kwargs):
        out = super().to(*args, **kwargs)
        dev = next(self.parameters()).device
        self.gates.mask = self.gates.mask.detach().to(dev)
        return out

    def attention_modules(self) -> List[List[GatedMultiHeadAttention]]:
        """[type][layer] -> attention module."""
        return [[l.self_attn for l in self.encoder], [l.self_attn for l in self.decoder],
                [l.cross_attn for l in self.decoder]]

    def _embed(self, ids):
        return self.drop(self.embed(ids) * self.scale + self.pos[: ids.size(1)])

    def encode(self, src):
        src_pad = src.eq(PAD)
        x = self._embed(src)
        for layer in self.encoder:
            x = layer(x, src_pad)
        return self.enc_ln(x), src_pad

    def decode(self, tgt_in, memory, src_pad):
        tgt_pad = tgt_in.eq(PAD)
        x = self._embed(tgt_in)
        for layer in self.decoder:
            x = layer(x, memory, src_pad, tgt_pad)
        return self.dec_ln(x) @ self.embed.weight.t()  # tied output projection

    def forward(self, src, tgt_in):
        memory, src_pad = self.encode(src)
        return self.decode(tgt_in, memory, src_pad)

    @torch.no_grad()
    def greedy_decode(self, src, max_extra: int = 30, max_len: int = 120):
        self.eval()
        memory, src_pad = self.encode(src)
        B = src.size(0)
        limit = min(max_len, src.size(1) + max_extra)
        ys = torch.full((B, 1), BOS, dtype=torch.long, device=src.device)
        done = torch.zeros(B, dtype=torch.bool, device=src.device)
        for _ in range(limit):
            logits = self.decode(ys, memory, src_pad)[:, -1]
            nxt = logits.argmax(-1)
            nxt = torch.where(done, torch.full_like(nxt, PAD), nxt)
            ys = torch.cat([ys, nxt[:, None]], 1)
            done |= nxt.eq(EOS)
            if bool(done.all()):
                break
        return ys[:, 1:]


# ----------------------------------------------------------------------------- pruning
def _slice(linear: nn.Linear, idx: torch.Tensor, dim: int) -> nn.Linear:
    idx = idx.to(linear.weight.device)
    W = linear.weight.index_select(dim, idx)
    new = nn.Linear(W.shape[1], W.shape[0], bias=linear.bias is not None).to(linear.weight.device, linear.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(W)
        if linear.bias is not None:
            new.bias.copy_(linear.bias if dim == 1 else linear.bias[idx])
    return new


@torch.no_grad()
def physically_prune(model: Seq2SeqTransformer, mask: torch.Tensor) -> Seq2SeqTransformer:
    """Remove heads with mask == 0 (mask shape [3, L, H]); disables gates afterwards."""
    mask = mask.view(len(ATTN_TYPES), model.cfg["n_layers"], model.cfg["n_heads"])
    for t, mods in enumerate(model.attention_modules()):
        for l, m in enumerate(mods):
            m.use_gates = False
            keep = [h for h in range(m.n_heads) if mask[t, l, h] > 0]
            if len(keep) == m.n_heads:
                continue
            d = m.head_dim
            idx = (torch.cat([torch.arange(h * d, (h + 1) * d) for h in keep]) if keep
                   else torch.zeros(0)).long()
            m.q, m.k, m.v = _slice(m.q, idx, 0), _slice(m.k, idx, 0), _slice(m.v, idx, 0)
            m.o = _slice(m.o, idx, 1)
            m.n_heads = len(keep)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
