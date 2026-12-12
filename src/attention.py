"""Explicit scaled dot-product attention with independent example/head gates.

The pretrained Q/K/V projections are reused. All attention arithmetic below is
implemented directly, without nn.MultiheadAttention or fused attention APIs.
This intentionally supports BERT encoder self-attention with absolute positions.
"""
from __future__ import annotations

import math

import torch
from torch import nn


class GatedSelfAttention(nn.Module):
    def __init__(self, original: nn.Module):
        super().__init__()
        if original.position_embedding_type != "absolute":
            raise ValueError("Only absolute-position BERT is supported")
        self.query = original.query
        self.key = original.key
        self.value = original.value
        self.dropout = original.dropout
        self.num_attention_heads = original.num_attention_heads
        self.attention_head_size = original.attention_head_size
        self.all_head_size = original.all_head_size
        self.gate = None

    def forward(self, hidden_states, attention_mask=None, head_mask=None,
                encoder_hidden_states=None, past_key_values=None,
                output_attentions=False, cache_position=None, **kwargs):
        if encoder_hidden_states is not None or past_key_values is not None:
            raise ValueError("Encoder self-attention only")
        b, n, _ = hidden_states.shape
        h, d = self.num_attention_heads, self.attention_head_size

        def split(projection):
            return projection(hidden_states).reshape(b, n, h, d).transpose(1, 2)

        q, k, v = split(self.query), split(self.key), split(self.value)
        scores = (q @ k.transpose(-1, -2)) / math.sqrt(d)
        if attention_mask is not None:
            scores = scores + attention_mask
        probabilities = scores.softmax(dim=-1)
        weights = self.dropout(probabilities)
        if head_mask is not None:
            weights = weights * head_mask
        context = weights @ v
        if self.gate is not None:
            context = context * self.gate[:, :, None, None]
        context = context.transpose(1, 2).contiguous().reshape(b, n, h * d)
        # Return the un-gated probabilities for interpreting attention patterns.
        return context, probabilities


def install_gates(model):
    for layer in model.bert.encoder.layer:
        layer.attention.self = GatedSelfAttention(layer.attention.self)
    return model


def set_gates(model, gates):
    """gates has shape [batch, layer, head], or is None for the full model."""
    for i, layer in enumerate(model.bert.encoder.layer):
        layer.attention.self.gate = None if gates is None else gates[:, i, :]


def normalized_importance(importance):
    return importance / importance.norm(p=2, dim=-1, keepdim=True).clamp_min(1e-12)


def remove_lowest(mask, importance, count, minimum_per_layer=0):
    """Deterministic global ranking with optional layer survival constraint."""
    out = mask.clone()
    order = torch.argsort(importance.flatten(), stable=True).tolist()
    removed = []
    width = mask.shape[1]
    for flat in order:
        layer, head = divmod(flat, width)
        if out[layer, head] and out[layer].sum() > minimum_per_layer:
            out[layer, head] = 0
            removed.append((layer, head))
            if len(removed) == count:
                break
    if len(removed) != count:
        raise ValueError(f"Cannot remove {count} heads under the layer constraint")
    return out, removed
