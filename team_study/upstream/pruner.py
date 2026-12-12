"""Head gating / pruning for BERT-style encoders.

Implements the gated multi-head attention of Michel et al. (2019):

    MHA(X) = sum_h  xi_h * Head_h(X) W_h^O ,   xi_h in {0, 1}

The concatenated per-head context vectors [Head_1, ..., Head_H] enter the
output projection W^O (``attention.output.dense``).  We register a forward
pre-hook on that projection and multiply the slice belonging to head ``h`` by
``xi_h``.  This is mathematically identical to the formula above, works with
every attention backend (eager / SDPA / flash) and does not depend on the
``head_mask`` argument, which was removed from recent ``transformers`` releases.

When the gate tensor requires gradients, ``dL/dxi_h`` evaluated at ``xi = 1`` is
exactly the first-order Taylor term ``sum_t (dL/dA_h) . A_h`` used as the head
importance score (see ``importance_scorer.py``).

``physically_prune_heads`` removes the rows / columns of pruned heads from the
projection matrices so that latency and memory savings can be measured.
"""
from __future__ import annotations

from typing import Dict, Iterable, List, Sequence, Tuple

import torch
import torch.nn as nn


# --------------------------------------------------------------------------- #
# Model introspection helpers
# --------------------------------------------------------------------------- #
def get_encoder_layers(model: nn.Module) -> nn.ModuleList:
    """Return the list of Transformer encoder layers of a HF BERT-like model."""
    base = getattr(model, getattr(model, "base_model_prefix", "bert"), model)
    if hasattr(base, "encoder") and hasattr(base.encoder, "layer"):
        return base.encoder.layer
    raise ValueError("Could not locate encoder layers (expected model.<prefix>.encoder.layer)")


def get_head_config(model: nn.Module) -> Tuple[int, int, int]:
    """(num_layers, num_heads, head_dim) of the *original* configuration."""
    cfg = model.config
    n_layers = cfg.num_hidden_layers
    n_heads = cfg.num_attention_heads
    head_dim = cfg.hidden_size // n_heads
    return n_layers, n_heads, head_dim


# --------------------------------------------------------------------------- #
# Soft / hard head gating with hooks
# --------------------------------------------------------------------------- #
class HeadMasker:
    """Attach per-head gates ``xi`` (shape [L, H]) to a BERT-like model.

    Usage::

        masker = HeadMasker(model)
        masker.set_mask(mask)            # 0/1 tensor [L, H]
        acc = evaluate(model, ...)
        masker.reset()                   # all heads active again
        masker.remove()                  # detach hooks
    """

    def __init__(self, model: nn.Module, requires_grad: bool = False):
        self.model = model
        self.layers = get_encoder_layers(model)
        self.n_layers, self.n_heads, self.head_dim = get_head_config(model)
        device = next(model.parameters()).device
        self.mask = torch.ones(self.n_layers, self.n_heads, device=device, requires_grad=requires_grad)
        self._handles = []
        for layer_idx, layer in enumerate(self.layers):
            proj = layer.attention.output.dense
            self._handles.append(proj.register_forward_pre_hook(self._make_hook(layer_idx)))

    # Hook ------------------------------------------------------------------ #
    def _make_hook(self, layer_idx: int):
        def hook(module, args):
            x = args[0]  # [B, T, H * d]  (concatenated head outputs)
            gate = self.mask[layer_idx]
            if (not gate.requires_grad) and bool(torch.all(gate == 1)):
                return None  # fast path, nothing pruned in this layer
            B, T, D = x.shape
            n_heads = D // self.head_dim
            g = gate.to(x.dtype).view(1, 1, n_heads, 1)
            x = (x.view(B, T, n_heads, self.head_dim) * g).view(B, T, D)
            return (x,) + tuple(args[1:])

        return hook

    # Mask manipulation ----------------------------------------------------- #
    def set_mask(self, mask: torch.Tensor) -> None:
        with torch.no_grad():
            self.mask.copy_(mask.to(self.mask.device, self.mask.dtype))

    def reset(self) -> None:
        with torch.no_grad():
            self.mask.fill_(1.0)
        if self.mask.grad is not None:
            self.mask.grad = None

    def prune(self, heads: Iterable[Tuple[int, int]]) -> None:
        with torch.no_grad():
            for l, h in heads:
                self.mask[l, h] = 0.0

    def requires_grad_(self, flag: bool = True) -> "HeadMasker":
        self.mask.requires_grad_(flag)
        return self

    def num_active(self) -> int:
        return int((self.mask.detach() > 0).sum().item())

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


# --------------------------------------------------------------------------- #
# Mask utilities
# --------------------------------------------------------------------------- #
def mask_from_ranking(ranking: Sequence[Tuple[int, int]], n_prune: int, n_layers: int, n_heads: int,
                      device=None) -> torch.Tensor:
    """Prune the first ``n_prune`` heads of ``ranking`` (least important first)."""
    mask = torch.ones(n_layers, n_heads, device=device)
    for l, h in list(ranking)[:n_prune]:
        mask[l, h] = 0.0
    return mask


def ranking_from_scores(scores: torch.Tensor, ascending: bool = True) -> List[Tuple[int, int]]:
    """Sort (layer, head) pairs by score; ascending -> least important first."""
    n_layers, n_heads = scores.shape
    flat = scores.flatten()
    order = torch.argsort(flat, descending=not ascending).tolist()
    return [(i // n_heads, i % n_heads) for i in order]


def mask_to_dict(mask: torch.Tensor) -> Dict[int, List[int]]:
    """{layer: [pruned heads]} representation."""
    out: Dict[int, List[int]] = {}
    for l in range(mask.shape[0]):
        pruned = [h for h in range(mask.shape[1]) if mask[l, h] == 0]
        if pruned:
            out[l] = pruned
    return out


# --------------------------------------------------------------------------- #
# Physical pruning (for latency / parameter measurements)
# --------------------------------------------------------------------------- #
class _EmptySelfAttention(nn.Module):
    """Replacement for a self-attention block whose heads were *all* pruned.

    It returns a zero-width context tensor, so that the following output
    projection (now ``Linear(0, hidden)``) produces only its bias, exactly as the
    gated model does when ``xi_h = 0`` for every head of the layer.
    """

    def forward(self, hidden_states, *args, **kwargs):
        empty = hidden_states.new_zeros(*hidden_states.shape[:-1], 0)
        return empty, None


def _slice_linear(linear: nn.Linear, index: torch.Tensor, dim: int) -> nn.Linear:
    index = index.to(linear.weight.device)
    W = linear.weight.index_select(dim, index).clone().detach()
    if linear.bias is not None:
        b = linear.bias.clone().detach() if dim == 1 else linear.bias[index].clone().detach()
    new = nn.Linear(W.shape[1], W.shape[0], bias=linear.bias is not None)
    new = new.to(device=linear.weight.device, dtype=linear.weight.dtype)
    with torch.no_grad():
        new.weight.copy_(W)
        if linear.bias is not None:
            new.bias.copy_(b)
    return new


@torch.no_grad()
def physically_prune_heads(model: nn.Module, mask: torch.Tensor) -> nn.Module:
    """Remove pruned heads' parameters in-place (model must still be un-pruned)."""
    layers = get_encoder_layers(model)
    _, n_heads, head_dim = get_head_config(model)
    for l, layer in enumerate(layers):
        keep = [h for h in range(n_heads) if mask[l, h] > 0]
        if len(keep) == n_heads:
            continue
        attn = layer.attention
        if len(keep) == 0:
            attn.self = _EmptySelfAttention()
            attn.output.dense = _slice_linear(attn.output.dense, torch.zeros(0, dtype=torch.long), dim=1)
            continue
        idx = torch.cat([torch.arange(h * head_dim, (h + 1) * head_dim) for h in keep]).long()
        sa = attn.self
        sa.query = _slice_linear(sa.query, idx, dim=0)
        sa.key = _slice_linear(sa.key, idx, dim=0)
        sa.value = _slice_linear(sa.value, idx, dim=0)
        sa.num_attention_heads = len(keep)
        sa.all_head_size = len(keep) * head_dim
        attn.output.dense = _slice_linear(attn.output.dense, idx, dim=1)
    return model


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
