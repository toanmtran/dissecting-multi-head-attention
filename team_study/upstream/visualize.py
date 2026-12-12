"""Figures for Project 58 (matplotlib only, publication style)."""
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3,
})

METHOD_STYLE = {
    "taylor_iterative": ("Taylor (iterative)", "#1f4e9c", "o", "-"),
    "taylor_oneshot": ("Taylor (one-shot)", "#5a9bd4", "s", "--"),
    "weight_taylor": ("Weight-Taylor (one-shot)", "#2a9d8f", "^", "--"),
    "ablation_oracle": ("Single-head ablation ranking", "#e9a03b", "D", ":"),
    "taylor_raw_iterative": ("Taylor raw, no layer-norm (iterative)", "#7b3fa0", "v", "-"),
    "taylor_raw_oneshot": ("Taylor raw, no layer-norm (one-shot)", "#b48ad1", "<", "--"),
    "random": ("Random (mean $\\pm$ std)", "#c0392b", "x", "-"),
}


def plot_pruning_curves(curves: Dict[str, Dict], out_path: str, base_acc: float, metric: str = "accuracy"):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, (label, color, marker, ls) in METHOD_STYLE.items():
        if key not in curves:
            continue
        c = curves[key]
        x = np.array(c["percent"])
        y = np.array(c[metric]) * 100
        ax.plot(x, y, ls, color=color, marker=marker, ms=4, lw=1.6, label=label)
        if "std" in c:
            s = np.array(c["std"]) * 100
            ax.fill_between(x, y - s, y + s, color=color, alpha=0.15, lw=0)
    ax.axhline(base_acc * 100, color="grey", lw=0.8, ls="--")
    ax.axhline(50, color="black", lw=0.6, ls=":")
    ax.text(88, 51, "chance", fontsize=8, ha="right")
    ax.set_xlabel("Percentage of heads pruned (%)")
    ax.set_ylabel("SST-2 dev accuracy (%)" if metric == "accuracy" else "Macro-F1 (%)")
    ax.set_ylim(45, 100)
    ax.set_title("BERT-base on SST-2: accuracy vs. heads pruned")
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(out_path)
    plt.close(fig)


def _heatmap(ax, M, title, cmap, vmin=None, vmax=None, fmt="{:.1f}", annotate=True, cbar_label=""):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    L, H = M.shape
    ax.set_xticks(range(H)); ax.set_xticklabels([str(h + 1) for h in range(H)], fontsize=7)
    ax.set_yticks(range(L)); ax.set_yticklabels([str(l + 1) for l in range(L)], fontsize=7)
    ax.set_xlabel("Head"); ax.set_ylabel("Layer"); ax.set_title(title, fontsize=10)
    ax.grid(False)
    if annotate:
        lim = np.nanmax(np.abs(M)) if vmax is None else max(abs(vmin or 0), abs(vmax))
        for l in range(L):
            for h in range(H):
                v = M[l, h]
                ax.text(h, l, fmt.format(v), ha="center", va="center", fontsize=5.5,
                        color="white" if abs(v) > 0.6 * lim else "black")
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cb.set_label(cbar_label, fontsize=8)
    return im


def plot_importance_heatmap(scores: np.ndarray, out_path: str, title="Normalised Taylor importance $I_h$"):
    fig, ax = plt.subplots(figsize=(6.4, 5.0))
    _heatmap(ax, scores, title, "viridis", fmt="{:.2f}", cbar_label="importance")
    fig.savefig(out_path)
    plt.close(fig)


def plot_layer_sensitivity(head_delta: np.ndarray, layer_delta: Sequence[float], best_head_delta: Sequence[float],
                           out_path: str):
    """Left: single-head ablation heatmap (Delta acc, pp). Right: whole-layer ablation bars."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.35, 1]})
    D = head_delta * 100
    lim = max(0.5, np.abs(D).max())
    _heatmap(ax1, D, "Accuracy change when masking a single head (pp)", "RdBu", -lim, lim,
             fmt="{:+.1f}", cbar_label="$\\Delta$ acc (pp)")
    L = len(layer_delta)
    y = np.arange(L)
    ax2.barh(y - 0.2, np.array(layer_delta) * 100, 0.4, color="#c0392b", label="all heads of layer pruned")
    ax2.barh(y + 0.2, np.array(best_head_delta) * 100, 0.4, color="#1f4e9c", label="only best head kept")
    ax2.set_yticks(y); ax2.set_yticklabels([str(l + 1) for l in range(L)])
    ax2.invert_yaxis()
    ax2.axvline(0, color="black", lw=0.6)
    ax2.set_xlabel("$\\Delta$ accuracy (pp)"); ax2.set_ylabel("Layer")
    ax2.set_title("Layer-wise sensitivity", fontsize=10)
    ax2.legend(fontsize=8, loc="lower left")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_attention_grid(maps: List[np.ndarray], titles: List[str], tokens: List[str], out_path: str,
                        suptitle: str = "", ncols: int = 4, row_labels: Optional[List[str]] = None):
    n = len(maps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.1 * ncols, 3.2 * nrows))
    axes = np.atleast_2d(axes)
    T = len(tokens)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off"); continue
        ax.imshow(maps[i][:T, :T], cmap="Blues", vmin=0, vmax=1)
        ax.set_xticks(range(T)); ax.set_xticklabels(tokens, rotation=90, fontsize=5.5)
        ax.set_yticks(range(T)); ax.set_yticklabels(tokens, fontsize=5.5)
        ax.set_title(titles[i], fontsize=8)
        ax.grid(False)
    if row_labels:
        for r, lab in enumerate(row_labels[:nrows]):
            axes[r, 0].annotate(lab, xy=(-0.42, 0.5), xycoords="axes fraction", rotation=90, ha="center",
                                va="center", fontsize=10, fontweight="bold")
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_head_types(labels: List[List[str]], importance: np.ndarray, pattern_names: List[str], out_path: str):
    L, H = len(labels), len(labels[0])
    cats = [p for p in pattern_names if any(p in row for row in labels)]
    cmap = plt.get_cmap("tab10")
    idx = np.array([[cats.index(labels[l][h]) for h in range(H)] for l in range(L)])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), gridspec_kw={"width_ratios": [1.2, 1]})
    from matplotlib.colors import ListedColormap
    ax1.imshow(idx, cmap=ListedColormap([cmap(i) for i in range(len(cats))]), aspect="auto",
               vmin=-0.5, vmax=len(cats) - 0.5)
    ax1.set_xticks(range(H)); ax1.set_xticklabels([str(h + 1) for h in range(H)], fontsize=7)
    ax1.set_yticks(range(L)); ax1.set_yticklabels([str(l + 1) for l in range(L)], fontsize=7)
    ax1.set_xlabel("Head"); ax1.set_ylabel("Layer"); ax1.grid(False)
    ax1.set_title("Functional type of each head", fontsize=10)
    handles = [plt.Rectangle((0, 0), 1, 1, color=cmap(i)) for i in range(len(cats))]
    ax1.legend(handles, cats, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=4)
    # Importance distribution by type
    data = [importance[idx == i] for i in range(len(cats))]
    bp = ax2.boxplot(data, vert=False, patch_artist=True)
    for i, patch in enumerate(bp["boxes"]):
        patch.set_facecolor(cmap(i)); patch.set_alpha(0.7)
    ax2.set_yticks(range(1, len(cats) + 1)); ax2.set_yticklabels([f"{c} (n={len(d)})" for c, d in zip(cats, data)],
                                                                 fontsize=8)
    ax2.set_xlabel("Normalised Taylor importance")
    ax2.set_title("Importance by head type", fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_importance_vs_ablation(importance: np.ndarray, delta: np.ndarray, rho: float, out_path: str):
    fig, ax = plt.subplots(figsize=(5.0, 3.8))
    L = importance.shape[0]
    sc = ax.scatter(importance.flatten(), delta.flatten() * 100, c=np.repeat(np.arange(1, L + 1), importance.shape[1]),
                    cmap="viridis", s=14)
    plt.colorbar(sc, ax=ax, label="layer")
    ax.set_xlabel("Normalised Taylor importance $I_h$")
    ax.set_ylabel("$\\Delta$ accuracy when masked (pp)")
    ax.set_title(f"Taylor score vs. ablation (Spearman $\\rho$ = {rho:.2f})", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


def plot_pruned_per_layer(masks: Dict[int, np.ndarray], out_path: str):
    """Number of heads pruned in every layer at selected global pruning levels."""
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    levels = sorted(masks)
    L = next(iter(masks.values())).shape[0]
    width = 0.8 / len(levels)
    cmap = plt.get_cmap("Blues")
    for i, p in enumerate(levels):
        pruned = (masks[p] == 0).sum(1)
        ax.bar(np.arange(L) + (i - len(levels) / 2 + 0.5) * width, pruned, width,
               color=cmap(0.35 + 0.6 * i / max(1, len(levels) - 1)), label=f"{p}% pruned")
    ax.set_xticks(range(L)); ax.set_xticklabels([str(l + 1) for l in range(L)])
    ax.set_xlabel("Layer"); ax.set_ylabel("# heads pruned")
    ax.set_title("Where does iterative Taylor pruning remove heads?", fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def plot_efficiency(eff: List[Dict], out_path: str, ylabel: str = "Accuracy (%)",
                    speed_label: str = "inference speed-up"):
    fig, ax1 = plt.subplots(figsize=(6.0, 3.6))
    p = [e["percent"] for e in eff]
    ax1.plot(p, [e["speedup"] for e in eff], "o-", color="#1f4e9c", label=speed_label)
    ax1.set_xlabel("Percentage of heads pruned (%)"); ax1.set_ylabel(f"Speed-up (x), {speed_label}", color="#1f4e9c")
    ax2 = ax1.twinx()
    ax2.plot(p, [e["accuracy"] * 100 for e in eff], "s--", color="#c0392b")
    ax2.set_ylabel(ylabel, color="#c0392b"); ax2.grid(False)
    metric = ylabel.split(" (")[0]
    ax1.set_title(f"Physical head pruning: speed vs. {metric if metric.isupper() or ' ' in metric else metric.lower()}",
                  fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


# =========================================================================== NMT (Multi30k)
TYPE_COLORS = {"Enc-Self": "#1f4e9c", "Dec-Self": "#2a9d8f", "Enc-Dec": "#c0392b"}


def plot_nmt_training(history: List[Dict], out_path: str):
    fig, ax1 = plt.subplots(figsize=(6.0, 3.6))
    ep = [h["epoch"] for h in history]
    ax1.plot(ep, [h["train_loss"] for h in history], "-", color="#5a9bd4", label="train loss (label-smoothed)")
    ax1.plot(ep, [h["val_loss"] for h in history], "-", color="#1f4e9c", label="val loss")
    ax1.set_xlabel("Epoch"); ax1.set_ylabel("Cross-entropy")
    ax2 = ax1.twinx()
    pts = [(h["epoch"], h["val_bleu"]) for h in history if "val_bleu" in h]
    ax2.plot([a for a, _ in pts], [b for _, b in pts], "o--", color="#c0392b", ms=3, label="val BLEU")
    ax2.set_ylabel("Val BLEU", color="#c0392b"); ax2.grid(False)
    h1, l1 = ax1.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax1.legend(h1 + h2, l1 + l2, fontsize=8, loc="center right")
    ax1.set_title("Transformer (6L, 8H) on Multi30k En$\\to$De", fontsize=10)
    fig.savefig(out_path)
    plt.close(fig)


def plot_nmt_pruning_curves(curves: Dict[str, Dict], base: float, out_path: str):
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    for key, (label, color, marker, ls) in METHOD_STYLE.items():
        if key not in curves:
            continue
        c = curves[key]
        x, y = np.array(c["percent"]), np.array(c["bleu"])
        ax.plot(x, y, ls, color=color, marker=marker, ms=4, lw=1.6, label=label)
        if "std" in c:
            s = np.array(c["std"])
            ax.fill_between(x, y - s, y + s, color=color, alpha=0.15, lw=0)
    ax.axhline(base, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Percentage of all 144 heads pruned (%)"); ax.set_ylabel("Val BLEU")
    ax.set_ylim(bottom=0)
    ax.set_title("NMT Transformer on Multi30k: BLEU vs. heads pruned")
    ax.legend(fontsize=8, loc="lower left")
    fig.savefig(out_path)
    plt.close(fig)


def plot_nmt_type_curves(by_type: Dict[str, Dict], base: float, out_path: str):
    fig, ax = plt.subplots(figsize=(6.0, 3.8))
    for name, c in by_type.items():
        ax.plot(c["percent"], c["bleu"], "o-", color=TYPE_COLORS.get(name), label=name, ms=4)
    ax.axhline(base, color="grey", lw=0.8, ls="--")
    ax.set_xlabel("Percentage of heads of *this* attention type pruned (%)"); ax.set_ylabel("Val BLEU")
    ax.set_ylim(bottom=0)
    ax.set_title("Sensitivity of each attention type (iterative Taylor)", fontsize=10)
    ax.legend(fontsize=8)
    fig.savefig(out_path)
    plt.close(fig)


def plot_nmt_sensitivity(delta: np.ndarray, layer_rows: List[Dict], types: List[str], out_path: str):
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), gridspec_kw={"width_ratios": [1, 1, 1, 1.15]})
    lim = max(0.3, float(np.abs(delta).max()))
    for t, name in enumerate(types):
        _heatmap(axes[t], delta[t], f"{name}: $\\Delta$BLEU, single head masked", "RdBu", -lim, lim,
                 fmt="{:+.1f}", cbar_label="$\\Delta$ BLEU")
    ax = axes[3]
    L = delta.shape[1]
    width = 0.27
    for t, name in enumerate(types):
        rows = [r for r in layer_rows if r["type"] == name]
        ax.barh(np.arange(L) + (t - 1) * width, [r["delta_layer_pruned"] for r in rows], width,
                color=TYPE_COLORS.get(name), label=name)
    ax.set_yticks(range(L)); ax.set_yticklabels([str(l + 1) for l in range(L)]); ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel("$\\Delta$ BLEU (all heads of the layer pruned)"); ax.set_ylabel("Layer")
    ax.set_title("Whole-layer removal", fontsize=10)
    ax.legend(fontsize=7, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_nmt_importance(scores: np.ndarray, types: List[str], out_path: str):
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    vmax = float(np.nanmax(scores[np.isfinite(scores)]))
    for t, name in enumerate(types):
        _heatmap(axes[t], scores[t], f"{name}: normalised Taylor $I_h$", "viridis", 0, vmax, fmt="{:.2f}")
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_nmt_pruned_per_layer(masks: Dict[int, np.ndarray], types: List[str], out_path: str,
                              title: str = "Heads removed by global iterative Taylor pruning"):
    fig, axes = plt.subplots(1, len(types), figsize=(12, 3.3), sharey=True)
    levels = sorted(masks)
    cmap = plt.get_cmap("Blues")
    for t, name in enumerate(types):
        ax = axes[t]
        L = next(iter(masks.values())).shape[1]
        width = 0.8 / max(1, len(levels))
        for i, p in enumerate(levels):
            ax.bar(np.arange(L) + (i - len(levels) / 2 + 0.5) * width, (masks[p][t] == 0).sum(-1), width,
                   color=cmap(0.35 + 0.6 * i / max(1, len(levels) - 1)), label=f"{p}% pruned")
        ax.set_xticks(range(L)); ax.set_xticklabels([str(l + 1) for l in range(L)])
        ax.set_xlabel("Layer"); ax.set_title(name, fontsize=10)
    axes[0].set_ylabel("# heads pruned")
    axes[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def plot_attention_grid_xy(maps, titles, row_tokens, col_tokens, out_path, suptitle="", ncols=4):
    n = len(maps)
    nrows = int(np.ceil(n / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(3.2 * ncols, 3.3 * nrows))
    axes = np.atleast_2d(axes)
    for i, ax in enumerate(axes.flat):
        if i >= n:
            ax.axis("off"); continue
        rt, ct = row_tokens[i], col_tokens[i]
        ax.imshow(maps[i][:len(rt), :len(ct)], cmap="Blues", vmin=0, vmax=1, aspect="auto")
        ax.set_xticks(range(len(ct))); ax.set_xticklabels([c.replace("\u2581", "_") for c in ct], rotation=90, fontsize=5.5)
        ax.set_yticks(range(len(rt))); ax.set_yticklabels([c.replace("\u2581", "_") for c in rt], fontsize=5.5)
        ax.set_title(titles[i], fontsize=7.5)
        ax.grid(False)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
