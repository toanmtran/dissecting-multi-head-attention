"""Shared I/O, tokenization, and inference. No network calls during experiments."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from attention import install_gates, set_gates

ROOT = Path(__file__).resolve().parents[1]
MAX_LENGTH = 128


def configure(threads=4, seed=2026):
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    np.random.seed(seed)


def save_json(path, obj):
    path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def load_model(gated=True):
    model = AutoModelForSequenceClassification.from_pretrained(
        ROOT / "data/model", local_files_only=True, attn_implementation="eager")
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return install_gates(model) if gated else model


def tokenizer():
    return AutoTokenizer.from_pretrained(ROOT / "data/model", local_files_only=True)


def read_data(split):
    return pd.read_parquet(ROOT / f"data/sst2/{split}.parquet")


def load_subset(name):
    manifest = json.loads((ROOT / "data/splits.json").read_text())
    if name == "evaluation":
        return read_data("validation").copy()
    ids = manifest[name]
    return read_data("train").set_index("idx", drop=False).loc[ids].reset_index(drop=True)


def batches(frame, tok, batch_size=8, max_length=MAX_LENGTH):
    # Length sorting reduces CPU padding. Indices preserve original row order.
    lengths = frame.sentence.str.len().to_numpy()
    order = np.argsort(lengths, kind="stable")
    for start in range(0, len(frame), batch_size):
        ix = order[start:start + batch_size]
        rows = frame.iloc[ix]
        enc = tok(rows.sentence.tolist(), padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt")
        yield ix, enc, torch.tensor(rows.label.to_numpy(), dtype=torch.long)


@torch.inference_mode()
def predict(model, frame, tok, mask=None, batch_size=8):
    logits = np.empty((len(frame), 2), dtype=np.float32)
    start = time.perf_counter()
    for ix, enc, labels in batches(frame, tok, batch_size):
        if isinstance(model.bert.encoder.layer[0].attention.self, __import__('attention').GatedSelfAttention):
            gate = None if mask is None else mask.unsqueeze(0).expand(len(ix), -1, -1)
            set_gates(model, gate)
        out = model(**enc)
        logits[ix] = out.logits.cpu().numpy()
    y = frame.label.to_numpy()
    loss = torch.nn.functional.cross_entropy(torch.from_numpy(logits), torch.tensor(y), reduction="none").numpy()
    pred = logits.argmax(-1)
    return {"logits": logits, "predictions": pred, "losses": loss,
            "correct": (pred == y), "accuracy": float(np.mean(pred == y)),
            "loss": float(loss.mean()), "seconds": time.perf_counter() - start}


def save_prediction(name, result, frame, mask):
    path = ROOT / "results/predictions"
    path.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path / f"{name}.npz", logits=result["logits"],
                        labels=frame.label.to_numpy(), ids=frame.idx.to_numpy(),
                        losses=result["losses"], mask=mask.numpy())
    return {k: result[k] for k in ["accuracy", "loss", "seconds"]}


def file_hash(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def environment():
    import transformers, scipy, psutil
    cpu_model=platform.processor() or platform.machine()
    if os.name=='nt':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
            cpu_model=winreg.QueryValueEx(key,'ProcessorNameString')[0].strip()
    elif Path('/proc/cpuinfo').exists():
        for line in Path('/proc/cpuinfo').read_text().splitlines():
            if line.startswith('model name'):
                cpu_model=line.split(':',1)[1].strip();break
    return {"python": platform.python_version(), "platform": platform.platform(),
            "torch": torch.__version__, "transformers": transformers.__version__,
            "numpy": np.__version__, "scipy": scipy.__version__,
            "torch_threads": torch.get_num_threads(), "logical_cpus": os.cpu_count(),
            "ram_gib": psutil.virtual_memory().total / 2**30,
            "cpu_model":cpu_model,
            "device": "cpu", "dtype": "float32"}
