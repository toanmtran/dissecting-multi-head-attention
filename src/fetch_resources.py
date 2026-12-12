"""Download immutable public inputs; never reads account credentials."""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL = "gchhablani/bert-base-cased-finetuned-sst2"
DATASET = "nyu-mll/glue"
MODEL_REVISION = "e3a2a13efbaaf56afd02eb7333952ea22a693c45"
DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"
SESSION = requests.Session()


def get(url, target):
    target = ROOT / target
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and target.stat().st_size > 0:
        print(f"Cached {target.relative_to(ROOT)}", flush=True)
        return
    for attempt in range(4):
        try:
            with SESSION.get(url, stream=True, timeout=(30, 180)) as r:
                r.raise_for_status()
                tmp = target.with_suffix(target.suffix + ".part")
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(4 * 1024 * 1024):
                        f.write(chunk)
                tmp.replace(target)
            print(f"Downloaded {target.relative_to(ROOT)} ({target.stat().st_size:,} bytes)", flush=True)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--papers', action='store_true', help='Also download the reference papers.')
    args = parser.parse_args()
    manifest_path=ROOT/'data/input_manifest.json'
    expected=json.loads(manifest_path.read_text()) if manifest_path.exists() else None
    response=SESSION.get(f"https://huggingface.co/api/models/{MODEL}/revision/{MODEL_REVISION}", timeout=45)
    response.raise_for_status()
    model_info=response.json()
    model_sha, data_sha = MODEL_REVISION, DATASET_REVISION
    files = {x["rfilename"] for x in model_info["siblings"]}
    desired = ["config.json", "vocab.txt", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "README.md"]
    desired.append("model.safetensors" if "model.safetensors" in files else "pytorch_model.bin")
    for f in desired:
        if f in files:
            get(f"https://huggingface.co/{MODEL}/resolve/{model_sha}/{f}", f"data/model/{f}")
    for split in ["train", "validation", "test"]:
        fname = f"sst2/{split}-00000-of-00001.parquet"
        get(f"https://huggingface.co/datasets/{DATASET}/resolve/{data_sha}/{fname}", f"data/sst2/{split}.parquet")
    resources = {
        "research/michel2019.pdf": "https://arxiv.org/pdf/1905.10650v3",
        "research/vaswani2017.pdf": "https://arxiv.org/pdf/1706.03762",
        "research/devlin2019.pdf": "https://aclanthology.org/N19-1423.pdf",
        "research/clark2019.pdf": "https://aclanthology.org/W19-4828.pdf",
        "research/voita2019.pdf": "https://aclanthology.org/P19-1580.pdf",
        "research/jain2019.pdf": "https://aclanthology.org/N19-1357.pdf",
    }
    if args.papers:
        for target, url in resources.items():
            get(url, target)
    manifest = {"model_id": MODEL, "model_revision": model_sha, "dataset_id": DATASET,
                "dataset_revision": data_sha, "download_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "files": {}}
    for folder in [ROOT / "data/model", ROOT / "data/sst2"]:
        for p in sorted(folder.iterdir()):
            if p.is_file():
                key=p.relative_to(ROOT).as_posix()
                with p.open('rb') as handle:digest=hashlib.file_digest(handle,'sha256').hexdigest()
                info={"bytes":p.stat().st_size,"sha256":digest}
                if expected and key in expected['files'] and info!=expected['files'][key]:
                    raise RuntimeError(f'Input hash differs from the supplied manifest: {key}')
                manifest['files'][key]=info
    # Preserve the original provenance timestamp and reference checksums.
    if not expected:manifest_path.write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in manifest.items() if k != "files"}), flush=True)


if __name__ == "__main__":
    main()
