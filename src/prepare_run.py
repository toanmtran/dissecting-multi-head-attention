"""Create a clean BERT run directory without reusing the submitted predictions."""
from pathlib import Path
from shutil import copy2, copytree, ignore_patterns

ROOT = Path(__file__).resolve().parents[1]


def main():
    target = ROOT / "bert-run"
    if target.exists():
        raise SystemExit("bert-run already exists. Use a fresh checkout or rename the previous run.")
    target.mkdir()
    copytree(ROOT / "src", target / "src", ignore=ignore_patterns("__pycache__", "*.pyc"))
    (target / "data").mkdir()
    (target / "research").mkdir()
    for item in (ROOT / "research").glob("*.json"):
        copy2(item, target / "research")
    copy2(ROOT / "data/input_manifest.json", target / "data")
    copy2(ROOT / "requirements.txt", target)
    print(f"Prepared {target}. Run the BERT commands from this directory.")


if __name__ == "__main__":
    main()
