"""Build the course report's figures from source, in vector and screen formats."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.transforms import Bbox

from report_art import style
from plate_inputs import collect
from report_mechanisms import access_routes, one_head, parallel_heads
from report_measurements import (
    alternative_score, selection, sentiment_maps, sentiment_outcomes,
    translation_maps, translation_outcomes,
)

ROOT = Path(__file__).resolve().parents[1]
FIGURES = {
    "attention_row": one_head,
    "parallel": parallel_heads,
    "access": access_routes,
    "selection": selection,
    "sentiment_maps": sentiment_maps,
    "sentiment_results": sentiment_outcomes,
    "translation_maps": translation_maps,
    "translation_results": translation_outcomes,
    "score": alternative_score,
}


def main():
    style()
    data = collect()
    out = ROOT / "report/figures"
    out.mkdir(parents=True, exist_ok=True)
    for name, draw in FIGURES.items():
        fig = draw(data)
        w,h=fig.get_size_inches()
        bounds=Bbox.from_extents(0,-.8/25.4,w,h+.8/25.4)
        for extension in ("pdf", "svg", "png"):
            fig.savefig(out / f"study_{name}.{extension}", dpi=500, bbox_inches=bounds)
        plt.close(fig)
        print(f"Wrote {name}")


if __name__ == "__main__":
    main()
