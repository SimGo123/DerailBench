"""One place that writes every figure, as PNG (raster), PDF (vector) and SVG (vector, for web pages).
Every plot script saves through save(), so a new or changed figure always lands in all formats.

    from analysis.figsave import save
    save(fig, "score_all_cells")              # figures/png/score_all_cells.png + figures/pdf/... + figures/svg/...
    save(fig, "context_keys_a", png=False)    # vector-only panel (PDF + SVG)

Output folders: figures/png, figures/pdf and figures/svg in the repo, or FIGURES_PNG_DIR, FIGURES_PDF_DIR and
FIGURES_SVG_DIR (paths relative to the repo root) from the environment or .env. With FIGURES_SVG_PNG_DIR set, every
SVG is also written there as a PNG (same figure, for places that take no SVG).
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DIRS = {fmt: ROOT / os.getenv(f"FIGURES_{fmt.upper()}_DIR", f"figures/{fmt}") for fmt in ("png", "pdf", "svg")}
SVG_PNG = ROOT / os.environ["FIGURES_SVG_PNG_DIR"] if os.getenv("FIGURES_SVG_PNG_DIR") else None


def save(fig, name, dpi=180, png=True, pdf=True, svg=None):
    """svg defaults to pdf (every vector figure also as SVG); svg=True with pdf=False = SVG-only figure"""
    out = []
    for fmt, on in (("png", png), ("pdf", pdf), ("svg", pdf if svg is None else svg)):
        if on:
            DIRS[fmt].mkdir(parents=True, exist_ok=True)
            path = DIRS[fmt] / f"{name}.{fmt}"
            fig.savefig(path, **({"dpi": dpi} if fmt == "png" else {}))
            out.append(path)
            if fmt == "svg" and SVG_PNG:  # the SVG's twin as a PNG, 200 dpi
                SVG_PNG.mkdir(parents=True, exist_ok=True)
                fig.savefig(SVG_PNG / f"{name}.png", dpi=200)
                out.append(SVG_PNG / f"{name}.png")
    print("wrote", *out)
    return out
