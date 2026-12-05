"""One place that writes every figure, as PNG (raster), PDF (vector) and SVG (vector, for web pages).
Every plot script saves through save(), so a new or changed figure always lands in all formats.

    from analysis.figsave import save
    save(fig, "score_all_cells")              # figures/png/score_all_cells.png + figures/pdf/... + figures/svg/...
    save(fig, "context_keys_a", png=False)    # vector-only panel (PDF + SVG)

Output folders: figures/png, figures/pdf and figures/svg in the repo, or FIGURES_PNG_DIR, FIGURES_PDF_DIR and
FIGURES_SVG_DIR (paths relative to the repo root) from the environment or .env.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")
DIRS = {fmt: ROOT / os.getenv(f"FIGURES_{fmt.upper()}_DIR", f"figures/{fmt}") for fmt in ("png", "pdf", "svg")}


def save(fig, name, dpi=180, png=True, pdf=True, svg=None):
    """svg defaults to pdf (every vector figure also as SVG); svg=True with pdf=False = SVG-only figure"""
    out = []
    for fmt, on in (("png", png), ("pdf", pdf), ("svg", pdf if svg is None else svg)):
        if on:
            DIRS[fmt].mkdir(parents=True, exist_ok=True)
            path = DIRS[fmt] / f"{name}.{fmt}"
            fig.savefig(path, **({"dpi": dpi} if fmt == "png" else {}))
            out.append(path)
    print("wrote", *out)
    return out
