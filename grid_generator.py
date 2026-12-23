"""STEP 4 - Draw grids and figures (Pillow only, no GUI).

    python grid_generator.py --feature clip --arrangement all --n 400
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from visual_analysis import ARRANGEMENTS, Explorer, build_view, pretty

GOLD, LIME = (255, 190, 0), (60, 200, 60)


def cell_image(ex, i, cell=96, role=None, dim=False):
    """One thumbnail. role: 'selected' / 'related' draws a coloured border; dim fades it."""
    im = ex.thumb(i).resize((cell, cell))
    if dim:
        im = Image.blend(im, Image.new("RGB", im.size, (255, 255, 255)), 0.65)
    if role:
        w = 5 if role == "selected" else 4
        ImageDraw.Draw(im).rectangle([0, 0, cell - 1, cell - 1], outline=GOLD if role == "selected" else LIME, width=w)
    return im


def make_grid(ex, slots, cols, cell=96, selected=None, related=None, numbers=False, pad=2):
    slots = list(slots)
    rows = int(np.ceil(len(slots) / cols))
    canvas = Image.new("RGB", (cols * (cell + pad) + pad, rows * (cell + pad) + pad), (245, 245, 245))
    related = set(related or [])
    fade = selected is not None or bool(related)
    d = ImageDraw.Draw(canvas)
    for pos, i in enumerate(slots):
        if i < 0:
            continue
        role = "selected" if i == selected else "related" if i in related else None
        x, y = pad + (pos % cols) * (cell + pad), pad + (pos // cols) * (cell + pad)
        canvas.paste(cell_image(ex, i, cell, role, dim=fade and role is None), (x, y))
        if numbers:
            d.rectangle([x, y, x + 24, y + 11], fill=(0, 0, 0))
            d.text((x + 2, y), str(pos), fill=(255, 255, 255))
    return canvas


def cell_at(x, y, cols, cell, pad=2):
    """Grid position under pixel (x, y)."""
    return int((y - pad) // (cell + pad)) * cols + int((x - pad) // (cell + pad))


def titled(img, title, h=26):
    out = Image.new("RGB", (img.width, img.height + h), (255, 255, 255))
    out.paste(img, (0, h))
    ImageDraw.Draw(out).text((6, 7), title, fill=(0, 0, 0))
    return out


def arrangement_figure(ex, feature, n=400, seed=0, cell=64):
    """2x2 figure: raster / random / zigzag / similarity for one feature."""
    panels = []
    for m in ["raster", "random", "zigzag", "similarity"]:
        slots, cols = build_view(ex, n, None, seed, feature, m)
        panels.append(titled(make_grid(ex, slots, cols, cell), f"{ARRANGEMENTS[m]}  |  features: {pretty(feature)}"))
    w, h = panels[0].size
    fig = Image.new("RGB", (2 * w + 10, 2 * h + 10), (255, 255, 255))
    for j, p in enumerate(panels):
        fig.paste(p, ((j % 2) * (w + 10), (j // 2) * (h + 10)))
    return fig


def query_figure(ex, q, idx, scores, cell=130):
    items = [q] + list(idx)
    labels = ["QUERY: " + ex.meta.species[q]] + [f"{s:.2f} {ex.meta.species[j]}" for j, s in zip(idx, scores)]
    W = cell * len(items)
    fig = Image.new("RGB", (W, cell + 16), (255, 255, 255))
    d = ImageDraw.Draw(fig)
    for c, (i, lab) in enumerate(zip(items, labels)):
        fig.paste(cell_image(ex, i, cell, "selected" if c == 0 else None), (c * cell, 0))
        d.text((c * cell + 2, cell + 2), lab[:22], fill=(0, 0, 0))
    return fig


def retrieval_comparison(ex, q, features, k=9, cell=110):
    """Same query image, one row of neighbours per feature type -> shows how features disagree."""
    rows = []
    for f in features:
        idx, s = ex.neighbours(f, q, k)
        rows.append(titled(query_figure(ex, q, idx, s, cell), pretty(f)))
    fig = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (255, 255, 255))
    y = 0
    for r in rows:
        fig.paste(r, (0, y))
        y += r.height
    return fig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--feature", default="clip")
    ap.add_argument("--arrangement", default="all", choices=["all"] + list(ARRANGEMENTS))
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--species", nargs="*", help="e.g. --species 'Song Sparrow' 'Fox Sparrow'")
    ap.add_argument("--cell", type=int, default=96)
    ap.add_argument("--out", default="results/grids")
    a = ap.parse_args()
    ex = Explorer(a.cache_dir)
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for m in (ARRANGEMENTS if a.arrangement == "all" else [a.arrangement]):
        slots, cols = build_view(ex, a.n, a.species, a.seed, a.feature, m)
        p = Path(a.out) / f"grid_{a.feature}_{m}.png"
        make_grid(ex, slots, cols, a.cell).save(p)
        print("saved", p)


if __name__ == "__main__":
    main()
