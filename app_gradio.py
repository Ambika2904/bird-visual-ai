"""Gradio app.   Launch:  python app_gradio.py   (add --share for a public link, e.g. from Colab)"""
import argparse
from pathlib import Path

import gradio as gr
import numpy as np
import pandas as pd
from PIL import Image

from grid_generator import cell_image
from visual_analysis import ARRANGEMENTS, Explorer, build_view, pretty

ap = argparse.ArgumentParser()
ap.add_argument("--cache-dir", default="cache")
ap.add_argument("--results-dir", default="results")
ap.add_argument("--share", action="store_true")
args, _ = ap.parse_known_args()

EX = Explorer(args.cache_dir)
CELL = 84
FEATS = {pretty(k): k for k in EX.features}
ARR = {v: k for k, v in ARRANGEMENTS.items()}
BLANK = Image.new("RGB", (CELL, CELL), (240, 240, 240))


def grid_items(slots, selected=None, related=()):
    rel = set(related)
    fade = selected is not None or bool(rel)
    out = []
    for i in slots:
        if i < 0:
            out.append(BLANK)
            continue
        role = "selected" if i == selected else "related" if i in rel else None
        out.append(cell_image(EX, int(i), CELL, role, dim=fade and role is None))
    return out


def render(n, species, seed, feature, arrangement, projection):
    slots, cols = build_view(EX, int(n), species or None, int(seed), FEATS[feature], ARR[arrangement], projection)
    state = {"slots": slots.tolist(), "cols": cols}
    msg = f"Showing **{int((slots >= 0).sum())}** images · {ARRANGEMENTS[ARR[arrangement]]} · features: {feature}. Click any image."
    return gr.update(value=grid_items(slots), columns=cols), state, msg, None, [], None


def on_select(state, feature, k, evt: gr.SelectData):
    if not state or state["slots"][evt.index] < 0:
        return gr.update(), "Empty cell.", [], gr.update()
    i = state["slots"][evt.index]
    f = FEATS[feature]
    idx, sims = EX.neighbours(f, i, int(k))
    info = EX.info(i)
    same = int((EX.meta.species.values[idx] == info["species"]).sum())
    in_grid = len(set(idx.tolist()) & set(state["slots"]))
    md = (f"### {info['species']}\n- **Group:** {info['group']}  \n- **Image ID:** {info['image_id']}  \n"
          f"- **Split:** {info['split']}  \n- **File:** `{info['file']}`  \n- **Size:** {info['size']}  \n\n"
          f"**Similarity ({feature}):** {same}/{len(idx)} of the most similar images are the *same species*; "
          f"{in_grid} of them are visible in the grid (green borders).")
    gal = [(EX.thumb(j), f"{EX.meta.species[j]} · {s:.2f}") for j, s in zip(idx, sims)]
    big = EX.thumb(i).resize((256, 256))
    return gr.update(value=grid_items(state["slots"], i, idx)), md, gal, big


def text_search(text, k):
    if not text.strip():
        return []
    try:
        idx, s = EX.text_search(text, int(k))
    except Exception as e:          # CLIP missing
        raise gr.Error(str(e))
    return [(EX.thumb(j), f"{EX.meta.species[j]} · {sc:.2f}") for j, sc in zip(idx, s)]


def load_insights():
    r = Path(args.results_dir)
    tab = pd.read_csv(r / "purity_summary.csv").round(3) if (r / "purity_summary.csv").exists() else pd.DataFrame()
    figs = sorted((r / "figures").glob("*.png")) if (r / "figures").exists() else []
    return tab, [(str(p), p.stem) for p in figs]


with gr.Blocks(title="Bird Visual Intelligence Studio") as demo:
    gr.Markdown("# 🐦 Bird Visual Intelligence Studio\nExplore CUB-200-2011 bird photos as a grid. "
                "Rearrange by different features, click an image, and see what looks similar.")
    state = gr.State(None)
    with gr.Tab("Explore"):
        with gr.Row():
            with gr.Column(scale=1, min_width=280):
                feature = gr.Dropdown(list(FEATS), value=pretty("clip") if "clip" in EX.features else list(FEATS)[0], label="Feature type")
                arrangement = gr.Dropdown(list(ARR), value=ARRANGEMENTS["similarity"], label="Arrangement")
                projection = gr.Radio(["tsne", "pca"], value="tsne", label="Similarity map method")
                n = gr.Slider(50, 1000, value=300, step=50, label="Number of images")
                species = gr.Dropdown(EX.species, multiselect=True, label="Only these species (empty = random sample)")
                seed = gr.Number(value=0, precision=0, label="Random seed")
                k = gr.Slider(3, 20, value=10, step=1, label="Similar images to retrieve")
                btn = gr.Button("Build grid", variant="primary")
                status = gr.Markdown()
                big = gr.Image(label="Selected", height=256, interactive=False)
                details = gr.Markdown()
            with gr.Column(scale=3):
                grid = gr.Gallery(label="Grid (click an image)", columns=17, height=640, allow_preview=False,
                                  object_fit="contain", show_label=True)
                sims = gr.Gallery(label="Most similar images (whole dataset)", columns=5, height=300, allow_preview=False)
        inputs = [n, species, seed, feature, arrangement, projection]
        btn.click(render, inputs, [grid, state, status, details, sims, big])
        demo.load(render, inputs, [grid, state, status, details, sims, big])
        grid.select(on_select, [state, feature, k], [grid, details, sims, big])
    with gr.Tab("Search by description (CLIP)"):
        gr.Markdown("Type a description, e.g. *a small yellow bird with black wings* or *a seabird flying over water*.")
        q = gr.Textbox(label="Description")
        kk = gr.Slider(4, 24, value=12, step=1, label="Results")
        res = gr.Gallery(columns=6, height=420, allow_preview=False)
        q.submit(text_search, [q, kk], res)
        gr.Button("Search").click(text_search, [q, kk], res)
    with gr.Tab("Insights"):
        gr.Markdown("Results of `python visual_analysis.py --report` (how well each feature groups the same species).")
        tab, figs = load_insights()
        gr.Dataframe(tab)
        gr.Gallery(figs, columns=2, height=600, label="Figures")

if __name__ == "__main__":
    demo.launch(share=args.share)
