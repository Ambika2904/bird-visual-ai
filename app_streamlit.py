"""Streamlit app.   Launch:  streamlit run app_streamlit.py"""
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from grid_generator import cell_at, make_grid
from visual_analysis import ARRANGEMENTS, Explorer, build_view, pretty

try:
    from streamlit_image_coordinates import streamlit_image_coordinates
except ImportError:
    streamlit_image_coordinates = None

st.set_page_config(page_title="Bird Visual Intelligence Studio", page_icon="🐦", layout="wide")


@st.cache_resource
def get_explorer():
    return Explorer("cache")


@st.cache_data(show_spinner="Arranging images…")
def get_view(n, species, seed, feature, method, projection):
    slots, cols = build_view(get_explorer(), n, list(species) or None, seed, feature, method, projection)
    return tuple(int(s) for s in slots), cols


ex = get_explorer()
CELL = 80
st.title("🐦 Bird Visual Intelligence Studio")
st.caption("CUB-200-2011 bird photos · arrange by similarity, click an image, and explore what looks alike.")

with st.sidebar:
    st.header("Controls")
    feats = {pretty(k): k for k in ex.features}
    names = list(feats)
    feature = feats[st.selectbox("Feature type", names, index=names.index(pretty("clip")) if "clip" in ex.features else 0)]
    method = st.selectbox("Arrangement", list(ARRANGEMENTS), index=3, format_func=ARRANGEMENTS.get)
    projection = st.radio("Similarity map method", ["tsne", "pca"], horizontal=True)
    n = st.slider("Number of images", 50, 1000, 300, 50)
    species = st.multiselect("Only these species (empty = random sample)", ex.species)
    seed = st.number_input("Random seed", value=0, step=1)
    k = st.slider("Similar images to retrieve", 3, 20, 10)
    numbers = st.checkbox("Show cell numbers", value=False)

tab1, tab2, tab3 = st.tabs(["Explore", "Search by description (CLIP)", "Insights"])

with tab1:
    slots, cols = get_view(n, tuple(species), int(seed), feature, method, projection)
    sig = (n, tuple(species), int(seed), feature, method, projection)
    if st.session_state.get("sig") != sig:
        st.session_state.update(sig=sig, sel=None)
    sel = st.session_state.get("sel")
    related = ex.neighbours(feature, sel, k)[0].tolist() if sel is not None else []
    img = make_grid(ex, slots, cols, CELL, sel, related, numbers)

    left, right = st.columns([3, 2])
    with left:
        st.write(f"**{sum(s >= 0 for s in slots)} images** · {ARRANGEMENTS[method]} · {pretty(feature)}")
        if streamlit_image_coordinates:
            click = streamlit_image_coordinates(img, width=min(img.width, 900), key="grid")
            if click and click != st.session_state.get("last_click"):
                st.session_state.last_click = click
                pos = cell_at(click["x"] * img.width / click["width"], click["y"] * img.height / click["height"], cols, CELL)
                if 0 <= pos < len(slots) and slots[pos] >= 0:
                    st.session_state.sel = slots[pos]
                    st.rerun()
        else:
            st.image(img)
            pos = st.number_input("Cell number to select (turn on 'Show cell numbers')", 0, len(slots) - 1, 0)
            if st.button("Select") and slots[pos] >= 0:
                st.session_state.sel = slots[pos]
                st.rerun()
        st.caption("Gold border = selected · green borders = most similar images · faded = others")
    with right:
        if sel is None:
            st.info("Click an image in the grid to inspect it and see similar images.")
        else:
            info = ex.info(sel)
            idx, sims = ex.neighbours(feature, sel, k)
            same = int((ex.meta.species.values[idx] == info["species"]).sum())
            st.image(ex.thumb(sel).resize((220, 220)))
            st.subheader(info["species"])
            st.write(f"**Group:** {info['group']} · **Image ID:** {info['image_id']} · **Split:** {info['split']}  \n"
                     f"**File:** `{info['file']}` · **Size:** {info['size']}")
            st.metric(f"Same species among top {k} ({pretty(feature)})", f"{same}/{k}")
    if sel is not None:
        st.subheader("Most similar images (whole dataset)")
        c = st.columns(5)
        for j, (i, s) in enumerate(zip(idx, sims)):
            c[j % 5].image(ex.thumb(i), caption=f"{ex.meta.species[i]} · {s:.2f}", use_container_width=True)

with tab2:
    q = st.text_input("Describe a bird", placeholder="a small yellow bird with black wings")
    if q:
        try:
            idx, s = ex.text_search(q, 12)
            c = st.columns(6)
            for j, (i, sc) in enumerate(zip(idx, s)):
                c[j % 6].image(ex.thumb(i), caption=f"{ex.meta.species[i]} · {sc:.2f}", use_container_width=True)
        except Exception as e:
            st.error(str(e))

with tab3:
    r = Path("results")
    if (r / "purity_summary.csv").exists():
        st.dataframe(pd.read_csv(r / "purity_summary.csv").round(3))
        for p in sorted((r / "figures").glob("*.png")):
            st.image(str(p), caption=p.stem)
    else:
        st.info("Run `python visual_analysis.py --report` to generate insights.")
