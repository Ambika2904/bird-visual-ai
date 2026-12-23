"""STEP 3 - Core analysis logic shared by the CLI, Gradio and Streamlit apps.

* Explorer      : loads cached metadata + features, finds similar items
* arrange()     : puts items on a grid (raster, random, zigzag, similarity)
* metrics       : do features group same-species birds? where do features disagree?

Similarity method: cosine similarity between L2-normalised vectors (= dot product).

CLI examples:
    python visual_analysis.py --report                       # all experiments -> results/
    python visual_analysis.py --query 1234 --feature clip    # neighbours of one image
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

ARRANGEMENTS = {
    "raster": "Original (raster) order",
    "random": "Random order",
    "zigzag": "Zigzag (snake) order",
    "similarity": "Similarity map (t-SNE/PCA → grid)",
    "similarity_snake": "Similarity chain (nearest-neighbour snake)",
}
FEATURE_LABELS = {"color": "Colour histogram", "hog": "HOG (edges/shape)", "clip": "CLIP (semantic)"}


def pretty(name):
    base = name.replace("_bbox", "")
    return FEATURE_LABELS.get(base, base) + (" · bird crop" if name.endswith("_bbox") else "")


class Explorer:
    def __init__(self, cache_dir="cache"):
        self.cache = Path(cache_dir)
        self.meta = pd.read_csv(self.cache / "metadata.csv")
        self.features = {}
        for p in sorted(self.cache.glob("features_*.npy")):
            X = np.load(p).astype(np.float32)
            if len(X) == len(self.meta):
                self.features[p.stem[len("features_"):]] = X
        if not self.features:
            raise FileNotFoundError("No features_*.npy in %s - run extract_features.py first" % cache_dir)
        self.species = sorted(self.meta.species.unique())
        self._thumbs = {}

    def thumb(self, i):
        if i not in self._thumbs:
            self._thumbs[i] = Image.open(self.cache / self.meta.thumb[i]).convert("RGB")
        return self._thumbs[i]

    def info(self, i):
        r = self.meta.iloc[i]
        return {"image_id": int(r.image_id), "species": r.species, "group": r.group, "split": r.split,
                "file": r.rel_path, "size": f"{r.width}x{r.height}"}

    def neighbours(self, feature, i, k=10):
        """Top-k most similar items to item i (excluding itself) + cosine scores."""
        X = self.features[feature]
        s = X @ X[i]
        s[i] = -np.inf
        idx = np.argpartition(-s, k)[:k]
        idx = idx[np.argsort(-s[idx])]
        return idx, s[idx]

    def text_search(self, text, k=12):
        """Describe a bird in words; CLIP finds the closest images."""
        if "clip" not in self.features:
            raise RuntimeError("CLIP features not found - run extract_features.py with clip")
        from extract_features import encode_text
        s = self.features["clip"] @ encode_text(text)
        idx = np.argsort(-s)[:k]
        return idx, s[idx]


# ---------------------------------------------------------------- arrangements
def project_2d(X, method="tsne", seed=0):
    n = len(X)
    if n < 10 or method == "pca":
        from sklearn.decomposition import PCA
        return PCA(2, random_state=seed).fit_transform(X)
    from sklearn.manifold import TSNE
    return TSNE(2, perplexity=min(30, max(5, (n - 1) // 3)), metric="cosine",
                init="pca", random_state=seed).fit_transform(X)


def _snake(grid):
    grid = grid.copy()
    grid[1::2] = grid[1::2, ::-1].copy()
    return grid


def arrange(chosen, X, method="raster", seed=0, cols=None, projection="tsne"):
    """Return an array of length rows*cols; entry = item index (or -1 = empty cell).
    chosen: indices into the full dataset; X: their feature vectors (same order)."""
    chosen = np.asarray(chosen)
    n = len(chosen)
    cols = cols or int(np.ceil(np.sqrt(n)))
    rows = int(np.ceil(n / cols))
    cells = rows * cols
    slots = np.full(cells, -1, dtype=int)
    rng = np.random.default_rng(seed)

    if method == "raster":
        slots[:n] = np.sort(chosen)
    elif method == "random":
        slots[:n] = rng.permutation(chosen)
    elif method == "zigzag":
        slots[:n] = np.sort(chosen)
        slots = _snake(slots.reshape(rows, cols)).ravel()
    elif method == "similarity_snake":
        S = X @ X.T
        cur, order, left = 0, [0], np.ones(n, bool)
        left[0] = False
        for _ in range(n - 1):
            s = np.where(left, S[cur], -np.inf)
            cur = int(np.argmax(s))
            left[cur] = False
            order.append(cur)
        slots[:n] = chosen[order]
        slots = _snake(slots.reshape(rows, cols)).ravel()
    elif method == "similarity":
        P = project_2d(X, projection, seed)
        P = (P - P.min(0)) / (np.ptp(P, 0) + 1e-9)
        gy, gx = np.divmod(np.arange(cells), cols)
        G = np.stack([(gx + .5) / cols, (gy + .5) / rows], 1)
        cost = ((P[:, None, :] - G[None, :, :]) ** 2).sum(-1)
        r, c = linear_sum_assignment(cost)       # each item gets its own cell, near its 2-D position
        slots[c] = chosen[r]
    else:
        raise ValueError(method)
    return slots


def build_view(ex, n=400, species=None, seed=0, feature="clip", method="raster", projection="tsne"):
    """Pick items (random sample, or all images of chosen species) and arrange them."""
    rng = np.random.default_rng(seed)
    pool = np.flatnonzero(ex.meta.species.isin(species)) if species else np.arange(len(ex.meta))
    n = min(int(n), len(pool))
    chosen = np.sort(rng.choice(pool, n, replace=False))
    cols = int(np.ceil(np.sqrt(n)))
    return arrange(chosen, ex.features[feature][chosen], method, seed, cols, projection), cols


# --------------------------------------------------------------------- metrics
def knn(X, k=10, chunk=1024):
    """Indices and cosine scores of the k nearest neighbours of every item (chunked)."""
    n = len(X)
    I, S = np.zeros((n, k), int), np.zeros((n, k), np.float32)
    for s in range(0, n, chunk):
        sim = X[s:s + chunk] @ X.T
        sim[np.arange(len(sim)), np.arange(s, s + len(sim))] = -np.inf
        idx = np.argpartition(-sim, k, axis=1)[:, :k]
        sc = np.take_along_axis(sim, idx, 1)
        o = np.argsort(-sc, 1)
        I[s:s + chunk], S[s:s + chunk] = np.take_along_axis(idx, o, 1), np.take_along_axis(sc, o, 1)
    return I, S


def purity(I, labels):
    """Per-item fraction of its neighbours that share its label."""
    return (labels[I] == labels[:, None]).mean(1)


def overlap(I1, I2):
    """Average fraction of shared neighbours between two feature types."""
    return float((I1[:, :, None] == I2[:, None, :]).any(2).mean())


def confused_pairs(I, labels, names, top=20):
    a = np.repeat(labels, I.shape[1])
    b = labels[I].ravel()
    m = a != b
    lo, hi = np.minimum(a[m], b[m]), np.maximum(a[m], b[m])
    key, cnt = np.unique(lo.astype(np.int64) * 100000 + hi, return_counts=True)
    o = np.argsort(-cnt)[:top]
    return pd.DataFrame({"species_A": [names[key[j] // 100000] for j in o],
                         "species_B": [names[key[j] % 100000] for j in o], "neighbour_links": cnt[o]})


def run_report(ex, k=10, out="results", seed=0):
    import grid_generator as gg
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    meta = ex.meta
    sp_codes, sp_names = pd.factorize(meta.species)
    gr_codes, _ = pd.factorize(meta.group)
    sp_codes, gr_codes = np.asarray(sp_codes), np.asarray(gr_codes)
    base = float(((meta.species.value_counts() / len(meta)) ** 2).sum())
    knns, rows = {}, []
    for f, X in ex.features.items():
        I, S = knn(X, k)
        knns[f] = (I, S)
        p = purity(I, sp_codes)
        rows.append({"feature": pretty(f), "key": f, f"same_species@{k}": p.mean(),
                     f"same_group@{k}": purity(I, gr_codes).mean(), "random_baseline_species": base,
                     "mean_neighbour_cosine": S.mean()})
        pd.DataFrame({"species": meta.species, "purity": p}).groupby("species").purity.mean() \
            .sort_values().to_csv(out / f"species_purity_{f}.csv")
        confused_pairs(I, sp_codes, list(sp_names)).to_csv(out / f"confused_pairs_{f}.csv", index=False)
        odd = np.argsort(S.mean(1))[:36]                      # most isolated items = outliers
        gg.make_grid(ex, odd, 9, 110).save(out / "figures" / f"outliers_{f}.png")
    pd.DataFrame(rows).to_csv(out / "purity_summary.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string(index=False))

    keys = list(knns)
    ov = pd.DataFrame([[1.0 if a == b else overlap(knns[a][0], knns[b][0]) for b in keys] for a in keys],
                      index=[pretty(x) for x in keys], columns=[pretty(x) for x in keys])
    ov.to_csv(out / "neighbour_overlap.csv")
    print("\nNeighbour-set overlap between features:\n", ov.round(3))

    rng = np.random.default_rng(seed)
    for q in rng.choice(len(meta), 5, replace=False):
        gg.retrieval_comparison(ex, int(q), keys, 9).save(out / "figures" / f"same_query_{q}.png")
    f0 = "clip" if "clip" in ex.features else keys[0]
    for f in keys:
        gg.arrangement_figure(ex, f, 400, seed).save(out / "figures" / f"arrangements_{f}.png")
    print("Figures and CSVs saved in", out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--report", action="store_true")
    ap.add_argument("--query", type=int, help="row index of an image")
    ap.add_argument("--feature", default="clip")
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--text", help="describe a bird (needs CLIP)")
    a = ap.parse_args()
    ex = Explorer(a.cache_dir)
    if a.report:
        run_report(ex, a.k)
    if a.query is not None:
        import grid_generator as gg
        idx, s = ex.neighbours(a.feature, a.query, a.k)
        print("Query:", ex.info(a.query))
        for j, sc in zip(idx, s):
            print(f"  {sc:.3f}  {ex.meta.species[j]}  (row {j})")
        Path("results").mkdir(exist_ok=True)
        gg.query_figure(ex, a.query, idx, s).save("results/query.png")
        print("saved results/query.png")
    if a.text:
        idx, s = ex.text_search(a.text, a.k)
        for j, sc in zip(idx, s):
            print(f"  {sc:.3f}  {ex.meta.species[j]}  (row {j})")


if __name__ == "__main__":
    main()
