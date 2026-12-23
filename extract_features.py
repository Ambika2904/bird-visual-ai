"""STEP 2 - Extract feature vectors (run once, results are cached in cache/).

Three representations, each L2-normalised so cosine similarity = dot product:
  color : HSV colour histogram (8x8x8 bins, Hellinger/sqrt-normalised)  -> 512-d
  hog   : Histogram of Oriented Gradients on 128x128 grayscale          -> 324-d
  clip  : OpenAI CLIP ViT-B/32 image embedding                          -> 512-d

Usage:
    python extract_features.py --data-dir data/CUB_200_2011
    python extract_features.py --data-dir data/CUB_200_2011 --crop-bbox   # bird-only crops (suffix _bbox)
    python extract_features.py --features color hog                      # skip CLIP (no GPU / quick test)
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from skimage.feature import hog
from tqdm import tqdm

from prepare_dataset import load_square

CLIP_NAME = "openai/clip-vit-base-patch32"
_clip = {}


def l2(x):
    x = np.asarray(x, dtype=np.float32)
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


def color_hist(img):
    hsv = np.asarray(img.convert("HSV").resize((64, 64))).reshape(-1, 3)
    h = np.histogramdd(hsv, bins=(8, 8, 8), range=((0, 256),) * 3)[0].ravel()
    return l2(np.sqrt(h / h.sum()))          # sqrt = Hellinger kernel, works well with cosine


def hog_feat(img):
    g = np.asarray(img.convert("L").resize((128, 128)), dtype=np.float32) / 255.0
    return l2(hog(g, orientations=9, pixels_per_cell=(32, 32), cells_per_block=(2, 2)))


def load_clip():
    if not _clip:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        dev = "cuda" if torch.cuda.is_available() else "cpu"
        _clip.update(dev=dev, proc=CLIPProcessor.from_pretrained(CLIP_NAME),
                     model=CLIPModel.from_pretrained(CLIP_NAME).to(dev).eval())
    return _clip


def _tensor(out):
    return out if hasattr(out, "shape") else out.pooler_output


def clip_images(imgs):
    import torch
    c = load_clip()
    with torch.no_grad():
        inp = c["proc"](images=imgs, return_tensors="pt").to(c["dev"])
        return l2(_tensor(c["model"].get_image_features(**inp)).cpu().numpy())


def encode_text(text):
    """CLIP text embedding (used for 'search by description')."""
    import torch
    c = load_clip()
    with torch.no_grad():
        inp = c["proc"](text=[text], return_tensors="pt", padding=True).to(c["dev"])
        return l2(_tensor(c["model"].get_text_features(**inp)).cpu().numpy())[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/CUB_200_2011")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--features", nargs="+", default=["color", "hog", "clip"], choices=["color", "hog", "clip"])
    ap.add_argument("--crop-bbox", action="store_true", help="crop to bird bounding box first")
    ap.add_argument("--batch-size", type=int, default=64)
    args = ap.parse_args()

    cache, root = Path(args.cache_dir), Path(args.data_dir)
    meta = pd.read_csv(cache / "metadata.csv")
    suffix = "_bbox" if args.crop_bbox else ""
    rows = list(meta.itertuples())

    def load(r):
        return load_square(root / "images" / r.rel_path, (r.bx, r.by, r.bw, r.bh), 224, args.crop_bbox)

    out = {f: [] for f in args.features}
    with ThreadPoolExecutor(4) as ex:
        for s in tqdm(range(0, len(rows), args.batch_size), desc="Extracting"):
            imgs = list(ex.map(load, rows[s:s + args.batch_size]))
            if "color" in out:
                out["color"] += [color_hist(i) for i in imgs]
            if "hog" in out:
                out["hog"] += [hog_feat(i) for i in imgs]
            if "clip" in out:
                out["clip"] += list(clip_images(imgs))
    for f, v in out.items():
        path = cache / f"features_{f}{suffix}.npy"
        np.save(path, np.asarray(v, dtype=np.float16))     # float16 keeps files small
        print("saved", path, np.asarray(v).shape)


if __name__ == "__main__":
    main()
