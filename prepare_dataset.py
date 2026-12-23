"""STEP 1 - Prepare the dataset (CUB-200-2011).

Reads the dataset's text files, builds metadata.csv with a stable ID for every
image, and writes a small square thumbnail for each image into cache/thumbs/.

Usage:
    python prepare_dataset.py --data-dir data/CUB_200_2011 --cache-dir cache
"""
import argparse
from pathlib import Path

import pandas as pd
from PIL import Image, ImageOps
from tqdm import tqdm

THUMB_SIZE = 128


def read_cub(root: Path) -> pd.DataFrame:
    """Merge the CUB metadata text files into one table."""
    def rd(name, cols):
        return pd.read_csv(root / name, sep=r"\s+", header=None, names=cols)

    images = rd("images.txt", ["image_id", "rel_path"])
    labels = rd("image_class_labels.txt", ["image_id", "class_id"])
    classes = rd("classes.txt", ["class_id", "class_raw"])
    split = rd("train_test_split.txt", ["image_id", "is_train"])
    boxes = rd("bounding_boxes.txt", ["image_id", "bx", "by", "bw", "bh"])

    df = (images.merge(labels, on="image_id").merge(classes, on="class_id")
          .merge(split, on="image_id").merge(boxes, on="image_id"))
    df["species"] = df["class_raw"].str.split(".", n=1).str[1].str.replace("_", " ")
    # Last word of the name = broad bird group (Sparrow, Warbler, Gull ...)
    df["group"] = df["species"].str.split().str[-1]
    df["split"] = df["is_train"].map({1: "train", 0: "test"})
    df = df.drop(columns=["class_raw", "is_train"]).sort_values("image_id").reset_index(drop=True)
    return df


def load_square(path, bbox=None, size=224, crop_bbox=False) -> Image.Image:
    """Open an image and return a size x size RGB square (centre crop).
    If crop_bbox=True, first crop to the bird's bounding box (+10% margin)."""
    img = Image.open(path).convert("RGB")
    if crop_bbox and bbox is not None:
        x, y, w, h = bbox
        m = 0.1
        box = (max(0, x - m * w), max(0, y - m * h),
               min(img.width, x + w * (1 + m)), min(img.height, y + h * (1 + m)))
        img = img.crop(tuple(int(v) for v in box))
    return ImageOps.fit(img, (size, size), Image.BICUBIC)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/CUB_200_2011")
    ap.add_argument("--cache-dir", default="cache")
    ap.add_argument("--limit", type=int, default=0, help="only use first N images (for quick tests)")
    args = ap.parse_args()

    root, cache = Path(args.data_dir), Path(args.cache_dir)
    (cache / "thumbs").mkdir(parents=True, exist_ok=True)
    df = read_cub(root)
    if args.limit:
        df = df.head(args.limit).copy()

    thumbs, widths, heights = [], [], []
    for r in tqdm(df.itertuples(), total=len(df), desc="Thumbnails"):
        with Image.open(root / "images" / r.rel_path) as im:
            widths.append(im.width)
            heights.append(im.height)
            t = ImageOps.fit(im.convert("RGB"), (THUMB_SIZE, THUMB_SIZE), Image.BICUBIC)
        name = f"thumbs/{r.image_id:05d}.jpg"
        t.save(cache / name, quality=90)
        thumbs.append(name)
    df["thumb"], df["width"], df["height"] = thumbs, widths, heights
    df.to_csv(cache / "metadata.csv", index=False)
    print(f"Saved {len(df)} rows -> {cache/'metadata.csv'}  ({df.species.nunique()} species)")


if __name__ == "__main__":
    main()
