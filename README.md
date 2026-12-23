# 🐦 Bird Visual Intelligence Studio

**Course:** Visual AI – Visual Intelligence Studio Mini Project (Dec 2026)
**Student:** YOUR NAME · ROLL NO · EMAIL
**Project video (3 min):** YOUR_YOUTUBE_URL
**Report:** [Visual Data Exploration Report](REPORT.pdf) *(upload your report to the repo and keep this name, or change the link)*

An interactive explorer for the **CUB-200-2011** bird photo collection (11,788 images, 200 species). Every image becomes a small
thumbnail in a grid. Three kinds of features (colour, shape, CLIP semantics) decide *which birds look alike*, and the grid can be
rearranged by original order, random order, zigzag order or **similarity**. Click an image to inspect it and see its most similar
images highlighted.

> 📸 Add 3–4 screenshots/GIFs here, e.g. `![similarity grid](results/figures/arrangements_clip.png)`

## Dataset
| | |
|---|---|
| Name | Caltech-UCSD Birds-200-2011 (CUB-200-2011) |
| Source | https://data.caltech.edu/records/65de6-vp158 |
| Version / subset | Full dataset: 11,788 images, 200 species (train/test split metadata kept) |
| Licence / terms | Free for **non-commercial research and education**. Images come from Flickr and belong to their authors. **The images are NOT included in this repo** – download them yourself (below). |
| Citation | Wah, C., Branson, S., Welinder, P., Perona, P., Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset.* Caltech Technical Report CNS-TR-2011-001. |

Preprocessing: stable `image_id` (from the dataset), species name cleaned from the class folder, a broad **group** taken from the last
word of the species (Sparrow, Warbler, Gull…), centre-cropped 128×128 thumbnails, optional bird-only crops from the provided bounding boxes.

## Setup (Python 3.10+)
```bash
python -m venv venv
# Windows:  venv\Scripts\activate        Mac/Linux:  source venv/bin/activate
pip install -r requirements.txt
```
Download the data:
```bash
mkdir -p data && cd data
curl -L -o CUB_200_2011.tgz "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
tar -xzf CUB_200_2011.tgz && cd ..
```
(If the link has changed, download `CUB_200_2011.tgz` from the source page above and extract it into `data/` so that `data/CUB_200_2011/images/` exists.)

## 1) Native Python implementation
```bash
python run_pipeline.py --data-dir data/CUB_200_2011        # runs everything (CLIP is faster with a GPU / Google Colab)
python run_pipeline.py --data-dir data/CUB_200_2011 --no-clip   # quick version without CLIP
```
Or step by step:
```bash
python prepare_dataset.py   --data-dir data/CUB_200_2011      # metadata.csv + thumbnails
python extract_features.py  --data-dir data/CUB_200_2011      # features_color/hog/clip.npy (cached)
python extract_features.py  --data-dir data/CUB_200_2011 --crop-bbox   # same, on bird-only crops
python visual_analysis.py --report                            # purity tables, overlap, confused pairs, figures -> results/
python visual_analysis.py --query 1234 --feature clip --k 10  # select an image, list + save its neighbours
python visual_analysis.py --text "a small yellow bird"        # CLIP text search
python grid_generator.py --feature clip --arrangement all --n 400 --out results/grids
```
No GPU? Use `run_in_colab.ipynb` for feature extraction, download `bird_outputs.zip`, unzip it in the project folder (it recreates `cache/` and `results/`).

## 2) Gradio app
```bash
python app_gradio.py          # open http://127.0.0.1:7860
```
## 3) Streamlit app
```bash
streamlit run app_streamlit.py
```
Both apps load the **cached** `cache/metadata.csv`, `cache/features_*.npy` and thumbnails, and share the same logic (`visual_analysis.py`, `grid_generator.py`).
Features: choose feature type · choose arrangement · choose number of images or specific species · click an image → details, top-k similar images
(whole dataset), highlighted in the grid · CLIP text search · Insights tab with the report figures.

## Method
| Step | What we did |
|---|---|
| Visual representation | 128×128 centre-cropped thumbnail of each photo |
| Features | **Colour**: HSV histogram 8×8×8 (512-d, sqrt-normalised) · **HOG**: 128×128 grayscale, 9 orientations, 32 px cells (324-d) · **CLIP**: ViT-B/32 image embedding (512-d) · each also computed on **bird-only crops** (`*_bbox`) |
| Similarity | **Cosine similarity** of L2-normalised vectors (= dot product). Nearest neighbours via exhaustive search |
| Arrangements | **Raster** (dataset order, which is sorted by species) · **Random** · **Zigzag** · **Similarity map**: t-SNE (or PCA) to 2-D, then the Hungarian algorithm assigns each image to one grid cell closest to its 2-D position · **Similarity chain**: greedy nearest-neighbour snake |
| Evaluation | *Neighbour purity*: fraction of an image's 10 nearest neighbours with the same species/group; neighbour-set overlap between features; most confused species pairs; outliers (lowest mean neighbour similarity) |
| Cached files | `cache/metadata.csv`, `cache/features_{color,hog,clip}[_bbox].npy` (float16), `cache/thumbs/` |

## Key findings
*(Fill in after running – 3–5 bullet points with one screenshot each. See the report for details.)*

## Files
```
prepare_dataset.py  extract_features.py  visual_analysis.py  grid_generator.py
app_gradio.py  app_streamlit.py  run_pipeline.py  run_in_colab.ipynb
requirements.txt  README.md  cache/ (features+metadata)  results/ (tables+figures)
```

## AI use disclosure
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Generated the initial project code, Colab notebook and documentation templates; suggested the dataset and methods | *(Edit this: e.g. "I ran every script on the real CUB data, read the code, checked outputs by viewing grids/neighbours manually, changed ___")* |
| *(add others)* | | |

All findings in the report were obtained by running the code on the real dataset and inspecting the images myself.

## Collaboration disclosure
Collaborators: [Name(s) and discipline(s) or "None"]
Nature of collaboration: [...]
My individual contribution: [...]
