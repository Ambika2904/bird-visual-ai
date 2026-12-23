# Visual Data Exploration Report – Bird Visual Intelligence Studio
**Name / Roll no:** … **GitHub:** … **Video:** YOUTUBE_URL

> Target: 3–5 pages excluding references. Replace every […] with your own results. Include screenshots.

## 1. Introduction and motivation
What are you exploring and why birds? (e.g. fine-grained visual categories; many species look alike; question: *do colour, shape and semantic features agree on which birds look alike?*)

## 2. Dataset description
CUB-200-2011, 11,788 images, 200 species, source link, licence (non-commercial research, not redistributed). Attributes: species, group (last word of name), train/test split, bounding box, image size. Preprocessing: thumbnails 128×128 centre crop, bird-only crops, stable IDs, float16 cached features. Number of items used: […].

## 3. Visualisation and methods
- Visual representation (thumbnails)
- Features: colour histogram (HSV 8×8×8), HOG (128×128 gray, 32 px cells), CLIP ViT-B/32; why each
- Similarity: cosine similarity on L2-normalised vectors
- Arrangements: raster, random, zigzag, similarity map (t-SNE → Hungarian assignment to grid cells), similarity chain
- Evaluation: neighbour purity@10 (same species / same group) vs random baseline […]; neighbour overlap; confused pairs; outliers

## 4. Experiments
| Experiment | What changed | Why | Result (numbers) |
|---|---|---|---|
| A. Arrangement comparison | raster / random / zigzag / similarity | … | […] |
| B. Feature comparison | colour vs HOG vs CLIP | … | purity […] / […] / […] |
| C. Background test | full image vs bird crop (`_bbox`) | … | […] |
| D. t-SNE vs PCA map | … | … | […] |
Insert: arrangements figure, purity table, same-query comparison figure.

## 5. Observations and discoveries
Patterns, clusters, anomalies (with screenshots and species names): […]

## 6. The four mandatory questions
1. **What did you discover?** […]
2. **What changed when you visualised the data differently?** (compare ≥2 arrangements/features: neighbour overlap = […], example query […]) […]
3. **What surprised you?** […]
4. **What did you learn?** […]

## 7. Learning, limitations and next steps
Limitations to consider: CUB photos have varied backgrounds; HOG on small images is weak; t-SNE distorts distances; the "group" label is just the last word of the name; CLIP was not trained specifically for birds; only 1 random seed. Next steps: fine-tuned bird model, UMAP, audio (Xeno-canto) …

## 8. AI and collaboration disclosure
| Tool | How it was used | What was checked or modified |
|---|---|---|
| Claude (Anthropic) | Generated starter code, notebook and documentation templates | I ran everything on real data, read the code, verified outputs by looking at the images, and … |

Collaborators: … Nature of collaboration: … My individual contribution: …

## References
Wah et al. (2011) CUB-200-2011, Caltech CNS-TR-2011-001 · Radford et al. (2021) *Learning Transferable Visual Models From Natural Language Supervision* (CLIP) · Dalal & Triggs (2005) *Histograms of Oriented Gradients for Human Detection* · van der Maaten & Hinton (2008) *Visualizing Data using t-SNE* · Kuhn (1955) / SciPy `linear_sum_assignment`.
