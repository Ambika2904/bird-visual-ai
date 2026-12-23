# 3-minute video script (≈ 450 words spoken; screen-record + voice)

| Time | Show on screen | Say (adapt to your results) |
|---|---|---|
| 0:00–0:20 | Title slide or README top | "Hi, I'm NAME. My project explores the CUB-200-2011 bird dataset: 11,788 photos of 200 species. My question: do colour, shape and CLIP features agree on which birds look alike?" |
| 0:20–0:45 | Dataset folder / metadata.csv / thumbnails | "Each image gets a stable ID, species, group, split, and a 128-pixel thumbnail. I extract three features: colour histogram, HOG and CLIP, cached as .npy files, and compare them with cosine similarity." |
| 0:45–1:15 | Terminal: `python visual_analysis.py --query 100 --feature clip` and the results figure | "The native Python version works from the command line: pick an image, list its nearest neighbours." |
| 1:15–2:00 | Gradio app: switch Raster → Random → Zigzag → Similarity; click a bird; show highlights | "Raster order follows the dataset, which is sorted by species. Random mixes everything. In the similarity map, similar birds form neighbourhoods. When I click this bird, its most similar images get green borders; X of 10 are the same species." |
| 2:00–2:25 | Switch feature Colour ↔ CLIP; show `same_query` figure | "Colour finds [what you really saw]; CLIP finds [what you really saw]. Neighbour overlap is only [number]." |
| 2:25–2:45 | Streamlit app quickly + CLIP text search | "The Streamlit app has the same functions, plus text search: 'a red bird' returns …" |
| 2:45–3:00 | Purity table / key discovery | "Key finding: [your finding]. Limitations: [one]. Code and report are on GitHub – link in the description. Thanks!" |

Tips: rehearse once; keep the mouse slow; zoom the browser to 125%; show your face or name once; YouTube → Unlisted.
