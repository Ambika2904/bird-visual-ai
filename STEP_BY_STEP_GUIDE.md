# STEP-BY-STEP GUIDE (for beginners) – Visual Intelligence Studio

Total time: about 1–2 days of work. Follow the parts in order. Tick each box.

---
## PART 0 – Get the dataset approved (10 minutes)
CUB-200-2011 is **not** on the professor's suggested list, so ask first.
- [ ] Email Prof. Lakshmanan Nataraj (official email):

> Subject: Visual AI Mini Project – dataset confirmation
> Dear Professor, I plan to use the Caltech-UCSD Birds-200-2011 (CUB-200-2011) dataset (11,788 bird photos, 200 species, https://data.caltech.edu/records/65de6-vp158) for the Visual Intelligence Studio project. It is free for non-commercial research/education and I will not redistribute the images. Please confirm that this is acceptable. Thank you, YOUR NAME, ROLL NO.

*While waiting, continue. If he says no, swap to a suggested dataset (e.g. Oxford Flowers 102); only `prepare_dataset.py` is CUB-specific.*

## PART 1 – Make accounts (15 minutes)
- [ ] Google account (for Colab and YouTube) – you probably have one
- [ ] GitHub account: https://github.com → Sign up

## PART 2 – Create your GitHub repository (no command line needed)
1. [ ] On github.com click the **+** (top right) → **New repository**
2. [ ] Name: `bird-visual-intelligence-studio` · set **Public** · tick **Add a README file** · click **Create repository**
3. [ ] Unzip `bird_explorer.zip` (the project I gave you) on your computer
4. [ ] In your repo click **Add file → Upload files**. Drag **the files inside the folder** (not the folder itself): all `.py` files, `requirements.txt`, `run_in_colab.ipynb`, `README.md`, `.gitignore`, and the guide files. Click **Commit changes**.
   - GitHub's website limits files to 25 MB. Our feature files are about 12 MB each, so they fit (Part 6 uploads them).
   - Do **not** upload the `data/` images or `cache/thumbs/` (dataset licence).

## PART 3 – Run everything in Google Colab (free GPU)
1. [ ] Go to https://colab.research.google.com → **File → Upload notebook** → choose `run_in_colab.ipynb`
2. [ ] **Runtime → Change runtime type → T4 GPU → Save**
3. [ ] Left sidebar 📁 **Files** icon → upload `bird_explorer.zip` (drag it in)
4. [ ] Run the notebook cells **top to bottom** (▶ button). Use **Option B** (zip) in Step 1 and skip Option A. Wait for each cell to finish (a green tick / no spinner).
5. [ ] If the dataset download cell fails: open https://data.caltech.edu/records/65de6-vp158 in your browser, download `CUB_200_2011.tgz` (~1.1 GB), upload it into Colab's `data/` folder, and run only the `tar` line.
6. [ ] At Step 7 your browser downloads **`bird_outputs.zip`**. Keep it safe.
7. [ ] If Colab says "disconnected", reconnect and re-run from Step 2 (downloaded data resets).

**Common errors:** `No such file data/CUB_200_2011` → the tar step didn't finish. `CUDA out of memory` → Runtime → Restart, rerun the failing cell with `--batch-size 16`.

## PART 4 – Run the project on your own computer (for screenshots + video)
1. [ ] Install **Python 3.10 or newer** from https://python.org (Windows: tick *"Add Python to PATH"*)
2. [ ] Unzip `bird_explorer.zip` into a folder, e.g. `Desktop/bird_explorer`. Unzip **`bird_outputs.zip` into the same folder** (merge/overwrite) so that `cache/` and `results/` exist.
3. [ ] Open a terminal in that folder (Windows: open the folder, type `cmd` in the address bar, Enter. Mac: right-click folder → New Terminal at Folder).
4. [ ] Create the environment and install:
```
python -m venv venv
venv\Scripts\activate          (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```
5. [ ] **Native Python check:** `python visual_analysis.py --query 100 --feature clip` → prints similar birds.
6. [ ] **Gradio:** `python app_gradio.py` → open http://127.0.0.1:7860. Stop with Ctrl+C.
7. [ ] **Streamlit:** `streamlit run app_streamlit.py` → opens in the browser.
(The apps only need `cache/`, not the 1 GB dataset. CLIP text search needs `torch`/`transformers`; it downloads a ~600 MB model the first time.)

## PART 5 – Explore and take screenshots (YOUR findings!)
This is where the marks are (15 marks for the report). Open the apps and **look at the birds**. Save screenshots of:
- [ ] 1. Gradio: Similarity map arrangement with **CLIP** (300 images)
- [ ] 2. Same images with **Colour** features – how do they differ?
- [ ] 3. Raster, Random, Zigzag, Similarity (the figure `results/figures/arrangements_clip.png` already has all four)
- [ ] 4. A selected bird with its highlighted neighbours (gold/green borders)
- [ ] 5. Species filter: choose e.g. *Song Sparrow, Fox Sparrow, Chipping Sparrow* + warblers – do they mix?
- [ ] 6. Text search, e.g. "a red bird", "a seabird", "a bird on a branch"
- [ ] 7. `results/figures/same_query_*.png` (same bird, different features)
- [ ] 8. `results/figures/outliers_*.png` (anomalies) and the purity table
- [ ] 9. Streamlit app screenshot

Open and read these result files (Excel is fine): `results/purity_summary.csv`, `neighbour_overlap.csv`, `confused_pairs_clip.csv`, `confused_pairs_color.csv`, `species_purity_clip.csv`.

Questions to investigate (these become your report answers – use what you **actually see**):
- Which feature groups same-species birds best? How far above random baseline?
- Are the top confused pairs genuinely look-alike species (e.g. gulls, sparrows, warblers)?
- Does colour find birds on similar **backgrounds** (sky, water, grass) rather than similar birds? Compare `color` vs `color_bbox` (bird crop).
- Does the raster (original) order already reveal structure? (CUB files are sorted by species.)
- What are the outliers – unusual pose, tiny bird, odd lighting, mislabelled?
- Which species are easiest/hardest (`species_purity_*.csv` sorted)?

## PART 6 – Finish the GitHub repo
1. [ ] On github.com, open your repo → **Add file → Upload files**: drag
   - `cache/metadata.csv` and `cache/features_*.npy` (into folder `cache/`: type `cache/` in the file-name box when creating, or drag the folder with these files only – **not thumbs/**)
   - `results/` folder with figures + csv (small)
   - your screenshots (folder `screenshots/`)
   - your final report as `REPORT.pdf`
2. [ ] Edit `README.md` (pencil icon): put your name, the YouTube link, screenshots (`![x](screenshots/name.png)`), key findings, AI disclosure, collaboration disclosure. Commit.
3. [ ] Open the repo link in a private/incognito window – check it works. **Submit the repo URL.**

*(If a file is >25 MB the website refuses it. Then install GitHub Desktop (desktop.github.com), clone the repo, copy files in, Commit → Push.)*

## PART 7 – Write the report (3–5 pages) → use `REPORT_TEMPLATE.md`
- [ ] Paste into Word/Google Docs, fill in with **your** numbers and screenshots, export as PDF.
- [ ] Answer the **4 mandatory questions** with specific examples.
- [ ] Add the YouTube link, AI disclosure, collaboration disclosure.
- [ ] Do not copy an AI interpretation as fact. Look at the images and check each claim.

## PART 8 – Record the 3-minute video → `VIDEO_SCRIPT.md`
- [ ] Record screen + voice: Windows **Win+G** (Game Bar), Mac **Shift+Cmd+5**, or OBS/Zoom.
- [ ] Upload at https://studio.youtube.com → Create → Upload video → **Unlisted** → copy the link.
- [ ] Put the link in README **and** report.

## FINAL CHECKLIST (maps to the rubric)
- [ ] Dataset documented, metadata, licence/attribution (10)
- [ ] Features + documented similarity (15)
- [ ] 3+ arrangements, interaction, experiments (15)
- [ ] Native Python runs in a venv (10)
- [ ] Gradio works (10) · Streamlit works (10)
- [ ] Clear design (10)
- [ ] Report with 4 questions (15)
- [ ] GitHub + README + video (5)
- [ ] Bonus: >10,000 items ✔ (11,788), text search ✔, bird-crop experiment ✔
- [ ] Individual work: if you worked with others, say so; add your own twist (e.g. your own species selection or an extra experiment)
