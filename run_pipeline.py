"""Native Python entry point - runs every step in order.

    python run_pipeline.py --data-dir data/CUB_200_2011            # full run (needs CLIP; GPU recommended)
    python run_pipeline.py --data-dir data/CUB_200_2011 --no-clip  # quick run without CLIP
"""
import argparse
import subprocess
import sys

ap = argparse.ArgumentParser()
ap.add_argument("--data-dir", default="data/CUB_200_2011")
ap.add_argument("--no-clip", action="store_true")
ap.add_argument("--skip-bbox", action="store_true", help="skip the bird-crop experiment")
a = ap.parse_args()
feats = ["color", "hog"] if a.no_clip else ["color", "hog", "clip"]


def run(*cmd):
    print("\n$", " ".join(cmd))
    subprocess.run([sys.executable, *cmd], check=True)


run("prepare_dataset.py", "--data-dir", a.data_dir)
run("extract_features.py", "--data-dir", a.data_dir, "--features", *feats)
if not a.skip_bbox:
    run("extract_features.py", "--data-dir", a.data_dir, "--features", *feats, "--crop-bbox")
run("visual_analysis.py", "--report")
run("grid_generator.py", "--feature", feats[-1], "--arrangement", "all", "--n", "400")
print("\nDone. Look in cache/ and results/. Next: python app_gradio.py  or  streamlit run app_streamlit.py")
