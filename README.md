
# Bird Visual Intelligence Studio

A computer vision mini-project exploring bird-image similarity, visual features, and image retrieval using the CUB-200-2011 dataset.

## Project Overview

This project compares different approaches to representing and retrieving bird images. It explores colour histograms, Histogram of Oriented Gradients (HOG), and CLIP image embeddings, with experiments on original images and bird-focused bounding-box crops.

## Features

- Compare visual similarity using colour, HOG, and CLIP features.
- Explore nearest-neighbour results and potentially confusing bird pairs.
- Analyse species purity and neighbour overlap.
- Generate visual grids and experiment summaries.
- Explore the project through Gradio and Streamlit interfaces.

## Repository Structure

- `app_gradio.py` — Gradio application.
- `app_streamlit.py` — Streamlit application.
- `extract_features.py` — feature extraction utilities.
- `prepare_dataset.py` — dataset preparation.
- `grid_generator.py` — visual grid generation.
- `visual_analysis.py` — analysis and experiment utilities.
- `run_pipeline.py` — pipeline entry point.
- `run_in_colab.ipynb` — notebook workflow.
- `requirements.txt` — Python dependencies.
- `results/` — selected experiment results and visualisations.
- `data/` — local dataset location; dataset files are not included in this repository.

## Dataset

This project is designed to use the **Caltech-UCSD Birds-200-2011 (CUB-200-2011)** dataset, a collection of bird images with species annotations and bounding-box information.

Dataset source: [CUB-200-2011 project page](https://www.vision.caltech.edu/datasets/cub_200_2011/)

Download the dataset from its official source and follow its terms of use. The dataset itself is not redistributed in this repository.

## Installation

Python 3.10 or a compatible version is recommended. Use a virtual environment.

```bash
git clone https://github.com/Ambika2904/bird-visual-ai.git
cd bird-visual-ai

python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Running the Applications

Start the Gradio interface:

```bash
python app_gradio.py
```

Start the Streamlit interface in a separate terminal:

```bash
streamlit run app_streamlit.py
```

Follow the local URL printed in the terminal to open each interface.

**Note:** The applications may require the dataset and generated feature files to be prepared first. Follow the project scripts and instructions, and verify the exact workflow before running.

## Experiments and Evaluation

The project includes experiments involving:

- Colour histogram similarity.
- HOG-based image representation.
- CLIP image embeddings.
- Original-image versus bounding-box-crop comparisons.
- Nearest-neighbour overlap and species-purity analysis.

Results depend on dataset preparation, feature extraction settings, and evaluation choices. Quantitative findings should be interpreted alongside the experiment configuration and limitations.

## Reproducibility

- Install the dependencies listed in `requirements.txt`.
- Obtain the dataset from its official source.
- Follow the preparation and feature-extraction workflow in the repository.
- Run the analysis and application scripts using the same environment.

## Limitations

- Visual similarity does not always correspond to biological similarity.
- Backgrounds, image quality, pose, and cropping may affect retrieval.
- Fine-grained bird species can be difficult to distinguish.
- Results depend on the dataset, model, preprocessing, and evaluation method.
- The applications should be tested with a clean environment before deployment.

## Report and Demonstration

**Project report:** To be added after the experiments and findings have been verified.

**Project showcase video:** To be added after the demonstration is recorded and uploaded.

## Acknowledgements

The project uses the CUB-200-2011 dataset. Please cite and acknowledge the dataset according to the official dataset documentation and applicable terms.

## Author

Ambika Tiwari
