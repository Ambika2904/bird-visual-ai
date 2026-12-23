# Bird Visual Intelligence Studio: Visual Data Exploration Report

**Name:** Ambika Tiwari  
**GitHub Repository:** https://github.com/Ambika2904/bird-visual-ai/tree/master 
**Project Video:** (http://www.youtube.com/@AmbikaTiwari-h9s) 

## 1. Introduction and Motivation

Birds display a wide variety of colours, shapes, feather patterns, and physical characteristics. At the same time, birds from different species can sometimes look remarkably similar. This project explores how visual intelligence techniques can help us organise, compare, and discover patterns among bird photographs.

I chose birds because birding is a personal interest of mine. I have explored bird observations through eBird and bird identification tools from the Cornell Lab. I wanted to connect this interest with visual AI and build an interactive tool that could help me explore bird images in different ways.

My main question was: **How do different visual features affect the way bird photographs are compared and organised?**

Rather than focusing only on classifying birds, I developed an interactive visual explorer that allows users to browse photographs, compare feature representations, and investigate image similarities.

## 2. Dataset Description

This project uses the CUB-200-2011 (Caltech-UCSD Birds-200-2011) dataset. It contains 11,788 bird photographs across 200 bird categories.

The dataset provides bird images and species labels, making it suitable for exploring visual similarities within and between species. The images were prepared locally, and metadata was organised to associate image paths with their corresponding labels.

During preprocessing, the project generated thumbnails and stored metadata and extracted features for reuse. This allowed the applications to load prepared outputs instead of repeating the entire feature extraction process every time.

**Dataset source:** Caltech-UCSD Birds-200-2011  
**Source link:** https://www.vision.caltech.edu/datasets/cub_200_2011/

The dataset files were kept locally and excluded from the public GitHub repository.

## 3. Methods and Implementation

The project uses three image feature representations: colour histograms, Histogram of Oriented Gradients (HOG), and CLIP embeddings.

### 3.1 Colour Histograms

Colour histograms represent the distribution of colours within an image. They provide a simple way to compare photographs based on their colour composition. However, different bird species may have similar colours, and lighting or background colours can influence the results.

### 3.2 Histogram of Oriented Gradients (HOG)

HOG describes local image structure using the distribution of edge orientations. It can capture information about shapes, outlines, and textures. However, it does not directly understand the semantic meaning of an image.

### 3.3 CLIP Embeddings

CLIP is a pretrained model that represents images as numerical embeddings. These representations can be compared to find images with similar visual or semantic characteristics. CLIP provides a more advanced comparison approach than relying only on colour distributions or edge patterns.

### 3.4 Interactive Applications

Two applications were developed:

- **Gradio application:** Provides an interactive interface for exploring bird images and their visual similarities.
- **Streamlit application:** Provides an alternative interface for browsing and comparing the dataset.

The project also includes scripts for dataset preparation, feature extraction, visual analysis, and grid generation. The applications use precomputed features where possible to reduce repeated computation.

## 4. Experiments and Observations

The project explores how different feature representations influence the organisation of bird photographs.

Colour-based comparisons focus on shared colour distributions. HOG comparisons emphasise local shapes and edge patterns. CLIP embeddings can capture broader visual relationships that may not be apparent from colour or edge features alone.

An important observation is that visual similarity does not necessarily mean that two photographs depict the same species. Birds from different species may share similar colours or body shapes, while photographs of the same species may differ because of lighting, pose, distance, and background.

Changing the feature representation can therefore change which images appear similar and how the image collection is organised. This illustrates why the choice of representation matters in visual exploration.

The interactive interface makes these differences easier to investigate by allowing users to explore the dataset using different visual approaches.

**Quantitative results:** Numerical findings should be added after checking the project's generated result files and confirming the metric, sample size, and experimental conditions.

**Suggested visual evidence to include:**

1. Screenshot of the main application and bird image grid.
2. Screenshot comparing different feature representations.
3. Screenshot demonstrating similarity search.
4. A results chart comparing the feature methods, if verified results are available.

## 5. Limitations and Future Work

The project has several limitations. Colour histograms can be influenced by backgrounds and lighting. HOG features focus on local structures rather than species identity. CLIP embeddings provide richer visual representations but do not guarantee accurate bird identification.

My original idea was to connect the project with birding and bird-identification tools that I already use. I also explored the possibility of using voice input or bird calls. However, these integrations became more complicated than expected, even with AI assistance. Since my examinations ended on the 22nd, I had limited time to develop and test these additional features. I therefore focused on completing the core visual exploration application.

Future improvements could include evaluating similarity results systematically against species labels, testing additional similarity measures, improving image search, adding image-upload functionality, and exploring voice-based interaction or integration with bird-identification services.

## 6. Learning Outcomes and Conclusion

This project was an important practical learning experience. Before starting, I was familiar with GitHub, but many other parts of the development process were new to me.

I gained experience preparing a dataset, extracting image features, managing a Python environment, developing interactive applications, debugging errors, and uploading source code to GitHub. I also learnt that building an AI project involves much more than choosing a model: the data, feature representation, interface, testing, and interpretation of results all matter.

Large language models were used during project development as an additional learning and development resource. The project also taught me that AI assistance does not guarantee that every idea will work. Experimentation, testing, and adjusting the project scope are essential parts of the process.

Overall, Bird Visual Intelligence Studio allowed me to combine my interest in birding with practical work in visual AI. Although the final project did not include every feature I originally imagined, it helped me understand the development process and the possibilities and limitations of visual similarity methods.

## References

1. Wah, C., Branson, S., Welinder, P., Perona, P., & Belongie, S. (2011). *The Caltech-UCSD Birds-200-2011 Dataset*. California Institute of Technology.
2. Radford, A., et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision*. Proceedings of ICML.
3. Dalal, N., & Triggs, B. (2005). *Histograms of Oriented Gradients for Human Detection*. Proceedings of CVPR.
4. Large Language Models (LLMs): Used during project development.
