# AI-Image-Detection-Robustness
Robustness analysis of AI-generated image detection under individual and combined image degradations using ResNet-50.

## 1. Project Overview

AI-generated image detectors may achieve high classification performance on reference images but fail when images undergo common post-processing operations such as compression, resizing, cropping, and blurring.

This project systematically investigates the robustness of a fine-tuned ResNet-50 detector under individual and combined image degradations, including the effects of transformation order, compression history, prediction score shifts, and image fidelity.

## 2. Research Objectives

- Evaluate the impact of individual degradation types and severity.
- Investigate the effects of interpolation and compression formats.
- Analyze repeated JPEG compression.
- Quantify amplification and attenuation in combined degradations.
- Evaluate sensitivity to transformation order.
- Investigate prediction score shifts and fixed-threshold failures.
- Analyze the relationship between image fidelity and detection performance.

## 3. Dataset

The project uses a subset of the GenImage dataset containing real images and Stable Diffusion-generated images.

Dataset source:
https://www.kaggle.com/datasets/renhuang8/genimage-subset-detection

After integrity checks, grayscale filtering, and duplicate screening,10,903 images were retained from the original 11,000 images.

| Split | Real | AI-generated | Total |
|---|---:|---:|---:|
| Training | 4,132 | 3,500 | 7,632 |
| Validation | 885 | 750 | 1,635 |
| Testing | 886 | 750 | 1,636 |
| Total | 5,903 | 5,000 | 10,903 |

### Preprocessing

- Removed 97 native grayscale images.
- Screened for corrupted images and exact and near duplicates.
- Converted images to RGB.
- Directly resized images to 256 x 256 using bicubic interpolation.
- Standardized images to JPEG quality 96 with 4:4:4 chroma sampling.
- Applied no center cropping or padding during preprocessing.
- Used a stratified 70/15/15 split with random seed 42.
- Applied ImageNet normalization during data loading.

Standardization reduces obvious image-format differences but does not eliminate historical compression bias.

## 4. Model and Training

| Parameter | Configuration |
|---|---|
| Architecture | ResNet-50 |
| Initialization | ImageNet V2 pretrained weights |
| Classification head | Linear 2048 to 2 |
| Fine-tuning | Entire network |
| Trainable parameters | 23,512,130 |
| Input size | 256 x 256 RGB |
| Optimizer | AdamW |
| Learning rate | 0.0001 |
| Weight decay | 0.01 |
| Batch size | 32 |
| Epochs | 5 |
| Loss function | Cross-entropy |
| Random seed | 42 |
| Classification threshold | 0.818333 |
| Hardware | NVIDIA RTX 2080 Ti |
| Framework | PyTorch |

The classification threshold was selected using Youden's J statistic on the validation dataset.

The selected model checkpoint and classification threshold were frozen throughout all robustness experiments.

No degradation augmentation was used during training.

## 5. Experimental Framework

| Experiment | Conditions |
|---|---:|
| Baseline | 1 |
| Individual degradations | 29 |
| Combined degradations | 27 |
| Reverse-order experiments | 21 |
| Total | 78 |

All conditions were evaluated using the same 1,636 held-out test images,resulting in 127,608 repeated image evaluations.

### Individual Degradations

| Degradation | Parameters | Conditions |
|---|---|---:|
| JPEG | Quality 90, 70, 50, 30 | 4 |
| Resizing | 75%, 50%, 25%; four interpolation methods | 12 |
| Center cropping | 90%, 75%, 60% retained area | 3 |
| Gaussian blur | Sigma 0.5, 1.0, 2.0 | 3 |
| JPEG recompression | 90 to 70, 70 to 50, 50 to 30 | 3 |
| WebP | Quality 90, 70, 50, 30 | 4 |

### Combined Degradations

Nine transformation pipelines were evaluated at light,moderate, and severe settings:

| ID | Transformation sequence |
|---|---|
| C1 | Resize - JPEG |
| C2 | Crop - JPEG |
| C3 | Blur - JPEG |
| C4 | Resize - Blur |
| C5 | Crop - Resize - JPEG |
| C6 | Blur - Resize - JPEG |
| C7 | Resize - WebP |
| C8 | Crop - WebP |
| C9 | Blur - WebP |

Seven two-operation pipelines were also evaluated in reverse order, keeping transformation parameters unchanged.

## 6. Results

### Baseline Performance

| Metric | Value |
|---|---:|
| Accuracy | 97.62% |
| Precision | 96.35% |
| Recall | 98.53% |
| F1-score | 0.9743 |
| ROC-AUC | 0.9965 |

### Selected Individual Degradation Results

| Condition | ROC-AUC | AI Recall |
|---|---:|---:|
| Baseline | 0.9965 | 98.53% |
| Resize 25%, nearest-neighbor | 0.6153 | 2.13% |
| JPEG recompression Q50 to Q30 | 0.8904 | 2.67% |
| JPEG Q30 | 0.8971 | 2.80% |
| Resize 25%, bilinear | 0.8916 | 9.20% |
| WebP Q30 | 0.9398 | 24.80% |
| Gaussian blur, sigma 2 | 0.9410 | 32.40% |
| Center crop, 60% area | 0.9898 | 95.47% |

### Compression Robustness

![JPEG and WebP comparison](results/figures/01_jpeg_vs_webp.png)

JPEG compression substantially reduces AI recall despite preserving relatively high ROC-AUC.

### Resize and Interpolation

![Resize interpolation](results/figures/02_resize_interpolation.png)

Nearest-neighbor reconstruction at 25% scale produces the lowest ROC-AUC across all evaluated conditions.

### Cropping and Gaussian Blur

![Crop and blur](results/figures/03_crop_and_blur.png)

### JPEG Recompression

![JPEG recompression](results/figures/04_jpeg_recompression.png)

### Combined Degradation Performance

![Combined performance](results/figures/05_combined_performance.png)

Under severe blur followed by resizing and JPEG compression,only one of the 750 AI-generated test images was correctly detected,resulting in recall of 0.13%.

### Combined Degradation Interaction Analysis

![Interaction analysis](results/figures/06_interaction_heatmap.png)

Interaction is defined as:

Interaction = Observed combined loss - Expected additive loss

Across the 27 combined conditions:

- 13 exhibit ROC-AUC loss amplification.
- 5 exhibit attenuation.
- 9 are inconclusive.

Moderate resizing followed by WebP compression produces the largest additional ROC-AUC loss of 5.90 percentage points.

### Transformation Order

![Transformation order](results/figures/07_order_forest_plot.png)

Reversing severe blur and JPEG compression improves ROC-AUC from 0.8092 to 0.9327, a difference of 12.35 percentage points.

Fourteen of the 21 pointwise ROC-AUC difference confidence intervals exclude zero.

### Order Sensitivity by Severity

![Order sensitivity](results/figures/08_order_sensitivity.png)

ROC-AUC order sensitivity increases with degradation severity, while accuracy, recall, and F1 exhibit their largest average order differences at moderate severity.

### Prediction Score Analysis

![Prediction distributions](results/figures/09_probability_distribution.png)

The mean predicted AI score for generated images decreases from 0.989 at baseline to 0.073 under JPEG quality 30.

This illustrates why high ranking performance does not necessarily guarantee reliable detection at a fixed classification threshold.

### Image Fidelity Analysis

![Image fidelity](results/figures/10_quality_performance.png)

SSIM exhibits a Spearman correlation of approximately 0.870
with ROC-AUC across 59 eligible degraded conditions.

However, conventional image fidelity metrics alone cannot fully
explain detection robustness.

## 7. Statistical Evaluation

- Stratified paired bootstrap with 2,000 resamples.
- Pointwise 95% bootstrap confidence intervals.
- 98 exact McNemar comparisons.
- Holm correction for multiple McNemar comparisons.
- ROC-AUC, accuracy, precision, recall, and F1-score.
- PSNR and SSIM for spatially aligned conditions.
- Pearson and Spearman correlation analysis.

The same test images were reused across experimental conditions.
Repeated evaluations are therefore not independent observations.

## 8. Repository Structure

    .
    |-- manifests/
    |-- results/
    |   |-- analysis/
    |   |-- figures/
    |   |-- robustness/
    |       |-- metrics/
    |       |-- predictions/
    |       |-- order_comparisons/
    |-- Grayscale_filtering.py
    |-- Ndd.py
    |-- Split_data.py
    |-- Img_std.py
    |-- data_loader.py
    |-- Res_model.py
    |-- train_e5.py
    |-- Threshold_selection.py
    |-- Baseline-evla.py
    |-- Degradtion.py
    |-- Degradtion_dataset.py
    |-- Robustness_evaluation.py
    |-- Combined_exp.py
    |-- Run_Order.py
    |-- Consolidate.py
    |-- Stat_analysis.py
    |-- Interaction_analysis.py
    |-- Confidence_quality_analysis.py
    |-- Generate_figures.py
    |-- requirements.txt
    |-- requirements_hpc.txt
    |-- README.md

## 9. Environment and Reproducibility

Clone the repository:

    git clone https://github.com/karthikraj2103/AI-Image-Detection-Robustness.git
    cd AI-Image-Detection-Robustness

Create a Python virtual environment:

    python3 -m venv .venv
    source .venv/bin/activate

Install project dependencies:

    python -m pip install -r requirements.txt

The original experiments used PyTorch 2.10.0+cu126 and Torchvision 0.25.0+cu126.

Install a compatible PyTorch build for your operating system and accelerator using the official PyTorch installation instructions.

The requirements_hpc.txt file records the original installed environment. It is an environment snapshot rather than a platform-independent installation specification.

### Reproduction Workflow
Download the GenImage subset and prepare the Dataset directory.
#### Phase 1: Dataset Inspection and Cleaning

```bash
python Dataset_features.py
python Jpeg_analysis.py
python Grayscale_filtering.py
python Ndd.py
```

#### Phase 2: Dataset Splitting and Standardization

```bash
python Split_data.py
python Img_std.py
python data_verify.py
```

#### Phase 3: Model Training

```bash
python train_e5.py
```

#### Phase 4: Threshold Selection and Baseline Evaluation

```bash
python Threshold_selection.py
python Baseline-evla.py
python Baseline_mapping.py
```

#### Phase 5: Individual Degradation Experiments

```bash
python Run_jpegcomp.py
python Resiz_interpol.py
python crop.py
python Gaussian_blr.py
python recompresion.py
python webp.py
```

#### Phase 6: Combined Degradation Experiments

```bash
python Combined_exp.py
python Verify_Combined.py
```

#### Phase 7: Transformation-Order Experiments

```bash
python Run_Order.py
python Verify_Order.py
```

#### Phase 8: Consolidation and Statistical Analysis

```bash
python Consolidate.py
python Stat_analysis.py
python Interaction_analysis.py
python Confidence_quality_analysis.py
```

#### Phase 9: Figure Generation

```bash
python Generate_figures.py
```

The final research figures are stored in `results/figures/`.

The consolidated results and statistical analyses are stored in `results/analysis/`.

The repository includes saved predictions and experimental outputs to support analysis without repeating model training.

Full reproduction requires obtaining the dataset, configuring the environment, and generating the required model checkpoints. Script paths and arguments may need adaptation for other systems.

