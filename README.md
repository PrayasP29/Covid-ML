# CT Research Lab

An educational computer vision project for binary classification of COVID-19 and non-COVID-19 CT images. The research workflow compares a custom CNN with frozen and fine-tuned MobileNetV3-Large models. A CPU-first Streamlit application demonstrates image inference and Grad-CAM.

> **Research use only.** This project is not a clinically validated diagnostic tool and must not be used for diagnosis, screening, or treatment decisions.

![Python](https://img.shields.io/badge/Python-3.12-blue) ![PyTorch](https://img.shields.io/badge/PyTorch-2.10%2B-EE4C2C) ![Streamlit](https://img.shields.io/badge/Streamlit-app-FF4B4B) ![License](https://img.shields.io/badge/Use-educational-lightgrey)

## Overview

The notebooks document dataset exploration, preprocessing, augmentation, model training, fine-tuning, evaluation, model comparison, Grad-CAM, and export. The Streamlit app provides three views: image analysis, historical model performance, and methodology. The original dataset is not required to run the app.

## Architecture

```text
PNG/JPEG upload
      |
      v
Input validation -> RGB resize and ImageNet normalization
      |
      v
Exported MobileNetV3-Large (CPU) -> class scores
      |                                  |
      +----------> Grad-CAM overlay <----+
                         |
                         v
                Streamlit presentation
```

The app entrypoint is `streamlit_app/app.py`; inference, model loading, image input, and Grad-CAM live in `src/`. Evaluation charts and comparison data are bundled in `streamlit_app/assets/`. The deployment does not require the training dataset.

## Dataset

The experiment used 8,439 PNG images from the [COVID-19 Lung CT Scans dataset on Kaggle](https://www.kaggle.com/datasets/mehradaria/covid19-lung-ct-scans) ([dataset DOI](https://doi.org/10.34740/KAGGLE/DSV/1875670)): 7,495 COVID-19 and 944 non-COVID-19 images. The recorded test split contains 1,266 images and is an exploratory, stratified **image-level** split (70/15/15 overall train/validation/test proportions). Patient-level independence is unverified.

The dataset record lists **[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)**. Attribution: Aria, M., Ghaderzadeh, M., Asadi, F., & Jafari, R. (2021), *COVID-19 Lung CT Scans*, Kaggle, DOI [10.34740/KAGGLE/DSV/1875670](https://doi.org/10.34740/KAGGLE/DSV/1875670). The original dataset and archives are not included.

The exported inference files, `models/trained/mobilenetv3_covid_inference.pth` and `models/trained/model_config.json`, are included for this free, noncommercial educational demonstration. Redistribution rights for weights derived from the dataset have **not been independently verified**; their inclusion is not a claim that permission has been obtained. Review the dataset terms and seek rights-holder clarification before further redistribution or deployment.

Some original notebooks contain embedded CT sample images and Grad-CAM outputs. A visual review found no visible names or patient identifiers, and the embedded PNG metadata contained only plotting software and DPI information. The images originate from scans of real patients, however, and de-identification has not been independently verified. The notebooks are preserved unchanged.

## Methodology

Images are converted to RGB, resized to 224 × 224, converted to tensors, and normalized with ImageNet mean and standard deviation. Models were compared using the same recorded held-out image split. The final MobileNetV3-Large model has 4,204,594 parameters. These results are historical notebook outputs, not a new evaluation performed by the app.

### Model comparison

| Model | Accuracy | Balanced accuracy | ROC-AUC |
|---|---:|---:|---:|
| Baseline CNN | 97.95% | 91.77% | 0.9939 |
| Frozen MobileNetV3-Large | 92.81% | 93.80% | 0.9852 |
| Fine-tuned MobileNetV3-Large | 99.29% | 98.37% | 0.9986 |

### Fine-tuned model evaluation

| Metric | Result |
|---|---:|
| Dataset images | 8,439 |
| Test images | 1,266 |
| Accuracy | 99.2891% |
| Balanced accuracy | 98.3691% |
| Precision | 99.6438% |
| Sensitivity | 99.5552% |
| Specificity | 97.1831% |
| F1-score | 99.5995% |
| ROC-AUC | 0.9986 |
| Correct / incorrect predictions | 1,257 / 9 |
| Parameters | 4,204,594 |
| Exported state-dictionary size | 16.24 MiB |

The metrics above are cross-checked against notebook 08, notebook 09, the exported model configuration, and the saved comparison CSV. Rounding explains minor differences in displayed precision.

## Grad-CAM

The app can generate a class-specific Grad-CAM from the final convolutional block on CPU. It visualizes relative positive model activations and is not a lesion segmentation or causal explanation. The original analysis observed attention in non-lung and peripheral regions in some samples, indicating potential shortcut learning.

## Run locally

Python 3.12 is recommended. From the repository root:

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install --upgrade pip
.\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv-app\Scripts\python.exe -m streamlit run streamlit_app/app.py
```

The inference weights and model configuration are included at the paths above. The app does not download the training dataset or checkpoints.

On Linux or macOS, activate `.venv-app` and run `python -m pip install -r requirements-app.txt`, then `python -m streamlit run streamlit_app/app.py`. The app accepts single-frame PNG/JPEG images up to 10 MiB; use only permitted, de-identified research images. DICOM is not supported.

Standalone inference is available with `python -m src.inference --image /path/to/image.png`. Add `--gradcam-dir output-folder` to save an activation heatmap and overlay. The app and CLI load the exported model from `models/trained/` and do not download it or access the training dataset.

## Streamlit Community Cloud settings

For a future deployment after reviewing the licensing and privacy considerations:

- **Repository:** `PrayasP29/Covid-ML`
- **Branch:** `main`
- **Main file path:** `streamlit_app/app.py`
- **Python version:** 3.12
- **Dependencies:** `streamlit_app/requirements.txt` (also referenced by root `requirements-app.txt`)

No live deployment URL is claimed. The application has not been deployed to Streamlit Community Cloud. Hosting the weights would be a further redistribution; their rights have not been independently verified.

## Repository structure

```text
.streamlit/       Streamlit theme configuration
configs/          Dataset and experiment settings
data/             Documentation and ignored local dataset staging locations
docs/             Dataset, model, learning, and roadmap notes
models/           Exported inference model/config; local training checkpoints are ignored
notebooks/        Original, ordered research notebooks
results/          Historical plots and metrics; app copies are in streamlit_app/assets/
scripts/          Dataset and environment utilities
src/              Research modules and CPU inference/Grad-CAM modules
streamlit_app/    Streamlit entrypoint, theme, and presentation assets
tests/            Research-module and app inference tests
```

## Limitations

- The split is image-level; patient-level independence has not been verified.
- The dataset is limited and may contain source, acquisition, or labeling biases.
- Potential shortcut learning was observed in Grad-CAM review.
- External clinical validation has not been performed.
- Softmax scores are not calibrated clinical probabilities; input images are not validated as CT scans.
- The dataset license is non-commercial and no-derivatives; redistribution rights for the included trained weights have not been independently verified.

## Future improvements

- Seek rights-holder clarification on redistribution and hosting of weights derived from the dataset.
- Evaluate using patient-level splits and external datasets with appropriate permissions.
- Assess shortcut learning, calibration, robustness, and out-of-distribution behavior.
- Add documented, reproducible application and deployment checks.

## Citation

Aria, M., Ghaderzadeh, M., Asadi, F., & Jafari, R. (2021). *COVID-19 Lung CT Scans: A large dataset of lung CT scans for COVID-19 (SARS-CoV-2) detection*. Kaggle. [https://doi.org/10.34740/KAGGLE/DSV/1875670](https://doi.org/10.34740/KAGGLE/DSV/1875670).
