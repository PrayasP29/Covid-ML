# COVID-19 CT Classifier

An explainable deep learning project that classifies CT images into COVID-19 and Non-COVID-19 dataset classes using a fine-tuned MobileNetV3-Large. Includes a complete PyTorch research workflow, comparative model evaluation and an interactive Streamlit demo with Grad-CAM.

[![Live demo](https://img.shields.io/badge/Live%20Demo-Streamlit-2C3480?style=for-the-badge&logo=streamlit&logoColor=white)](https://covid19-ct-classifier.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

> **Educational research only.** Not a clinically validated tool for diagnosis, screening or treatment. Use only permitted, de-identified research images.

## Results at a glance

| Test accuracy | Balanced accuracy | F1-score | ROC-AUC |
| :---: | :---: | :---: | :---: |
| **99.29%** | **98.37%** | **99.60%** | **0.9986** |

The fine-tuned model correctly classified **1,257 of 1,266** held-out test images.

| Precision (COVID-19) | Sensitivity | Specificity | Macro F1 |
| ---: | ---: | ---: | ---: |
| 99.64% | 99.56% | 97.18% | 98.22% |

## Model comparison

| Model | Accuracy | Balanced accuracy | ROC-AUC | Errors |
| --- | ---: | ---: | ---: | ---: |
| Baseline CNN | 97.95% | 91.77% | 0.9939 | 26 |
| Frozen MobileNetV3-Large | 92.81% | 93.80% | 0.9852 | 91 |
| **Fine-tuned MobileNetV3-Large** | **99.29%** | **98.37%** | **0.9986** | **9** |

Fine-tuning improved balanced accuracy by **6.60 percentage points** and reduced errors by **65.38%** relative to the baseline CNN. Compared with frozen MobileNetV3, errors fell by **90.11%** without increasing the parameter count.

![Comparative model performance](streamlit_app/assets/comparison_metrics.png)

<details>
<summary>Confusion matrix and ROC curves</summary>

| Actual / Predicted | Non-COVID-19 | COVID-19 |
| --- | ---: | ---: |
| Non-COVID-19 | 138 | 4 |
| COVID-19 | 5 | 1,119 |

![Fine-tuned model confusion matrix](streamlit_app/assets/confusion_matrix.png)

![Comparative ROC curves](streamlit_app/assets/comparison_roc.png)

</details>

The final model has **4.20 million parameters**, a **16.24 MiB** exported weight file and a recorded single-image forward-pass latency of **23.75 ms** on the original benchmark hardware (not cloud or end-to-end latency). [Full benchmark data](streamlit_app/assets/model_comparison.csv).

## Dataset and methodology

| COVID-19 | Non-COVID-19 | Total | Test set |
| ---: | ---: | ---: | ---: |
| 7,495 | 944 | 8,439 | 1,266 |

The dataset was split using stratified 70/15/15 train/validation/test proportions at image level.

```text
CT image → RGB / 224 × 224 / ImageNet normalization
         → MobileNetV3-Large → Class scores
                             → Grad-CAM heatmap
```

- Custom CNN baseline, followed by ImageNet transfer learning and partial fine-tuning.
- Data augmentation, class-weighted cross-entropy, differential learning rates and early stopping.
- Evaluation on a shared test split, including minority-class metrics and error analysis.
- Grad-CAM implemented using PyTorch hooks and automatic differentiation.

## Interactive demo

[Open the Streamlit application](https://covid19-ct-classifier.streamlit.app/).

Upload a PNG or JPEG research image, inspect both class scores and explore class-specific Grad-CAM overlays with adjustable opacity. The app also includes model performance and methodology dashboards. Inference runs on CPU using the exported model; the training dataset is not required.

## Run locally

Python 3.12 is recommended. From the repository root:

```bash
python -m venv .venv-app
```

Activate with `source .venv-app/bin/activate` (Linux/macOS) or `.\.venv-app\Scripts\Activate.ps1` (Windows PowerShell), then run:

```bash
python -m pip install -r requirements-app.txt
python -m streamlit run streamlit_app/app.py
```

Standalone inference:

```bash
python -m src.inference --image sample.png --gradcam-dir demo-output
```

## Repository guide

| Path | Purpose |
| --- | --- |
| [notebooks/](notebooks/) | EDA, preprocessing, training, evaluation, explainability and export |
| [src/](src/) | Reusable inference, image processing and Grad-CAM |
| [models/trained/](models/trained/) | Exported weights and configuration |
| [streamlit_app/](streamlit_app/) | Demo interface and analytics |
| [tests/](tests/) | Application and inference tests |

## Limitations and dataset attribution

Results are historical experimental measurements on an exploratory **image-level** split; patient-level independence is unverified. External clinical validation has not been performed. Grad-CAM revealed possible shortcut learning, and heatmaps are not lesion segmentation maps. Softmax scores are not calibrated clinical probabilities.

Source: Aria, M., Ghaderzadeh, M., Asadi, F., & Jafari, R. (2021), [COVID-19 Lung CT Scans](https://www.kaggle.com/datasets/mehradaria/covid19-lung-ct-scans), Kaggle, [DOI: 10.34740/KAGGLE/DSV/1875670](https://doi.org/10.34740/KAGGLE/DSV/1875670). The dataset record lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Raw data is not included. Trained-weight redistribution rights have not been independently verified; inclusion does not establish permission. Some preserved notebooks contain real CT images whose de-identification has not been independently verified. Review the applicable rights before reuse or redistribution.
