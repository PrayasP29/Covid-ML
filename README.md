# COVID-19 CT Classifier

**An end-to-end computer vision project for explainable CT image classification.**

COVID-19 CT Classifier explores how deep learning can distinguish COVID-19 and Non-COVID-19 dataset classes from individual CT slices. The project goes beyond training a classifier: it compares three neural network models, evaluates their errors and computational cost, explains predictions using Grad-CAM, and packages the selected model into a publicly hosted interactive application.

The objective is to study the trade-off between classification performance, efficiency and interpretability—not to provide a clinical diagnosis.

## Live application

**Public URL: [https://covid19-ct-classifier.streamlit.app/](https://covid19-ct-classifier.streamlit.app/)**

[![Open live demo](https://img.shields.io/badge/Open%20Live%20Demo-Streamlit-2C3480?style=for-the-badge&logo=streamlit&logoColor=white)](https://covid19-ct-classifier.streamlit.app/)

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white) ![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white) ![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white) ![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)

The application, branded **CT Research Lab** in its interface, provides three workspaces:

| Workspace | What you can do |
| --- | --- |
| Image analysis | Upload a PNG/JPEG research image, run CPU inference and inspect scores for both classes. |
| Explainability | Generate a class-specific Grad-CAM heatmap, switch the target class and adjust overlay opacity. |
| Model performance & methodology | Explore the recorded evaluation charts, compare all three models and understand the architecture, data pipeline and limitations. |

The exported model runs directly inside Streamlit without a separate API, GPU or training dataset.

> **Educational research only.** This is not a clinically validated tool for diagnosis, screening or treatment. Do not upload identifiable patient data.

## What was built

- A reproducible notebook-based ML workflow: exploratory data analysis, preprocessing, augmentation and stratified splitting.
- A custom CNN baseline and two MobileNetV3-Large variants using ImageNet transfer learning and partial fine-tuning.
- An evaluation pipeline that measures class-wise performance, balanced accuracy, ROC-AUC, confusion matrices and computational efficiency.
- A custom Grad-CAM implementation using PyTorch hooks and automatic differentiation to investigate which spatial regions contribute positively to class scores.
- A reusable command-line inference pipeline and Streamlit interface backed by an exported CPU-compatible model.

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

The baseline has slightly higher sensitivity (99.73% versus 99.56%), while the fine-tuned model achieves substantially higher specificity (97.18% versus 83.80%) and balanced accuracy.

The final model has **4.20 million parameters**, a **16.24 MiB** exported weight file and a recorded single-image forward-pass latency of **23.75 ms** on the original benchmark hardware (not cloud or end-to-end latency). [Full benchmark data](streamlit_app/assets/model_comparison.csv).

## Dataset and methodology

| COVID-19 | Non-COVID-19 | Total | Test set |
| ---: | ---: | ---: | ---: |
| 7,495 | 944 | 8,439 | 1,266 |

The dataset contains approximately 7.94 COVID-19 images for every Non-COVID-19 image. Stratified 70/15/15 image-level train/validation/test splitting and weighted cross-entropy were used to address class imbalance. Balanced accuracy is reported alongside overall accuracy to reflect performance across both classes.

```text
CT image → RGB / 224 × 224 / ImageNet normalization
         → MobileNetV3-Large → Class scores
                             → Grad-CAM heatmap
```

- Custom CNN baseline, followed by ImageNet transfer learning and partial fine-tuning.
- Data augmentation, class-weighted cross-entropy, differential learning rates and early stopping.
- Evaluation on a shared test split, including minority-class metrics and error analysis.
- Grad-CAM implemented using PyTorch hooks and automatic differentiation.

## Run locally

Python 3.12 is recommended. Clone the repository, then create a virtual environment:

```bash
git clone https://github.com/PrayasP29/Covid-ML.git
cd Covid-ML
```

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
| [configs/](configs/), [scripts/](scripts/) | Experiment configuration and utilities |
| [docs/](docs/) | Research notes |

For detailed setup and deployment settings, see [APP_SETUP.md](APP_SETUP.md). For recorded engineering checks and their limitations, see [APP_TEST_REPORT.md](APP_TEST_REPORT.md). The raw dataset, training checkpoints, virtual environments and temporary outputs are excluded from Git.

## Limitations and dataset attribution

Results are historical experimental measurements on an exploratory **image-level** split; patient-level independence is unverified. External clinical validation has not been performed. Grad-CAM revealed possible shortcut learning, and heatmaps are not lesion segmentation maps. Softmax scores are not calibrated clinical probabilities.

Source: Aria, M., Ghaderzadeh, M., Asadi, F., & Jafari, R. (2021), [COVID-19 Lung CT Scans](https://www.kaggle.com/datasets/mehradaria/covid19-lung-ct-scans), Kaggle, [DOI: 10.34740/KAGGLE/DSV/1875670](https://doi.org/10.34740/KAGGLE/DSV/1875670). The dataset record lists [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/). Raw data is not included. Trained-weight redistribution rights have not been independently verified; inclusion does not establish permission. Some preserved notebooks contain real CT images whose de-identification has not been independently verified. Review the applicable rights before reuse or redistribution.
