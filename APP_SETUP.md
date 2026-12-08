# CT Research Lab: local and deployment guide

The Streamlit application and standalone CPU inference pipeline use the exported MobileNetV3-Large model. The original CT dataset is not required at runtime. The weights and configuration are included at:

- `models/trained/mobilenetv3_covid_inference.pth`
- `models/trained/model_config.json`

The source dataset is [COVID-19 Lung CT Scans on Kaggle](https://www.kaggle.com/datasets/mehradaria/covid19-lung-ct-scans), DOI [10.34740/KAGGLE/DSV/1875670](https://doi.org/10.34740/KAGGLE/DSV/1875670), licensed **[CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/)**. This repository is intended as a free, noncommercial educational research demonstration. Redistribution rights for model weights derived from the dataset have not been independently verified; inclusion here does not claim that permission has been obtained.

## Run locally

Python 3.12 is recommended. From the repository root in PowerShell:

```powershell
py -3.12 -m venv .venv-app
.\.venv-app\Scripts\python.exe -m pip install --upgrade pip
.\.venv-app\Scripts\python.exe -m pip install -r requirements-app.txt
.\.venv-app\Scripts\python.exe -m streamlit run streamlit_app/app.py
```

The application accepts one PNG or JPEG image up to 10 MiB and 16 megapixels. It converts the image to RGB and does not apply DICOM windowing or auto-rotation. Use only permitted, de-identified research images. Uploads are handled in Streamlit session memory; this is not a privacy or security guarantee for a hosted service.

## Standalone inference

```powershell
.\.venv-app\Scripts\python.exe -m src.inference --image "C:\path\to\sample.png"
.\.venv-app\Scripts\python.exe -m src.inference --image "C:\path\to\sample.png" --gradcam-dir demo-output --target-class predicted --opacity 0.4
```

The CLI prints JSON. The optional directory receives `heatmap.png` and `overlay.png`; existing files are not overwritten. `--target-class 0` explains Non-COVID-19 and `--target-class 1` explains COVID-19 without changing the predicted class. Do not commit uploaded images or inference outputs.

## Application contents

- **Image analysis:** PNG/JPEG validation, CPU inference, class scores, and class-specific Grad-CAM.
- **Model performance:** historical plots and comparison metrics from the original notebooks; results are not recalculated by the app.
- **Methodology:** model configuration, preprocessing, architecture, and limitations.
- `streamlit_app/assets/` contains the icon, eight evaluation/comparison plots, and model comparison CSV.
- `streamlit_app/requirements.txt` is the Community Cloud dependency file. Root `requirements-app.txt` references it for local setup.

## Tests

```powershell
.\.venv-app\Scripts\python.exe -m unittest discover -s tests -p test_demo.py -v
```

The tests use a synthetic RGB image, not a medical image. See `APP_TEST_REPORT.md` for the latest local checks and limitations.

## Streamlit Community Cloud settings

**Public application:** [https://covid19-ct-classifier.streamlit.app/](https://covid19-ct-classifier.streamlit.app/).

The project owner supplied this deployment URL. The recorded local validation report predates deployment; hosted inference has not been independently verified in this documentation update. To reproduce the deployment, select:

- **Repository:** `PrayasP29/Covid-ML`
- **Branch:** `main`
- **Main file path:** `streamlit_app/app.py`
- **Python version:** `3.12`
- **Dependencies:** `streamlit_app/requirements.txt`

The exported artifacts must be present in the selected branch. No secrets or training dataset are required by the app. Model-weight redistribution rights have not been independently verified; publication or hosting is not a claim that permission has been obtained.

## Research and privacy limitations

This is an educational research demonstration, not a clinically validated diagnostic tool. The exploratory test split is image-level; patient-level independence is unverified; external clinical validation has not been performed; Grad-CAM suggested possible shortcut learning; and output scores are not calibrated clinical probabilities.

Notebook outputs contain sample CT images and Grad-CAM visualizations. A visual review found no visible patient identifiers, and their PNG metadata contained only plotting software and DPI fields. The images come from scans of real patients, so de-identification cannot be independently confirmed. The original dataset and archive are excluded from Git; do not upload patient-identifying data.

The Kaggle dataset is licensed CC BY-NC-ND 4.0. Rights to redistribute or host the derived model weights have not been independently verified. Do not interpret the presence of the weights in this repository as a representation that permission was obtained.

Official deployment references:
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/app-dependencies
- https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/file-organization
