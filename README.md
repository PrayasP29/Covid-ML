# COVID-19 CT Scan Classification

An educational deep-learning project for exploring binary classification of
CT scan images with PyTorch CNNs and transfer learning. The planned primary
model is MobileNetV3-Large, with ResNet50 and EfficientNet-B0 as comparisons;
Grad-CAM is planned for qualitative explainability.

## Problem statement

The project will study whether image-classification methods can distinguish
images grouped as COVID-19 and Non-COVID-19 in the supplied dataset. Dataset
provenance, class imbalance, patient identity, and generalization limitations
must be considered before making claims from any experiment.

## Objectives

- Learn reproducible image classification workflows in PyTorch.
- Explore data safely and prevent patient-level leakage wherever identifiers
  are available.
- Compare a baseline CNN with planned transfer-learning models under a
  consistent protocol.
- Report measured results transparently and explore Grad-CAM's limitations.

No model, training run, performance result, or clinical validation is claimed
as complete.

## Planned technology stack

Python, PyTorch, torchvision, NumPy, pandas, scikit-learn, OpenCV, Pillow,
Matplotlib, Seaborn, Jupyter, YAML configuration, and Git/GitHub. Future
applications may use FastAPI and React, TypeScript, and Tailwind CSS; those
components are not part of this initialization.

## Project structure

```text
data/           Dataset documentation and raw/processed/split placeholders
notebooks/      Ordered learning and experiment notebooks
src/            Planned reusable Python modules
configs/        Dataset and training configuration
models/         Checkpoint and trained-model output locations
results/        Figures, metrics, predictions, and Grad-CAM output locations
scripts/        Planned environment and dataset utilities
backend/        Future FastAPI documentation placeholder
frontend/       Future frontend documentation placeholder
tests/          Planned focused tests
docs/           Roadmap and project reference documentation
.vscode/        Portable editor and extension recommendations
archive (2)/    Existing original extracted dataset; preserved and gitignored
```

## Development roadmap

See [docs/PROJECT_ROADMAP.md](docs/PROJECT_ROADMAP.md). The planned sequence
covers environment verification, dataset exploration, preprocessing,
augmentation, baseline CNN, transfer learning, training, fine-tuning,
evaluation, model comparison, and Grad-CAM. Do not proceed to later phases
without explicit instruction.

## Local and cloud execution

The existing `.venv/` is retained. VS Code is configured to prefer that local
interpreter where present; select a local Jupyter kernel for local execution.
For GPU work, open notebooks using a Google Colab-connected kernel in VS Code
and select that remote kernel explicitly. The notebook files remain portable;
no machine-specific absolute paths are configured. GPU-specific PyTorch
installation is intentionally left to a later environment decision.

The original extracted dataset is currently available at
`archive (2)/COVID-19_Lung_CT_Scans/`. `configs/dataset.yaml` contains the
configurable dataset root. See [data/README.md](data/README.md) for staging
guidance. The original data and ZIP archive are not moved, copied, or modified.

## Disclaimer

This is an educational research project, not a clinically validated diagnostic
tool. It must not be used to diagnose, screen, or guide treatment. Any future
results are limited by the dataset and experimental design and do not
establish clinical safety or effectiveness.
