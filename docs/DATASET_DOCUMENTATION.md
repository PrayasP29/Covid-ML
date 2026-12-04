# Dataset Documentation

## Current location and structure

The extracted source dataset is at `archive (2)/COVID-19_Lung_CT_Scans/`:

```text
COVID-19_Lung_CT_Scans/
├── COVID-19/       # 7,495 PNG images + desktop.ini
└── Non-COVID-19/   # 944 PNG images
```

The COVID-19 directory also contains a `desktop.ini` Windows metadata file;
it is not an image and should not be treated as a sample. The original
directory and `archive (2).zip` are preserved as-is and excluded from version
control.

## Access and storage

`configs/dataset.yaml` points to the existing extracted dataset by default.
Change `dataset_root` there to configure a different location. `data/raw/` is
reserved for a later explicitly chosen staging location; this initialization
does not copy, move, link, or edit the original data. Derived data belongs in
`data/processed/`, and split manifests belong in `data/splits/`.

## Limitations and safeguards

The visible folder names provide two class labels but do not establish patient
identity, acquisition details, clinical provenance, or representativeness.
Check available metadata before splitting. Where patient identifiers exist,
keep all images from a patient in only one split. Do not infer patient-level
independence from filenames alone.
