# Dataset storage

The original dataset is currently stored at
`archive (2)/COVID-19_Lung_CT_Scans/` in the project root and is not copied,
moved, or modified by this initialization. It contains the `COVID-19` and
`Non-COVID-19` class directories.

The intended staging location is `data/raw/`. When you explicitly choose to
stage or link data there, keep the original archive untouched. The dataset
location should remain configurable through `configs/dataset.yaml`; update
`dataset_root` there if the data is stored elsewhere. The current default
points to the existing extracted dataset.

`processed/` and `splits/` are reserved for later derived data and split
manifests. They are intentionally empty at initialization.
