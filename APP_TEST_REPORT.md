# Application validation report

Local checks run on 2026-12-08. These are engineering smoke tests, not medical evaluation.

## Passed

- `python -m unittest discover -s tests -p "test_*.py" -v`: 3 tests passed.
- Python syntax compilation passed for the Streamlit entrypoint and inference modules.
- Strict CPU model loading passed with PyTorch 2.10.0+cpu and torchvision 0.25.0+cpu; the model has 4,204,594 parameters.
- Synthetic RGB input produced finite class scores summing to approximately 1.0; Grad-CAM generated finite 224 × 224 maps and an overlay.
- Streamlit AppTest rendered Image analysis, Model performance, and Methodology without exceptions.
- All ten local application assets were present and nonempty.
- A local Streamlit server returned HTTP 200 from its health endpoint and app route.
- The twelve notebook files and the exported weights/configuration matched their pre-preparation SHA-256 values.
- `git diff --check` passed.

## Integrity and privacy notes

`APP_INTEGRITY.json` records the source archive checksums separately from the current worktree. The existing local edit to `notebooks/11_model_export_inference.ipynb` predates this preparation; it is a metadata-only change and was not modified here. The current README also differs from the original archive because it documents this repository and deployment.

Review of embedded notebook output images found 40 PNG outputs, including sample CT slices and Grad-CAM visualizations. No visible names or patient identifiers were observed; PNG metadata contained only Matplotlib software and DPI information. This does not independently establish de-identification. The app assets are plots, a comparison CSV, and an icon; no patient images or identifiers were found there.

## Not verified

- Streamlit Community Cloud deployment, browser interaction, or a clean Python 3.12 install. Local checks used Python 3.13.7.
- Patient-level independence, external clinical performance, or new medical-image evaluation. The displayed metrics remain historical notebook outputs.
- Whether redistribution or hosting of trained weights is permitted under the source dataset terms. No permission is claimed.
