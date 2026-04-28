# Lightweight MRI Preprocessing Pipeline

This project provides a lightweight, modular MRI preprocessing and quality control (QC) pipeline in Python using `nilearn` and `nibabel`.

The pipeline:
- fetches example MRI data from `nilearn.datasets`
- validates and loads NIfTI files
- normalizes voxel intensities
- computes and applies a brain mask
- computes statistical QC checks
- generates slice-based QC visualizations

## Project Structure

- `mri_pipeline.py` - main pipeline implementation
- `outputs/` - generated output files (created at runtime)

## Requirements

- Python 3.9+
- `nilearn`
- `nibabel`
- `numpy`
- `matplotlib`

Install dependencies:

```bash
pip install nilearn nibabel numpy matplotlib
```

## Quick Start

Run the pipeline:

```bash
python mri_pipeline.py
```

After running, outputs are saved to:

- `outputs/normalized_mri.nii.gz` - normalized NIfTI image
- `outputs/brain_mask.nii.gz` - computed brain mask
- `outputs/normalized_mri_masked.nii.gz` - normalized image with non-brain voxels removed
- `outputs/qc_slices.png` - axial slice grid for visual QC

The script also prints QC metrics in the terminal.

## Pipeline Steps

1. **Data Fetching**
   - Downloads a sample structural MRI (`ICBM152`) using:
   - `nilearn.datasets.fetch_icbm152_2009()`

2. **Validation**
   - Checks file existence and NIfTI extension
   - Verifies dimensionality (3D/4D)
   - Detects non-finite values and empty volumes

3. **Preprocessing**
   - Reorders image orientation (`nilearn.image.reorder_img`)
   - Applies intensity clipping (percentile-based)
   - Performs normalization (`zscore` or `minmax`)
   - Computes a background-based brain mask and applies it

4. **Statistical Quality Control**
   - Reports:
   - mean / std / min / max intensity
   - 1st and 99th percentiles
   - shape dimensions
   - SNR estimate using masked brain/non-brain regions
   - brain voxel fraction (mask coverage)

5. **Visual Quality Control**
   - Saves a multi-slice axial visualization for rapid inspection

## Configuration

Edit the `PipelineConfig` in `mri_pipeline.py`:

- `output_dir`: output folder path
- `normalize_method`: `"zscore"` or `"minmax"`
- `clip_percentiles`: clipping range, e.g. `(1.0, 99.0)`
- `n_slices`: number of QC slices in figure

## Notes

- This is a lightweight baseline intended for learning and prototyping.
- For production neuroimaging workflows, consider adding:
  - skull stripping
  - bias-field correction
  - registration to standard space
  - motion/artifact metrics for fMRI
  - batch processing and structured reports (CSV/JSON)
