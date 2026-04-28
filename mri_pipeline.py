"""
Lightweight MRI preprocessing and QC pipeline using nilearn datasets.

Features:
- Fetches a sample structural MRI dataset via nilearn.
- Validates and loads NIfTI images.
- Performs intensity normalization.
- Computes simple statistical quality checks.
- Generates slice-based visualization for quick QC.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from nilearn import datasets, image
from nilearn.masking import apply_mask, compute_background_mask


@dataclass
class PipelineConfig:
    """Configuration options for the MRI pipeline."""

    output_dir: Path = Path("outputs")
    normalize_method: str = "zscore"  # Options: "zscore", "minmax"
    clip_percentiles: Tuple[float, float] = (1.0, 99.0)
    n_slices: int = 6
    random_state: int = 42


class MRIProcessingError(Exception):
    """Raised when a processing step fails."""


class NiftiValidator:
    """Validates that a NIfTI file and image contents are suitable for processing."""

    @staticmethod
    def validate_path(path: Path) -> None:
        if not path.exists():
            raise MRIProcessingError(f"NIfTI file does not exist: {path}")
        if path.suffix not in {".nii", ".gz"} and not path.name.endswith(".nii.gz"):
            raise MRIProcessingError(f"Unsupported file format for: {path}")

    @staticmethod
    def validate_image(img: nib.spatialimages.SpatialImage) -> None:
        data = np.asarray(img.dataobj, dtype=np.float32)
        if data.ndim not in {3, 4}:
            raise MRIProcessingError(
                f"Expected 3D or 4D NIfTI image, but got {data.ndim}D data."
            )
        if not np.isfinite(data).all():
            raise MRIProcessingError("Image contains NaN or infinite values.")
        if np.allclose(data, 0.0):
            raise MRIProcessingError("Image appears empty (all voxel values are 0).")


class NiftiLoader:
    """Loads NIfTI images after validation."""

    def __init__(self, validator: NiftiValidator):
        self.validator = validator

    def load(self, nifti_path: Path) -> nib.spatialimages.SpatialImage:
        self.validator.validate_path(nifti_path)
        img = nib.load(str(nifti_path))
        self.validator.validate_image(img)
        return img


class IntensityNormalizer:
    """Normalizes intensity values in MRI data."""

    def __init__(self, method: str = "zscore", clip_percentiles: Tuple[float, float] = (1, 99)):
        self.method = method
        self.clip_percentiles = clip_percentiles

    def run(self, img: nib.spatialimages.SpatialImage) -> nib.spatialimages.SpatialImage:
 
        data = np.asarray(img.dataobj, dtype=np.float32)

        p_low, p_high = np.percentile(data, self.clip_percentiles)
        clipped = np.clip(data, p_low, p_high)

        if self.method == "zscore":
            mean = float(np.mean(clipped))
            std = float(np.std(clipped))
            if std <= 1e-8:
                raise MRIProcessingError("Standard deviation is too small for z-score normalization.")
            normalized = (clipped - mean) / std
        elif self.method == "minmax":
            dmin = float(np.min(clipped))
            dmax = float(np.max(clipped))
            if np.isclose(dmax - dmin, 0.0):
                raise MRIProcessingError("Data has near-zero range for min-max normalization.")
            normalized = (clipped - dmin) / (dmax - dmin)
        else:
            raise MRIProcessingError(f"Unsupported normalization method: {self.method}")

        return nib.Nifti1Image(normalized.astype(np.float32), affine=img.affine, header=img.header)


class BrainMasker:
    """Computes and applies a brain mask."""

    @staticmethod
    def compute(img: nib.spatialimages.SpatialImage) -> nib.spatialimages.SpatialImage:
        # Background-based masking works well for structural MRI templates and
        # keeps this pipeline lightweight without external dependencies.
        return compute_background_mask(img)

    @staticmethod
    def apply(
        img: nib.spatialimages.SpatialImage, mask_img: nib.spatialimages.SpatialImage
    ) -> nib.spatialimages.SpatialImage:
        data = np.asarray(img.dataobj, dtype=np.float32)
        mask_data = np.asarray(mask_img.dataobj) > 0

        if data.ndim == 4:
            mask_data = mask_data[..., np.newaxis]

        masked = np.where(mask_data, data, 0.0).astype(np.float32)
        return nib.Nifti1Image(masked, affine=img.affine, header=img.header)


class MRIPipelineQC:
    """Computes basic QC metrics for MRI volumes."""

    @staticmethod
    def compute(
        img: nib.spatialimages.SpatialImage,
        mask_img: Optional[nib.spatialimages.SpatialImage] = None,
    ) -> Dict[str, float]:
        data = np.asarray(img.dataobj, dtype=np.float32)

        if data.ndim == 4:
            # Collapse time dimension for simple summary metrics.
            data = np.mean(data, axis=3)

        if mask_img is not None:
            mask_data = np.asarray(mask_img.dataobj) > 0
            foreground = data[mask_data]
            background = data[~mask_data]
            brain_voxel_fraction = float(np.mean(mask_data))
        else:
            foreground_threshold = np.percentile(data, 20.0)
            foreground = data[data > foreground_threshold]
            background = data[data <= foreground_threshold]
            brain_voxel_fraction = float("nan")

        mean_signal = float(np.mean(foreground)) if foreground.size else float(np.mean(data))
        noise_std = float(np.std(background)) if background.size else float(np.std(data))
        snr = mean_signal / (noise_std + 1e-8)

        return {
            "shape_x": float(data.shape[0]),
            "shape_y": float(data.shape[1]),
            "shape_z": float(data.shape[2]),
            "mean_intensity": float(np.mean(data)),
            "std_intensity": float(np.std(data)),
            "min_intensity": float(np.min(data)),
            "max_intensity": float(np.max(data)),
            "p01_intensity": float(np.percentile(data, 1)),
            "p99_intensity": float(np.percentile(data, 99)),
            "snr_estimate": float(snr),
            "brain_voxel_fraction": brain_voxel_fraction,
        }


class SliceVisualizer:
    """Creates slice-based plots for qualitative QC."""

    def __init__(self, n_slices: int = 6):
        self.n_slices = n_slices

    def save_grid(self, img: nib.spatialimages.SpatialImage, output_path: Path) -> Path:
        data = np.asarray(img.dataobj, dtype=np.float32)
        if data.ndim == 4:
            data = np.mean(data, axis=3)

        z_dim = data.shape[2]
        indices = np.linspace(int(z_dim * 0.15), int(z_dim * 0.85), self.n_slices, dtype=int)

        fig, axes = plt.subplots(1, self.n_slices, figsize=(3 * self.n_slices, 3))
        if self.n_slices == 1:
            axes = [axes]

        for ax, idx in zip(axes, indices):
            ax.imshow(data[:, :, idx].T, cmap="gray", origin="lower")
            ax.set_title(f"z={idx}")
            ax.axis("off")

        fig.suptitle("MRI QC: Axial Slices", fontsize=12)
        fig.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output_path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        return output_path


class MRIPipeline:
    """Coordinates all processing steps for an MRI workflow."""

    def __init__(self, config: Optional[PipelineConfig] = None):
        self.config = config or PipelineConfig()
        self.validator = NiftiValidator()
        self.loader = NiftiLoader(self.validator)
        self.normalizer = IntensityNormalizer(
            method=self.config.normalize_method,
            clip_percentiles=self.config.clip_percentiles,
        )
        self.masker = BrainMasker()
        self.qc = MRIPipelineQC()
        self.visualizer = SliceVisualizer(n_slices=self.config.n_slices)

    def fetch_sample_nifti(self) -> Path:
        # MNI152 template is a standard structural MRI reference.
        sample = datasets.fetch_icbm152_2009()
        return Path(sample["t1"])

    def run(self) -> Dict[str, object]:
        self.config.output_dir.mkdir(parents=True, exist_ok=True)

        raw_path = self.fetch_sample_nifti()
        raw_img = self.loader.load(raw_path)

        # Resample to canonical orientation for consistency across workflows.
        raw_img = image.reorder_img(raw_img, resample="continuous")
        norm_img = self.normalizer.run(raw_img)
        mask_img = self.masker.compute(norm_img)
        masked_img = self.masker.apply(norm_img, mask_img)

        normalized_path = self.config.output_dir / "normalized_mri.nii.gz"
        nib.save(norm_img, str(normalized_path))
        mask_path = self.config.output_dir / "brain_mask.nii.gz"
        nib.save(mask_img, str(mask_path))
        masked_path = self.config.output_dir / "normalized_mri_masked.nii.gz"
        nib.save(masked_img, str(masked_path))

        qc_metrics = self.qc.compute(masked_img, mask_img=mask_img)

        plot_path = self.config.output_dir / "qc_slices.png"
        self.visualizer.save_grid(masked_img, plot_path)

        return {
            "raw_path": str(raw_path),
            "normalized_path": str(normalized_path),
            "mask_path": str(mask_path),
            "masked_path": str(masked_path),
            "qc_plot_path": str(plot_path),
            "qc_metrics": qc_metrics,
        }


def print_qc_report(results: Dict[str, object]) -> None:
    print("\n=== MRI Pipeline Results ===")
    print(f"Input MRI      : {results['raw_path']}")
    print(f"Normalized MRI : {results['normalized_path']}")
    print(f"Brain Mask     : {results['mask_path']}")
    print(f"Masked MRI     : {results['masked_path']}")
    print(f"QC Figure      : {results['qc_plot_path']}")
    print("\n--- Statistical QC Metrics ---")
    metrics = results["qc_metrics"]
    for key, value in metrics.items():
        print(f"{key:>15}: {value:.4f}")


if __name__ == "__main__":
    cfg = PipelineConfig(
        output_dir=Path("outputs"),
        normalize_method="zscore",
        clip_percentiles=(1.0, 99.0),
        n_slices=6,
    )

    pipeline = MRIPipeline(config=cfg)
    output = pipeline.run()
    print_qc_report(output)
