"""N4 correction for native, unnormalized IXI T2 volumes before skull stripping.

For process-parallel preparation, set ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=1
before starting workers to avoid nested ITK thread pools.
"""

from __future__ import annotations

import numpy as np


def _lps_geometry(affine):
    """Convert nibabel's voxel-to-RAS matrix (mm) to ITK origin, spacing and direction."""
    affine = np.asarray(affine, dtype=np.float64)
    if (affine.shape != (4, 4) or not np.isfinite(affine).all()
            or not np.allclose(affine[3], [0, 0, 0, 1])):
        raise ValueError("Expected a finite 4x4 NIfTI affine")
    lps = np.diag([-1., -1., 1.]) @ affine[:3]
    spacing = np.linalg.norm(lps[:, :3], axis=0)
    if not (spacing > 0).all():
        raise ValueError("Expected positive voxel spacing")
    direction = lps[:, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1.e-4):
        raise ValueError("N4 expects an orthogonal grid without shear")
    return lps[:, 3], spacing, direction.ravel()


def correct_n4(volume_xyz, affine) -> np.ndarray:
    """Fit a smooth log bias field on a 3x smaller grid, then correct native XYZ voxels.

    The input is a magnitude volume in scanner intensity units and its NIfTI
    affine in mm. Output is float32 on the same grid, without normalization.
    """
    volume = np.asarray(volume_xyz)
    if volume.ndim != 3 or min(volume.shape) < 6 or volume.dtype.kind not in "iuf":
        raise ValueError("Expected a real 3D volume with at least six voxels per axis")
    volume = np.asarray(volume, dtype=np.float32)
    low, high = volume.min(), volume.max()
    if not np.isfinite([low, high]).all() or low < 0 or high <= low:
        raise ValueError("N4 requires a finite, nonnegative, nonconstant magnitude volume")
    origin, spacing, direction = _lps_geometry(affine)

    import SimpleITK as sitk

    # SimpleITK's array bridge indexes ZYX. Physical coordinates stay XYZ.
    image = sitk.GetImageFromArray(volume.transpose(2, 1, 0))
    image.SetOrigin(origin)
    image.SetSpacing(spacing)
    image.SetDirection(direction)
    reduced = sitk.Shrink(image, [3, 3, 3])
    mask = sitk.OtsuThreshold(reduced, 0, 1, 200)
    if not sitk.GetArrayViewFromImage(mask).any():
        raise ValueError("N4 foreground mask is empty on the reduced grid")
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([50, 50, 50, 50])
    corrector.SetConvergenceThreshold(1.e-3)
    corrector.Execute(reduced, mask)

    # Reuse the field buffer for the result, avoiding extra full-volume temporaries.
    log_bias = corrector.GetLogBiasFieldAsImage(image)
    corrected = sitk.GetArrayFromImage(log_bias).transpose(2, 1, 0)
    with np.errstate(over="raise", invalid="raise", divide="raise"):
        np.exp(corrected, out=corrected)
        np.divide(volume, corrected, out=corrected)
    if not np.isfinite(corrected).all():
        raise ValueError("Nonfinite N4 output")
    return corrected
