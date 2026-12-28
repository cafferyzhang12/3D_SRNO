import numpy as np
import pytest

from vemgsbm.public_n4 import _lps_geometry, correct_n4


def _oblique_affine():
    radians = .15
    c, s = np.cos(radians), np.sin(radians)
    affine = np.eye(4)
    affine[:3, :3] = np.array([[-1., 0., 0.], [0., c, -s], [0., s, c]]) @ np.diag([.9, .95, 1.25])
    affine[:3, 3] = [120., -104., -60.]
    return affine


def test_nifti_xyz_voxel_has_same_physical_location_in_itk_lps():
    affine = _oblique_affine()
    origin, spacing, direction = _lps_geometry(affine)
    np.testing.assert_allclose(spacing, [.9, .95, 1.25])
    voxel = np.array([11, 17, 41])
    lps = origin + direction.reshape(3, 3) @ (voxel * spacing)
    ras = (affine @ np.append(voxel, 1))[:3]
    np.testing.assert_allclose(lps, ras * [-1., -1., 1.])


def test_n4_reduces_smooth_bias_on_original_grid_without_touching_background():
    sitk = pytest.importorskip("SimpleITK")
    x, y, z = np.ogrid[-1:1:63j, -1:1:57j, -1:1:48j]
    inside = (x / .8)**2 + (y / .92)**2 + (z / .82)**2 < 1.
    phantom = np.where(inside, 500. * np.exp(.29*x - .13*y + .08*z**2), 0.)
    volume = np.asfortranarray(phantom, dtype=np.float32)
    original = volume.copy()
    threads = sitk.ProcessObject.GetGlobalDefaultNumberOfThreads()
    try:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
        corrected = correct_n4(volume, _oblique_affine())
    finally:
        sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(threads)
    np.testing.assert_array_equal(volume, original)
    assert corrected.dtype == np.float32 and corrected.shape == volume.shape
    assert np.isfinite(corrected).all()
    np.testing.assert_array_equal(corrected > 0, inside)
    before, after = volume[inside], corrected[inside]
    assert after.mean() > 100
    assert after.std() / after.mean() < .4 * before.std() / before.mean()


@pytest.mark.parametrize("value", [np.nan, np.inf, -3., 0.])
def test_n4_rejects_invalid_magnitudes(value):
    volume = np.zeros((9, 10, 8), dtype=np.float32)
    volume[4, 4, 5] = value
    with pytest.raises(ValueError, match="magnitude volume"):
        correct_n4(volume, np.eye(4))


def test_n4_rejects_malformed_input_and_sheared_or_degenerate_geometry():
    with pytest.raises(ValueError, match="3D volume"):
        correct_n4(np.ones((32, 64)), np.eye(4))
    volume = np.arange(512).reshape(8, 8, 8)
    with pytest.raises(ValueError, match="affine"):
        correct_n4(volume, np.eye(3))
    with pytest.raises(ValueError, match="spacing"):
        correct_n4(volume, np.diag([1., 1., 0., 1.]))
    shear = np.eye(4)
    shear[0, 1] = .2
    with pytest.raises(ValueError, match="shear"):
        correct_n4(volume, shear)
