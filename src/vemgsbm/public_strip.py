"""IXI brain masking with the official SynthStrip v1 weights (Hoopes et al., 2022)."""
from queue import Queue

import numpy as np
import torch

from .runtime import fingerprint

SYNTHSTRIP_SHA256 = '37417f802196186441aae3e7f385d94f8a98c64a88acaeaa2723af995c653e33'


def input_grid(volume, affine):
    """A centered 1 mm LIA field of view, rounded up to 64-voxel blocks."""
    import nibabel as nib
    from nibabel.processing import conform

    image = nib.Nifti1Image(volume, affine)
    # Columns of the voxel affine refer to the native acquisition axes.
    oriented = image.as_reoriented(nib.orientations.ornt_transform(
        nib.io_orientation(affine), nib.orientations.axcodes2ornt(('L', 'I', 'A'))))
    span = np.array(oriented.shape) * nib.affines.voxel_sizes(oriented.affine)
    shape = tuple(np.clip(np.ceil(span / 64).astype(int)*64, 192, 320))
    grid = conform(image, out_shape=shape, voxel_size=(1., 1., 1.), order=0, orientation='LIA')
    values = grid.get_fdata(dtype=np.float32)
    values = values - values.min()
    peak = np.percentile(values, 99)
    if not np.isfinite(peak) or peak <= 0:
        raise ValueError('Empty or invalid brain volume')
    values /= peak
    return image, grid.affine, np.ascontiguousarray(values.clip(0., 1.))


def brain_mask(signed_distance, affine, image):
    import nibabel as nib
    from nibabel.processing import resample_from_to
    from scipy import ndimage

    native = resample_from_to(nib.Nifti1Image(signed_distance, affine), image, order=1, cval=100.)
    labels, count = ndimage.label(native.get_fdata(dtype=np.float32) < 1.)
    if not count:
        raise ValueError('SynthStrip returned an empty mask')
    largest = np.argmax(np.bincount(labels.ravel())[1:]) + 1
    mask = ndimage.binary_fill_holes(labels == largest)
    if mask.all():
        raise ValueError('SynthStrip returned an all-foreground mask')
    return mask


class BrainPreprocessor:
    """CPU workers share one inference slot per allocated device."""
    def __init__(self, weights, devices):
        from nipreps.synthstrip.model import StripModel
        if fingerprint(weights) != SYNTHSTRIP_SHA256:
            raise ValueError('Expected the official SynthStrip v1 brain mask weights')
        if not devices:
            raise ValueError('No masking device available')
        params = torch.load(weights, map_location='cpu', weights_only=True)['model_state_dict']
        self.models = Queue()
        for device in devices:
            model = StripModel()
            model.load_state_dict(params, strict=True)
            self.models.put((device, model.eval().requires_grad_(False).to(device)))

    @torch.inference_mode()
    def __call__(self, volume, affine):
        from .public_n4 import correct_n4
        corrected = correct_n4(volume, affine)
        native, grid_affine, data = input_grid(corrected, affine)
        device, model = self.models.get()
        try:
            x = torch.from_numpy(data)[None, None].to(device)
            signed_distance = model(x)[0, 0].cpu().numpy()
            del x
        finally:
            self.models.put((device, model))
        mask = brain_mask(signed_distance, grid_affine, native)
        return np.where(mask, corrected, 0.)
