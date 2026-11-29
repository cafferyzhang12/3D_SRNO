"""Reversible geometric transforms for paired volumetric MRI data."""

import torch


TTA_MODES = ("none", "x4", "x8")
_VIEWS = {
    "x4": tuple((0, x, y) for x in (False, True) for y in (False, True)),
    "x8": tuple((k, x, False) for k in range(4) for x in (False, True)),
}


def transform_volume(value, rotations=0, *, flip_x=False, flip_y=False, flip_z=False, inverse=False):
    """Flip ZYX axes and rotate in XY, or apply the exact inverse permutation."""
    axes = tuple(axis for axis, enabled in ((-1, flip_x), (-2, flip_y), (-3, flip_z)) if enabled)
    if inverse and rotations:
        value = torch.rot90(value, -rotations, (-2, -1))
    if axes:
        value = value.flip(axes)
    if not inverse and rotations:
        value = torch.rot90(value, rotations, (-2, -1))
    return value


def ensemble_predictor(predictor, mode="none"):
    """Average inverse-transformed HR predictions for each native LR tile."""
    if mode not in TTA_MODES:
        raise ValueError(f"Invalid MRI TTA mode {mode!r}. Expected one of {TTA_MODES}.")
    if mode == "none":
        return predictor
    views = _VIEWS[mode]

    @torch.no_grad()
    def predict(volume, generator):
        total = None
        for k, flip_x, flip_y in views:
            transformed = transform_volume(volume, k, flip_x=flip_x, flip_y=flip_y)
            prediction = predictor(transformed, generator)
            restored = transform_volume(prediction, k, flip_x=flip_x, flip_y=flip_y, inverse=True)
            if restored.dtype in (torch.float16, torch.bfloat16):
                restored = restored.float()
            if total is None:
                total = restored.clone()
            else:
                total.add_(restored)
        return total.div_(len(views))

    return predict
