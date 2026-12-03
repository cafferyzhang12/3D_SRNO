"""Reversible geometric transforms for paired volumetric MRI data."""

import torch


TTA_MODES = ("none", "x4", "x8")
_VIEWS = {
    "x4": tuple((0, x, y) for x in (False, True) for y in (False, True)),
    "x8": tuple((k, x, False) for x in (False, True) for k in (0, 2, 1, 3)),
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
        def run_view(k, flip_x, flip_y):
            transformed = transform_volume(volume, k, flip_x=flip_x, flip_y=flip_y)
            if mode == "x8":
                transformed = transformed.contiguous()
            prediction = predictor(transformed, generator)
            restored = transform_volume(prediction, k, flip_x=flip_x, flip_y=flip_y, inverse=True)
            if restored.dtype in (torch.float16, torch.bfloat16):
                restored = restored.float()
            return restored

        results = (run_view(*view) for view in views)
        if mode == "x8":
            # Opposite rotations pair within each reflection class. D4
            # permutations exchange only siblings in this addition tree,
            # preserving floating-point equivariance for deterministic predictors.
            def rotational_sum():
                return (next(results) + next(results)) + (next(results) + next(results))

            return (rotational_sum() + rotational_sum()).div_(8)
        total = next(results).clone()
        for result in results:
            total.add_(result)
        return total.div_(4)

    return predict
