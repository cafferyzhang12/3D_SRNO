"""Separable XY x4 observations for full, normalized public MRI planes."""
import torch
from torch import nn
from torch.nn import functional as F


def sampling_matrix(kind, size):
    """Rows contain the 1-D resampling weights, including boundary handling."""
    if size < 8 or size % 4:
        raise ValueError("Expected a whole plane divisible by four")
    eye = torch.eye(size, dtype=torch.float64)
    if kind == "bicubic4":
        return F.interpolate(eye[None, None], size=(size, size // 4), mode="bicubic",
                             align_corners=False, antialias=True)[0, 0].T.contiguous()
    if kind == "fourier4":
        from scipy.signal import resample
        # Real periodic resampling of magnitude images. scipy folds the
        # conjugate pair at the new Nyquist frequency into a real coefficient.
        return torch.from_numpy(resample(eye.numpy(), size // 4, axis=0)).contiguous()
    raise ValueError(f"Unknown public observation {kind!r}")


class PlaneObservation(nn.Module):
    """Use the same linear map for synthesis, transport and evaluation.

    PNG storage clips negative sidelobes and overshoots. At saturated LR
    samples the measurement is therefore a one-sided constraint.
    """
    def __init__(self, kind, size):
        super().__init__()
        self.kind = kind
        a = sampling_matrix(kind, size)
        right = torch.linalg.solve(a @ a.T, a).T.contiguous()
        self.register_buffer("analysis", a.float())
        self.register_buffer("right", right.float())

    @staticmethod
    def _apply_xy(matrix, x):
        if x.shape[-2:] != (matrix.shape[1], matrix.shape[1]):
            raise ValueError("Public observations require full XY planes")
        z = x.float().reshape(-1, *x.shape[-2:])
        return ((matrix @ z) @ matrix.T).reshape(*x.shape[:-2], matrix.shape[0], matrix.shape[0])

    def linear(self, x):
        return self._apply_xy(self.analysis, x)

    def downsample(self, x):
        return self.linear(x).clamp(0, 1)

    def residual(self, x, lr):
        with torch.autocast(x.device.type, enabled=False):
            raw = self.linear(x)
            if raw.shape != lr.shape:
                raise ValueError("Mismatched LR image dimensions")
            residual = lr.float() - raw
            return torch.where(((lr == 0) & (raw <= 0)) | ((lr == 1) & (raw >= 1)),
                               0., residual)

    def project(self, x, lr):
        with torch.autocast(x.device.type, enabled=False):
            return x.float() + self._apply_xy(self.right, self.residual(x, lr))

    @torch.no_grad()
    def project_bounded(self, x, lr, tolerance=None):
        # Alternating projections are approximate after the final box clip.
        # The final measured discrepancy is reported, including all outliers.
        for _ in range(8):
            x = self.project(x.clamp(0, 1), lr)
        return x.clamp(0, 1)
