"""Safeguarded, full-plane refinement of the bounded detail observation."""
import math

import torch

from .detail_transport import DetailObservation


def _clip(x):
    # Native clamp saves an HR float tensor per step. Its exact derivative
    # only needs the inclusive pass mask, including both breakpoints.
    clipped = x.detach().clamp(0., 1.)
    if torch.is_grad_enabled() and x.requires_grad:
        return torch.where((x >= 0.) & (x <= 1.), x, clipped)
    return clipped


class PrecisionObservation(DetailObservation):
    """Keep the previous solution if either clipped LR error would increase.

    The continuation uses the motion left after 24 accelerated projections
    to advance slowly converging regions near the box constraints. Dampen
    this motion, then finish with two plain projections. All iterates and
    the selected branch use the same, piecewise exact gradients in training.
    """
    iterations = DetailObservation.iterations + 16

    def lift_correction(self, x, lr):
        with torch.autocast(x.device.type, enabled=False):
            return super().lift_correction(x, lr)

    @classmethod
    def _momenta(cls):
        # Coefficients for extrapolation *before* each projection.
        yield 0.
        time = 1.
        for _ in range(DetailObservation.iterations - 1):
            new_time = (1 + math.sqrt(1 + 4*time*time)) / 2
            yield (time-1)/new_time
            time = new_time
        yield 4.
        for _ in range(cls.iterations - DetailObservation.iterations - 3):
            yield .9
        yield 0.
        yield 0.

    @torch.no_grad()
    def _accept(self, baseline, candidate, lr):
        before = (self.downsample(baseline) - lr.float()).abs()
        after = (self.downsample(candidate) - lr.float()).abs()
        xy = (-2, -1)
        return ((after.mean(xy, keepdim=True) < before.mean(xy, keepdim=True))
                & (after.amax(xy, keepdim=True) <= before.amax(xy, keepdim=True)))

    def project_bounded(self, x, lr, tolerance=None, *, baseline_only=False):
        # As in DetailObservation, use the measured LR itself and preserve
        # its one-sided constraints at 0 and 1 via PlaneObservation.project.
        with torch.autocast(x.device.type, enabled=False):
            previous = last = x.float()
            for step, beta in enumerate(self._momenta(), start=1):
                point = torch.lerp(last, previous, -beta) if beta else last
                previous, last = last, _clip(self.project(point, lr))
                if step == DetailObservation.iterations:
                    baseline = last
                    if baseline_only:
                        return baseline
            return torch.where(self._accept(baseline, last, lr), last, baseline)
