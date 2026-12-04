"""Shift-invariant physical measurements on the native grid."""

import math

import torch


ANCHOR_VERSION = "physical-1"
NAMES = (
    "velocity_energy", "vorticity_energy", "low_velocity_power",
    "local_order", "global_order", "orientation_gradient_energy",
    "mean_contraction", "rms_contraction", "alignment_vorticity_covariance",
    "velocity_change", "orientation_change", "alignment_growth",
)
CATEGORIES = {
    "activity": slice(0, 3), "alignment": slice(3, 6),
    "coupling": slice(6, 9), "dynamics": slice(9, 12),
}
# Verified against the official loader's field paths, component layout and HDF5 axes.
FIELD_PATHS = ("t0_fields/concentration", "t1_fields/velocity", "t2_fields/D", "t2_fields/E")
COMPONENTS = ((), (2,), (2, 2), (2, 2))


class PhysicsAnchors:
    def __init__(self, dx, dy, dt, cutoff=4, trace_floor=1e-7):
        self.dx, self.dy, self.dt = dx, dy, dt
        self.cutoff, self.trace_floor = cutoff, trace_floor
        self._bands = {}

    @staticmethod
    def _derivative(x, axis, spacing):
        return (x.roll(-1, axis) - x.roll(1, axis)) / (2 * spacing)

    def _spectral_band(self, nx, ny, device):
        key = (nx, ny, device)
        if key not in self._bands:
            kx = torch.fft.fftfreq(nx, d=1 / nx, device=device)
            ky = torch.fft.rfftfreq(ny, d=1 / ny, device=device)
            r2 = kx[:, None].square() + ky.square()
            # Undo the implicit omission of negative ky, except DC and Nyquist.
            multiplicity = torch.full_like(ky, 2)
            multiplicity[0] = 1
            if ny % 2 == 0:
                multiplicity[-1] = 1
            self._bands[key] = ((r2 >= 1) & (r2 < self.cutoff**2), multiplicity)
        return self._bands[key]

    @torch.no_grad()
    def frame_statistics(self, frames):
        """Reduce [time, channel, x, y] to per-frame and consecutive-pair moments."""
        with torch.autocast(frames.device.type, enabled=False):
            c, u, d, e = frames.float().split((1, 2, 4, 4), dim=1)
            trace = d[:, 0] + d[:, 3]
            valid = (c[:, 0] > self.trace_floor) & (trace > self.trace_floor)
            identity = d.new_tensor([0.5, 0, 0, 0.5])[None, :, None, None]
            a = d / torch.where(valid, trace, 1)[:, None] - identity
            a = torch.where(valid[:, None], a, 0)
            s2 = 2 * a.square().sum(dim=1)

            derivative = self._derivative
            w2 = (derivative(u[:, 1], -2, self.dx) - derivative(u[:, 0], -1, self.dy)).square()
            gradient = derivative(a, -2, self.dx).square() + derivative(a, -1, self.dy).square()
            contraction = (d * e).sum(1)
            power = torch.fft.rfft2(u - u.mean((-2, -1), keepdim=True), norm="ortho").abs().square().sum(1)
            band, multiplicity = self._spectral_band(*u.shape[-2:], u.device)
            power = power * multiplicity
            power[:, 0, 0] = 0

            moments = torch.stack((
                u.square().sum(1).mean((-2, -1)),
                w2.mean((-2, -1)),
                (power * band).sum((-2, -1)), power.sum((-2, -1)),
                s2.sqrt().mean((-2, -1)),
                math.sqrt(2) * a.mean((-2, -1)).norm(dim=1),
                gradient.sum(1).mean((-2, -1)),
                contraction.mean((-2, -1)), contraction.square().mean((-2, -1)),
                s2.mean((-2, -1)), (s2 * w2).mean((-2, -1)),
            ), dim=1)
            changes = torch.stack([
                (field.diff(dim=0) / self.dt).square().sum(1).mean((-2, -1))
                for field in (u, a)
            ], dim=1)
            return moments, changes

    def windows(self, moments, changes):
        """Use identical reductions for a single clip or all overlapping clips."""
        moving = moments.unfold(0, 4, 1)
        m = moving.mean(-1)
        rates = changes.unfold(0, 3, 1).mean(-1).sqrt()
        return torch.stack((
            m[:, 0], m[:, 1], m[:, 2] / m[:, 3].clamp_min(1e-20),
            m[:, 4], m[:, 5], m[:, 6], m[:, 7], m[:, 8].sqrt(),
            m[:, 10] - m[:, 9] * m[:, 1], rates[:, 0], rates[:, 1],
            (moving[:, 4, -1] - moving[:, 4, 0]) / (3 * self.dt),
        ), dim=1)

    def __call__(self, clip):
        return self.windows(*self.frame_statistics(clip.transpose(0, 1)))[0]
