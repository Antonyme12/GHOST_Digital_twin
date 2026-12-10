# -*- coding: utf-8 -*-
"""
The water vapour of METIS, played by the mirror, in simulation and on the bench.

    vapour = WaterVapour()
    image = control.image(bench, state, state.command + vapour.command(t))
"""
from functools import lru_cache

import numpy as np

from . import config, dm, optics


@lru_cache
def _fit(dm_type='real', misreg=config.Misregistration(), n=config.VAPOUR_N_PUP):
    """Least-squares fit of a map (n x n) by the influence functions: command[used] = solve @ map.ravel()."""
    xa, ya = dm.positions(misreg)
    used = np.hypot(xa, ya) < 0.5 + config.VAPOUR_FIT_MARGIN / config.ACT_PUPIL
    influence = dm.influence_matrix(dm_type, misreg, n)[:, used].toarray()
    normal = influence.T @ influence
    weight = config.VAPOUR_FIT_REGULARISATION * np.trace(normal) / used.sum()
    normal = normal + weight * np.eye(used.sum())
    solve = np.linalg.solve(normal, influence.T)
    return optics._freeze(used), optics._freeze(solve)


class WaterVapour:
    """METIS water-vapour seeing scaled to the bench: a von Karman screen in frozen flow.

    tip_tilt: True keeps the tip and the tilt of the screen.
    """

    height, length = 8, 64      # strip size [pupil diameters]

    def __init__(self, rng=None, redraw_every=200, tip_tilt=False):
        self.rng = np.random.default_rng() if rng is None else rng
        self.redraw_every = redraw_every
        self.tip_tilt = tip_tilt
        self.n = config.VAPOUR_N_PUP
        self.shift = config.VAPOUR_SHIFT_M / config.VAPOUR_DIAMETER_M * self.n    # pixels per step
        self.steps_per_strip = int(self.length * self.n / self.shift)
        self.n_resets = 0
        self.reset()

    def _draw_strip(self):
        n = self.n
        ny, nx = self.height * n, self.length * n
        fx, fy = np.meshgrid(np.fft.fftfreq(nx, 1 / n), np.fft.fftfreq(ny, 1 / n))
        r0 = config.VAPOUR_R0_M / config.VAPOUR_DIAMETER_M
        outer_scale = config.VAPOUR_OUTER_SCALE_M / config.VAPOUR_DIAMETER_M
        psd = 0.0229 * r0 ** (-5 / 3) * (fx ** 2 + fy ** 2 + outer_scale ** -2) ** (-11 / 6)
        noise = self.rng.standard_normal((ny, nx)) + 1j * self.rng.standard_normal((ny, nx))
        phase = np.fft.fft2(noise * np.sqrt(psd / (self.height * self.length))).real
        return (phase * config.LAMBDA * 1e9 / (2 * np.pi)).astype(np.float32)    # [nm]

    def reset(self):
        if self.n_resets % self.redraw_every == 0:
            self.strip = self._draw_strip()
        self.n_resets += 1
        self.x0 = self.rng.uniform(0, self.strip.shape[1])
        self.y0 = self.rng.integers(self.strip.shape[0])

    def opd(self, t=0):
        """Optical path difference [nm] in the pupil at step t, (VAPOUR_N_PUP, VAPOUR_N_PUP)."""
        n = self.n
        position = self.x0 + t * self.shift
        first = int(np.floor(position))
        fraction = position - first
        rows = (self.y0 + np.arange(n)) % self.strip.shape[0]
        columns = (first + np.arange(n + 1)) % self.strip.shape[1]
        window = self.strip[np.ix_(rows, columns)].astype(float)
        screen = (1 - fraction) * window[:, :-1] + fraction * window[:, 1:]
        if self.tip_tilt:
            return optics.remove_modes(screen, (1,), n)
        return optics.remove_piston_tip_tilt(screen, n)

    def command(self, t=0, model_bench=config.Bench()):
        """The mirror command [nm, 484 values] that draws opd(t)."""
        used, solve = _fit(model_bench.dm, model_bench.misregistration, self.n)
        result = np.zeros(dm.n_actuators())
        result[used] = solve @ self.opd(t).ravel()
        return result
