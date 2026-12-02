# -*- coding: utf-8 -*-
"""
The science camera (Thorlabs): bias, dark current, photon and read noise,
16-bit ceiling, frame averaging.

A contrast image goes in, a noisy contrast image (NI) comes out, dark
subtracted as on the bench (bench_contrast.to_norm_intensity): the camera can
be put in or taken out without changing anything else. The random generator is
always passed as an argument.

Measured on the archived frames on 31/07 (detector.py): bias, dark current,
read noise, ceiling. Not measured yet: the e-/ADU gain (it needs two repeated
frames of the same state), set to 1. The radiometric anchor `peak_per_us` (ADU
per µs at the PSF peak) changes from one session to the next: 420 on the
morning of 23/07, 11243 on 24/07.
"""
import numpy as np

from . import config

# the numbers of the camera are in config.ini, section [science_camera]
BIAS_ADU = config.BIAS_ADU
DARK_ADU_PER_S = config.DARK_ADU_PER_S
MAX_ADU = config.MAX_ADU                    # 16 bits
GAIN_E_PER_ADU = config.GAIN_E_PER_ADU      # to be measured
READ_ADU = config.READ_ADU                  # a single frame

PEAK_ADU_PER_US = config.PEAK_ADU_PER_US    # the session of 24/07
T_CORO_US = config.T_CORO_US                # a 50 ms coronagraphic exposure, as in the archives


def exposure(contrast_image, t_us=T_CORO_US, peak_per_us=PEAK_ADU_PER_US, n_average=1, rng=None, noise=True):
    """The averaged frame in ADU, dark current included: what the camera records.

    The ceiling applies to each frame, before averaging. noise=False: the mean
    value, clipped at the ceiling (rng is then unused).
    """
    signal = np.clip(contrast_image, 0.0, None) * peak_per_us * t_us
    dark = DARK_ADU_PER_S * t_us * 1e-6
    if not noise:
        return np.minimum(signal + dark + BIAS_ADU, MAX_ADU)
    total = 0.0
    for _ in range(max(1, int(n_average))):
        electrons = rng.poisson((signal + dark) * GAIN_E_PER_ADU) / GAIN_E_PER_ADU
        frame = electrons + BIAS_ADU + rng.normal(0.0, READ_ADU, np.shape(contrast_image))
        total = total + np.clip(frame, 0.0, MAX_ADU)
    return total / max(1, int(n_average))


def science(contrast_image, rng=None, t_us=T_CORO_US, peak_per_us=PEAK_ADU_PER_US, n_average=1, noise=True):
    """The science image in contrast, as seen by the camera: the frame, its mean dark subtracted, in NI."""
    dark = DARK_ADU_PER_S * t_us * 1e-6 + BIAS_ADU
    return (exposure(contrast_image, t_us, peak_per_us, n_average, rng, noise) - dark) / (peak_per_us * t_us)
