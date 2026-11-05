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
frames of the same state), set to 1. The radiometric anchor `pic_par_us` (ADU
per µs at the PSF peak) changes from one session to the next: 420 on the
morning of 23/07, 11243 on 24/07.
"""
import numpy as np

BIAIS_ADU = 100.9
OBSCURITE_ADU_PAR_S = 10.0
PLAFOND_ADU = 65535.0           # 16 bits
GAIN_E_PAR_ADU = 1.0            # to be measured
LECTURE_ADU = 0.9               # a single frame

PIC_ADU_PAR_US = 11243.0        # the session of 24/07
T_CORO_US = 50_000.0            # a 50 ms coronagraphic exposure, as in the archives


def pose(image_contraste, t_us=T_CORO_US, pic_par_us=PIC_ADU_PAR_US, n_moyenne=1, rng=None, bruit=True):
    """The averaged frame in ADU, dark current included: what the camera records.

    The ceiling applies to each frame, before averaging. bruit=False: the mean
    value, clipped at the ceiling (rng is then unused).
    """
    signal = np.clip(image_contraste, 0.0, None) * pic_par_us * t_us
    obscurite = OBSCURITE_ADU_PAR_S * t_us * 1e-6
    if not bruit:
        return np.minimum(signal + obscurite + BIAIS_ADU, PLAFOND_ADU)
    somme = 0.0
    for _ in range(max(1, int(n_moyenne))):
        electrons = rng.poisson((signal + obscurite) * GAIN_E_PAR_ADU) / GAIN_E_PAR_ADU
        trame = electrons + BIAIS_ADU + rng.normal(0.0, LECTURE_ADU, np.shape(image_contraste))
        somme = somme + np.clip(trame, 0.0, PLAFOND_ADU)
    return somme / max(1, int(n_moyenne))


def science(image_contraste, rng=None, t_us=T_CORO_US, pic_par_us=PIC_ADU_PAR_US, n_moyenne=1, bruit=True):
    """The science image in contrast, as seen by the camera: the frame, its mean dark subtracted, in NI."""
    obscurite = OBSCURITE_ADU_PAR_S * t_us * 1e-6 + BIAIS_ADU
    return (pose(image_contraste, t_us, pic_par_us, n_moyenne, rng, bruit) - obscurite) / (pic_par_us * t_us)
