# -*- coding: utf-8 -*-
"""
The pupils of the ELT, as the SLM of the bench plays them: Bench(pupil='elt_symmetric') or Bench(pupil='elt_asymmetric').
"""
from functools import lru_cache

import numpy as np

from . import config, optics


@lru_cache
def elt(shape='symmetric', n=config.N_PUP, oversample=8):
    """The ELT pupil on the pupil grid (n x n), 'symmetric' or 'asymmetric'."""
    if shape == 'symmetric':
        path = config.ELT_SYMMETRIC_FILE
    elif shape == 'asymmetric':
        path = config.ELT_ASYMMETRIC_FILE
    else:
        raise ValueError(f"elt shape {shape!r}: 'symmetric' or 'asymmetric'")
    data = np.load(path)                                         # same format as the Lyot stop
    center_x, center_y = data['pupil_center_px']
    diameter_px = float(data['pupil_diameter_px'])
    padded = np.pad(data['mask'].astype(float), 1)
    positions = ((np.arange(n * oversample) + 0.5) / oversample - 0.5 - (n - 1) / 2.0) / n      # in D
    rows = np.clip(np.rint(center_y + positions * diameter_px).astype(int) + 1, 0, padded.shape[0] - 1)
    columns = np.clip(np.rint(center_x + positions * diameter_px).astype(int) + 1, 0, padded.shape[1] - 1)
    fine = padded[np.ix_(rows, columns)]
    result = fine.reshape(n, oversample, n, oversample).mean(axis=(1, 3))
    return optics._freeze(result * optics.pupil(n))


def entrance(shape='disc', n=config.N_PUP):
    """The entrance pupil of a bench: 'disc', 'elt_symmetric' or 'elt_asymmetric'."""
    if shape == 'disc':
        return optics.pupil(n)
    if shape == 'elt_symmetric':
        return elt('symmetric', n)
    if shape == 'elt_asymmetric':
        return elt('asymmetric', n)
    raise ValueError(f"pupil {shape!r}: 'disc', 'elt_symmetric' or 'elt_asymmetric'")
