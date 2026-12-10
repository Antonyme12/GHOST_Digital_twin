# -*- coding: utf-8 -*-
"""
The pupils of the ELT, for the simulation: Bench(pupil='elt_symmetric') or Bench(pupil='elt_asymmetric').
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
    from astropy.io import fits
    mask = fits.getdata(path).astype(float)
    size = mask.shape[0]
    middle = (size - 1) / 2.0
    rows, columns = np.nonzero(mask > 0.5)
    radius_px = np.hypot(rows - middle, columns - middle).max()      # the corners of the mask
    px_per_d = 2 * radius_px / config.ELT_DIAMETER
    positions = ((np.arange(n * oversample) + 0.5) / oversample - 0.5 - (n - 1) / 2.0) / n
    index = np.rint(middle + positions * px_per_d).astype(int)
    padded = np.pad(mask, 1)
    index = np.clip(index + 1, 0, padded.shape[0] - 1)
    fine = padded[np.ix_(index, index)]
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
