# -*- coding: utf-8 -*-
"""
The common building blocks: the pupil, the MFT, the sampled masks, the phases
equivalent to a shifted mask, the Zernike polynomials, the phase screens.

This is Morisot's optics.py, with GHOST's constants; what only exists on
MITHiC (the 418 px SLM map, the low-pass filter of the ZELDA loop, the Fourier
modes on the pupil) is gone. GHOST's modes live on the actuators: see dm.py
and control.py.

Conventions, valid throughout the twin:
    - a phase map is an OPD in nm, on the pupil grid (N_PUP²);
    - x, y are in units of D, centred between pixels;
    - u, v are in λ/D; a mode at f c/p puts its speckles at f λ/D.
"""
from functools import lru_cache
from math import factorial

import numpy as np

from . import config


def _freeze(array):
    """Makes an array read-only: cached arrays must not be modified."""
    array.flags.writeable = False
    return array


def coordinates(n=config.N_PUP):
    """x, y in units of D, centred between pixels: x runs from −0.5 to 0.5."""
    center = (n - 1) / 2.0
    y, x = (np.mgrid[:n, :n] - center) / n
    return x, y


@lru_cache
def pupil(n=config.N_PUP):
    """The pupil disc, n px across."""
    x, y = coordinates(n)
    return _freeze((np.hypot(x, y) < 0.5).astype(float))


@lru_cache
def zone(n=config.N_PUP):
    """The disc where the rms are read: the whole pupil (GHOST has no ZELDA)."""
    return _freeze(pupil(n) > 0)


def disk(n, diameter_px, center_x=0.0, center_y=0.0, oversample=8):
    """A disc on n×n px, each pixel weighted by the fraction of its area covered.

    The centre is shifted by (center_x, center_y) px from the centre of the
    grid. The grey-level edge keeps a mask from changing by one-pixel jumps.
    """
    middle = (n - 1) / 2.0
    positions = (np.arange(n * oversample) + 0.5) / oversample - 0.5 - middle
    yy, xx = np.meshgrid(positions - center_y, positions - center_x, indexing='ij')
    inside = np.hypot(xx, yy) < diameter_px / 2.0
    return inside.reshape(n, oversample, n, oversample).mean(axis=(1, 3))


def phase_rad(opd_nm):
    """The OPD in nm converted to a phase, in radians."""
    return 2 * np.pi * opd_nm * 1e-9 / config.LAMBDA


# ----------------------------------------------------------------- the MFT
def mft_matrix(n_pup, n_focal, step_ld):
    """The matrix A of the MFT, focal plane centred on the axis, sampled every `step_ld` λ/D.

    E_focal = A · E · Aᵀ / n_pup², the continuous Fourier transform of the
    pupil with dx = 1/n_pup; at zero phase, E_focal(0) is the pupil area in
    units of D².
    """
    x = (np.arange(n_pup) - (n_pup - 1) / 2.0) / n_pup
    u = (np.arange(n_focal) - (n_focal - 1) / 2.0) * step_ld
    return np.exp(-2j * np.pi * np.outer(u, x))


def to_focal(field, matrix):
    """From the pupil to the focal plane."""
    n = field.shape[-1]
    return matrix @ field @ matrix.T / n ** 2


def to_pupil(focal_field, matrix, step_ld):
    """From the focal plane to the pupil: the continuous inverse, du = step_ld."""
    return step_ld ** 2 * (matrix.conj().T @ focal_field @ matrix.conj())


# ---------------------------------------------- the shifted focal-plane mask
def tilt_nm(dx_ld, dy_ld, n=config.N_PUP):
    """The OPD that moves the PSF by (dx, dy) λ/D."""
    x, y = coordinates(n)
    return config.LAMBDA * 1e9 * (dx_ld * x + dy_ld * y)


def defocus_nm(dz_mm, n=config.N_PUP):
    """The OPD seen by a mask placed dz mm after the focus: −dz/(8N²)·ρ².

    It is the Fresnel propagation of the focal field over dz, written in the
    pupil. At F/22.4, 1 mm gives 249 nm PV, i.e. 72 nm rms of Z4: GHOST's focus
    is sixteen times more sensitive than MITHiC's (F/90).
    """
    x, y = coordinates(n)
    w020_nm = dz_mm * 1e-3 / (8 * config.F_RATIO ** 2) * 1e9
    return -w020_nm * 4 * (x ** 2 + y ** 2)


@lru_cache
def mask_phase_nm(offset, n=config.N_PUP):
    """The phase to put in front of the centred mask to simulate the shifted mask.

    A mask shifted by +s λ/D sees the PSF shifted by −s: a tilt of −s. Its
    displacement along z is the defocus of `defocus_nm`. Behind the mask, the
    opposite must be applied (the beam itself has not moved): it falls on the Lyot stop.
    """
    sx = offset.dx_um / config.LAMBDA_F_UM
    sy = offset.dy_um / config.LAMBDA_F_UM
    return _freeze(tilt_nm(-sx, -sy, n) + defocus_nm(offset.dz_mm, n))


# ----------------------------------------------------- the Zernike polynomials
def noll_to_nm(j):
    """The Noll index j (1 = piston) as (n, m): m > 0 for cos(mθ), m < 0 for sin."""
    n = int((-1 + np.sqrt(8 * (j - 1) + 1)) / 2)
    k = n % 2
    m = int((j - n * (n + 1) / 2 + k) / 2) * 2 - k
    if m != 0 and j % 2 == 1:
        m = -m
    return n, m


def zernike(j, n=config.N_PUP):
    """The Zernike of Noll index j on the pupil, normalised to 1 nm rms (Noll 1976), zero outside."""
    order, m = noll_to_nm(j)
    x, y = coordinates(n)
    r, theta = 2 * np.hypot(x, y), np.arctan2(y, x)
    radial = sum((-1) ** k * factorial(order - k)
                 / (factorial(k) * factorial((order + abs(m)) // 2 - k) * factorial((order - abs(m)) // 2 - k))
                 * r ** (order - 2 * k) for k in range((order - abs(m)) // 2 + 1))
    if m == 0:
        opd_map = np.sqrt(order + 1) * radial
    elif m > 0:
        opd_map = np.sqrt(2 * (order + 1)) * radial * np.cos(m * theta)
    else:
        opd_map = np.sqrt(2 * (order + 1)) * radial * np.sin(-m * theta)
    return opd_map * pupil(n)


@lru_cache
def _projector(modes, n=config.N_PUP):
    """The pseudo-inverse of the Zernike `modes` (tuple of Noll indices) on the pupil."""
    inside = pupil(n) > 0
    basis = np.stack([zernike(j, n)[inside] for j in modes], 1)
    return _freeze(np.linalg.pinv(basis)), _freeze(basis)


def project(opd_map, modes, n=config.N_PUP):
    """The coefficients (nm rms) of the Zernike `modes` in the map, by least squares."""
    projector, _ = _projector(tuple(modes), n)
    return projector @ opd_map[pupil(n) > 0]


def remove_modes(opd_map, modes, n=config.N_PUP):
    """The map without the Zernike `modes` (least squares on the pupil), zero outside."""
    projector, basis = _projector(tuple(modes), n)
    inside = pupil(n) > 0
    values = opd_map[inside]
    result = np.zeros_like(opd_map)
    result[inside] = values - basis @ (projector @ values)
    return result


def remove_piston_tip_tilt(opd_map, n=config.N_PUP):
    """The map without piston or tip/tilt (least squares on the pupil), zero outside."""
    return remove_modes(opd_map, (1, 2, 3), n)


def rms(opd_map, n=config.N_PUP):
    """The rms, piston and tip/tilt removed, read on the pupil."""
    return float(np.std(remove_piston_tip_tilt(opd_map, n)[zone(n)]))


def phase_screen(rms_nm, exponent=2.0, f_min=1.0, f_max=None, seed=0, n=config.N_PUP):
    """A random phase screen, PSD in f^−exponent between f_min and f_max c/p.

    Drawn on a grid twice as large (no visible periodicity), piston and
    tip/tilt removed, scaled to `rms_nm` on the pupil.
    """
    rng = np.random.default_rng(seed)
    frequencies = np.fft.fftfreq(2 * n) * n
    f = np.hypot(*np.meshgrid(frequencies, frequencies, indexing='ij'))
    f_max = n / 2.0 if f_max is None else f_max
    in_band = (f >= f_min) & (f <= f_max)
    amplitude = np.where(in_band, np.where(f > 0, f, 1.0) ** (-exponent / 2.0), 0.0)
    noise = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    opd_map = np.real(np.fft.ifft2(noise * amplitude))[:n, :n]
    opd_map = remove_piston_tip_tilt(opd_map, n)
    return opd_map * rms_nm / np.std(opd_map[zone(n)])
