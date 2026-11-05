# -*- coding: utf-8 -*-
"""
The common building blocks: the pupil, the MFT, the sampled masks, the phases
equivalent to a shifted mask, the Zernike polynomials, the phase screens.

This is Morisot's optique.py, with GHOST's constants; what only exists on
MITHiC (the 418 px SLM map, the low-pass filter of the ZELDA loop, the Fourier
modes on the pupil) is gone. GHOST's modes live on the actuators: see dm.py
and controle.py.

Conventions, valid throughout the twin:
    - a phase map is an OPD in nm, on the pupil grid (N_PUP²);
    - x, y are in units of D, centred between pixels;
    - u, v are in λ/D; a mode at f c/p puts its speckles at f λ/D.
"""
from functools import lru_cache
from math import factorial

import numpy as np

from . import config


def _figer(tableau):
    """Makes an array read-only: cached arrays must not be modified."""
    tableau.flags.writeable = False
    return tableau


def coordonnees(n=config.N_PUP):
    """x, y in units of D, centred between pixels: x runs from −0.5 to 0.5."""
    centre = (n - 1) / 2.0
    y, x = (np.mgrid[:n, :n] - centre) / n
    return x, y


@lru_cache
def pupille(n=config.N_PUP):
    """The pupil disc, n px across."""
    x, y = coordonnees(n)
    return _figer((np.hypot(x, y) < 0.5).astype(float))


@lru_cache
def zone(n=config.N_PUP):
    """The disc where the rms are read: the whole pupil (GHOST has no ZELDA)."""
    return _figer(pupille(n) > 0)


def disque(n, diametre_px, centre_x=0.0, centre_y=0.0, sur=8):
    """A disc on n×n px, each pixel weighted by the fraction of its area covered.

    The centre is shifted by (centre_x, centre_y) px from the centre of the
    grid. The grey-level edge keeps a mask from changing by one-pixel jumps.
    """
    milieu = (n - 1) / 2.0
    positions = (np.arange(n * sur) + 0.5) / sur - 0.5 - milieu
    yy, xx = np.meshgrid(positions - centre_y, positions - centre_x, indexing='ij')
    dedans = np.hypot(xx, yy) < diametre_px / 2.0
    return dedans.reshape(n, sur, n, sur).mean(axis=(1, 3))


def phase_rad(opd_nm):
    """The OPD in nm converted to a phase, in radians."""
    return 2 * np.pi * opd_nm * 1e-9 / config.LAMBDA


# ----------------------------------------------------------------- the MFT
def matrice_mft(n_pup, n_foyer, pas_ld):
    """The matrix A of the MFT, focal plane centred on the axis, sampled every `pas_ld` λ/D.

    E_focal = A · E · Aᵀ / n_pup², the continuous Fourier transform of the
    pupil with dx = 1/n_pup; at zero phase, E_focal(0) is the pupil area in
    units of D².
    """
    x = (np.arange(n_pup) - (n_pup - 1) / 2.0) / n_pup
    u = (np.arange(n_foyer) - (n_foyer - 1) / 2.0) * pas_ld
    return np.exp(-2j * np.pi * np.outer(u, x))


def vers_foyer(champ, matrice):
    """From the pupil to the focal plane."""
    n = champ.shape[-1]
    return matrice @ champ @ matrice.T / n ** 2


def vers_pupille(champ_foyer, matrice, pas_ld):
    """From the focal plane to the pupil: the continuous inverse, du = pas_ld."""
    return pas_ld ** 2 * (matrice.conj().T @ champ_foyer @ matrice.conj())


# ---------------------------------------------- the shifted focal-plane mask
def tilt_nm(dx_ld, dy_ld, n=config.N_PUP):
    """The OPD that moves the PSF by (dx, dy) λ/D."""
    x, y = coordonnees(n)
    return config.LAMBDA * 1e9 * (dx_ld * x + dy_ld * y)


def defocus_nm(dz_mm, n=config.N_PUP):
    """The OPD seen by a mask placed dz mm after the focus: −dz/(8N²)·ρ².

    It is the Fresnel propagation of the focal field over dz, written in the
    pupil. At F/22.4, 1 mm gives 249 nm PV, i.e. 72 nm rms of Z4: GHOST's focus
    is sixteen times more sensitive than MITHiC's (F/90).
    """
    x, y = coordonnees(n)
    w020_nm = dz_mm * 1e-3 / (8 * config.F_RATIO ** 2) * 1e9
    return -w020_nm * 4 * (x ** 2 + y ** 2)


@lru_cache
def phase_masque_nm(decalage, n=config.N_PUP):
    """The phase to put in front of the centred mask to simulate the shifted mask.

    A mask shifted by +s λ/D sees the PSF shifted by −s: a tilt of −s. Its
    displacement along z is the defocus of `defocus_nm`. Behind the mask, the
    opposite must be applied (the beam itself has not moved): it falls on the Lyot stop.
    """
    sx = decalage.dx_um / config.LAMBDA_F_UM
    sy = decalage.dy_um / config.LAMBDA_F_UM
    return _figer(tilt_nm(-sx, -sy, n) + defocus_nm(decalage.dz_mm, n))


# ----------------------------------------------------- the Zernike polynomials
def noll_vers_nm(j):
    """The Noll index j (1 = piston) as (n, m): m > 0 for cos(mθ), m < 0 for sin."""
    n = int((-1 + np.sqrt(8 * (j - 1) + 1)) / 2)
    k = n % 2
    m = int((j - n * (n + 1) / 2 + k) / 2) * 2 - k
    if m != 0 and j % 2 == 1:
        m = -m
    return n, m


def zernike(j, n=config.N_PUP):
    """The Zernike of Noll index j on the pupil, normalised to 1 nm rms (Noll 1976), zero outside."""
    ordre, m = noll_vers_nm(j)
    x, y = coordonnees(n)
    r, theta = 2 * np.hypot(x, y), np.arctan2(y, x)
    radial = sum((-1) ** k * factorial(ordre - k)
                 / (factorial(k) * factorial((ordre + abs(m)) // 2 - k) * factorial((ordre - abs(m)) // 2 - k))
                 * r ** (ordre - 2 * k) for k in range((ordre - abs(m)) // 2 + 1))
    if m == 0:
        carte = np.sqrt(ordre + 1) * radial
    elif m > 0:
        carte = np.sqrt(2 * (ordre + 1)) * radial * np.cos(m * theta)
    else:
        carte = np.sqrt(2 * (ordre + 1)) * radial * np.sin(-m * theta)
    return carte * pupille(n)


@lru_cache
def _projecteur(modes, n=config.N_PUP):
    """The pseudo-inverse of the Zernike `modes` (tuple of Noll indices) on the pupil."""
    dedans = pupille(n) > 0
    base = np.stack([zernike(j, n)[dedans] for j in modes], 1)
    return _figer(np.linalg.pinv(base)), _figer(base)


def projeter(carte, modes, n=config.N_PUP):
    """The coefficients (nm rms) of the Zernike `modes` in the map, by least squares."""
    projecteur, _ = _projecteur(tuple(modes), n)
    return projecteur @ carte[pupille(n) > 0]


def sans_modes(carte, modes, n=config.N_PUP):
    """The map without the Zernike `modes` (least squares on the pupil), zero outside."""
    projecteur, base = _projecteur(tuple(modes), n)
    dedans = pupille(n) > 0
    valeurs = carte[dedans]
    sortie = np.zeros_like(carte)
    sortie[dedans] = valeurs - base @ (projecteur @ valeurs)
    return sortie


def sans_piston_tip_tilt(carte, n=config.N_PUP):
    """The map without piston or tip/tilt (least squares on the pupil), zero outside."""
    return sans_modes(carte, (1, 2, 3), n)


def rms(carte, n=config.N_PUP):
    """The rms, piston and tip/tilt removed, read on the pupil."""
    return float(np.std(sans_piston_tip_tilt(carte, n)[zone(n)]))


def ecran(rms_nm, exposant=2.0, f_min=1.0, f_max=None, graine=0, n=config.N_PUP):
    """A random phase screen, PSD in f^−exposant between f_min and f_max c/p.

    Drawn on a grid twice as large (no visible periodicity), piston and
    tip/tilt removed, scaled to `rms_nm` on the pupil.
    """
    rng = np.random.default_rng(graine)
    frequences = np.fft.fftfreq(2 * n) * n
    f = np.hypot(*np.meshgrid(frequences, frequences, indexing='ij'))
    f_max = n / 2.0 if f_max is None else f_max
    dans_bande = (f >= f_min) & (f <= f_max)
    amplitude = np.where(dans_bande, np.where(f > 0, f, 1.0) ** (-exposant / 2.0), 0.0)
    bruit = rng.normal(size=f.shape) + 1j * rng.normal(size=f.shape)
    carte = np.real(np.fft.ifft2(bruit * amplitude))[:n, :n]
    carte = sans_piston_tip_tilt(carte, n)
    return carte * rms_nm / np.std(carte[zone(n)])
