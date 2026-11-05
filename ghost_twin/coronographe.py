# -*- coding: utf-8 -*-
"""
GHOST's classical Lyot coronagraph: an opaque focal-plane mask of 4 λ/D, a Lyot stop of 0.876 D.

    E_lyot = E − FT⁻¹[M·FT(E)]       (Babinet: subtract what the mask blocks)
    E_image = FT[L · E_lyot]

The subtracted term only lives inside the mask, hence a small, very fine focal
grid for it. Shifted focal-plane mask: the phase of `optique.phase_masque_nm`
in front, its opposite behind, which falls on the Lyot stop.

Contrast: |E|² over the peak of the PSF without the focal-plane mask, Lyot stop
in place (on the bench, the mask is removed and the Lyot stop stays), without
aberration. It is a constant: it does not depend on the phase.

The dark hole: a half annulus shifted off the axis (darkhole.py), an annulus, or
the bench rectangle (bench_dh.make_dh_mask, 'rect' and 'rectfull').
"""
from functools import lru_cache

import numpy as np

from . import config, optique


@lru_cache
def _matrices(n=config.N_PUP):
    """The MFTs to the focal-plane mask (fine) and to the science image (Q px/λD)."""
    pas_masque = config.FPM_DIAM_LD / config.PX_MASQUE
    n_bloc = config.PX_MASQUE + 2
    vers_masque = optique._figer(optique.matrice_mft(n, n_bloc, pas_masque))
    masque = optique._figer(optique.disque(n_bloc, config.PX_MASQUE))
    vers_image = optique._figer(optique.matrice_mft(n, config.N_FOYER, 1.0 / config.Q))
    return vers_masque, masque, pas_masque, vers_image


@lru_cache
def lyot(decalage=config.DecalageLyot(), n=config.N_PUP):
    """The Lyot stop, possibly shifted, on the pupil grid."""
    return optique._figer(optique.disque(n, config.LYOT_RATIO * n, decalage.dx * n, decalage.dy * n))


@lru_cache
def pic(n=config.N_PUP):
    """The peak of the PSF without the focal-plane mask, nominal Lyot stop, without aberration."""
    *_, vers_image = _matrices(n)
    champ = optique.vers_foyer(optique.pupille(n) * lyot(n=n), vers_image)
    return float(np.max(np.abs(champ) ** 2))


def propager(champ_pupille, banc=config.Banc(), n=config.N_PUP):
    """The field in the science image, as the square root of contrast: linear in champ_pupille."""
    vers_masque, masque, pas_masque, vers_image = _matrices(n)
    devant = np.exp(1j * optique.phase_rad(optique.phase_masque_nm(banc.fpm, n)))
    champ = champ_pupille * devant
    champ_lyot = champ - optique.vers_pupille(masque * optique.vers_foyer(champ, vers_masque),
                                              vers_masque, pas_masque)
    champ_lyot = champ_lyot * devant.conj() * lyot(banc.lyot, n)
    return optique.vers_foyer(champ_lyot, vers_image) / np.sqrt(pic(n))


def champ(phase_nm, banc=config.Banc(), n=config.N_PUP):
    """The coronagraphic field (N_FOYER², complex) for a phase in nm."""
    return propager(optique.pupille(n) * np.exp(1j * optique.phase_rad(phase_nm)), banc, n)


def _log10(image_contraste, plancher=1e-12):
    """log10 of the image, pixels below `plancher` raised to the floor (no −inf)."""
    return np.log10(np.clip(image_contraste, plancher, None))


def image(phase_nm, banc=config.Banc(), n=config.N_PUP, logscale=False):
    """The coronagraphic image, in contrast; logscale=True returns it in log10."""
    sortie = np.abs(champ(phase_nm, banc, n)) ** 2
    return _log10(sortie) if logscale else sortie


def psf(phase_nm, banc=config.Banc(), n=config.N_PUP, logscale=False):
    """The image without the focal-plane mask, Lyot stop in place, in contrast (peak 1 without aberration)."""
    *_, vers_image = _matrices(n)
    champ_lyot = optique.pupille(n) * np.exp(1j * optique.phase_rad(phase_nm)) * lyot(banc.lyot, n)
    sortie = np.abs(optique.vers_foyer(champ_lyot, vers_image)) ** 2 / pic(n)
    return _log10(sortie) if logscale else sortie


def coordonnees_foyer():
    """u, v in λ/D on the science image, (0, 0) on the central pixel."""
    milieu = (config.N_FOYER - 1) / 2.0
    v, u = (np.mgrid[:config.N_FOYER, :config.N_FOYER] - milieu) / config.Q
    return u, v


def zone(r_in=config.R_IN, r_out=config.R_OUT, forme='demi', decalage_axe=config.DECALAGE_AXE):
    """The dark hole, a boolean mask on the science image.

    forme:
        'demi'     r_in ≤ r ≤ r_out and u > decalage_axe (the default of darkhole.py)
        'anneau'   r_in ≤ r ≤ r_out
        'rect'     r_in ≤ u ≤ r_out and |v| ≤ r_out (the bench rectangle)
        'rectfull' the same rectangle, on both sides: |u| in [r_in, r_out]

    A phase-only DM creates conjugate speckles: digging at (u, v) lights up
    (−u, −v). The half annulus and 'rect' can be dug; the annulus and 'rectfull'
    hit the coronagraph leak, which lies in the other quadrature.
    """
    u, v = coordonnees_foyer()
    r = np.hypot(u, v)
    if forme == 'demi':
        return (r >= r_in) & (r <= r_out) & (u > decalage_axe)
    if forme == 'anneau':
        return (r >= r_in) & (r <= r_out)
    if forme in ('rect', 'rectfull'):
        du = np.abs(u) if forme == 'rectfull' else u
        return (du >= r_in) & (du <= r_out) & (np.abs(v) <= r_out)
    raise ValueError("forme: 'demi', 'anneau', 'rect' or 'rectfull'")


def contraste(image_contraste, zone_):
    """The mean contrast over the zone."""
    return float(np.mean(image_contraste[zone_]))


def contraste_radial(image_contraste, r_in=0.0, r_out=config.DEMI_CHAMP_LD, pas=0.25):
    """The contrast profile: the mean contrast of full annuli `pas` λ/D wide.

    Returns (radii, contrasts), two arrays (n_annuli,): the middle of each
    annulus in λ/D, and its mean contrast (nan if empty).
    """
    u, v = coordonnees_foyer()
    r = np.hypot(u, v)
    bords = np.arange(r_in, r_out, pas)
    contrastes = [float(np.mean(image_contraste[(r >= a) & (r < a + pas)]))
                  if np.any((r >= a) & (r < a + pas)) else np.nan for a in bords]
    return bords + pas / 2, np.array(contrastes)


def gain(image_reference, image_contraste, zone_):
    """The contrast gain over the zone: contrast of the reference / contrast of the image."""
    return contraste(image_reference, zone_) / contraste(image_contraste, zone_)
