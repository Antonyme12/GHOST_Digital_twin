# -*- coding: utf-8 -*-
"""
GHOST's classical Lyot coronagraph: an opaque focal-plane mask of 4 λ/D, a Lyot stop of 0.876 D
(the hexagonal stop measured on the bench, or an ideal disc: Bench(lyot='circ')).

    E_lyot = E − FT⁻¹[M·FT(E)]       (Babinet: subtract what the mask blocks)
    E_image = FT[L · E_lyot]

The subtracted term only lives inside the mask, hence a small, very fine focal
grid for it. Shifted focal-plane mask: the phase of `optics.mask_phase_nm`
in front, its opposite behind, which falls on the Lyot stop.

Contrast: |E|² over the peak of the PSF without the focal-plane mask, Lyot stop
in place (on the bench, the mask is removed and the Lyot stop stays), without
aberration. It is a constant: it does not depend on the phase.

The dark hole: a half annulus shifted off the axis (darkhole.py), an annulus, or
the bench rectangle (bench_dh.make_dh_mask, 'rect' and 'rectfull').
"""
from functools import lru_cache

import numpy as np

from . import config, optics, pupil


@lru_cache
def _matrices(n=config.N_PUP):
    """The MFTs to the focal-plane mask (fine) and to the science image (Q px/λD)."""
    mask_step = config.FPM_DIAM_LD / config.MASK_PX
    n_block = config.MASK_PX + 2
    to_mask = optics._freeze(optics.mft_matrix(n, n_block, mask_step))
    mask = optics._freeze(optics.disk(n_block, config.MASK_PX))
    to_image = optics._freeze(optics.mft_matrix(n, config.N_FOCAL, 1.0 / config.Q))
    return to_mask, mask, mask_step, to_image


@lru_cache
def _measured_lyot():
    """The real stop as the camera saw it: binary mask, pupil centre (x, y) and pupil diameter, in camera px."""
    data = np.load(config.LYOT_FILE)
    return optics._freeze(data['mask'].astype(float)), tuple(data['pupil_center_px']), float(data['pupil_diameter_px'])


@lru_cache
def lyot(shape=config.Bench().lyot, offset=config.LyotOffset(), n=config.N_PUP, oversample=8):
    """The Lyot stop on the pupil grid: shape 'real' (measured) or 'circ' (disc of LYOT_RATIO D), shifted by `offset`.

    'real' resamples the camera mask onto the pupil grid, the pupil of the camera
    image (LYOT_FILE) on the pupil of the twin. Each pixel is the fraction of its
    area inside the stop, as optics.disk does for the disc.
    """
    if shape == 'circ':
        return optics._freeze(optics.disk(n, config.LYOT_RATIO * n, offset.dx * n, offset.dy * n))
    if shape != 'real':
        raise ValueError(f"lyot shape {shape!r}: 'circ' or 'real'")
    mask, (center_x, center_y), diameter_px = _measured_lyot()
    positions = ((np.arange(n * oversample) + 0.5) / oversample - 0.5 - (n - 1) / 2.0) / n   # in D
    rows = np.rint(center_y + (positions - offset.dy) * diameter_px).astype(int)          # nearest camera px
    cols = np.rint(center_x + (positions - offset.dx) * diameter_px).astype(int)
    padded = np.pad(mask, 1)                                     # outside the camera image: 0
    rows = np.clip(rows + 1, 0, padded.shape[0] - 1)
    cols = np.clip(cols + 1, 0, padded.shape[1] - 1)
    fine = padded[np.ix_(rows, cols)]
    return optics._freeze(fine.reshape(n, oversample, n, oversample).mean(axis=(1, 3)))


@lru_cache
def peak(shape=config.Bench().lyot, n=config.N_PUP, entrance='disc'):
    """The peak of the PSF without the focal-plane mask, Lyot stop of this shape at its nominal place, without aberration.

    entrance: the entrance pupil, as Bench.pupil ('disc', 'elt_symmetric' or 'elt_asymmetric')
    """
    *_, to_image = _matrices(n)
    e = optics.to_focal(pupil.entrance(entrance, n) * lyot(shape, n=n), to_image)
    return float(np.max(np.abs(e) ** 2))


def propagate(pupil_field, bench=config.Bench(), n=config.N_PUP):
    """The field in the science image, as the square root of contrast: linear in pupil_field."""
    to_mask, mask, mask_step, to_image = _matrices(n)
    in_front = np.exp(1j * optics.phase_rad(optics.mask_phase_nm(bench.fpm, n)))
    e = pupil_field * in_front
    lyot_field = e - optics.to_pupil(mask * optics.to_focal(e, to_mask), to_mask, mask_step)
    lyot_field = lyot_field * in_front.conj() * lyot(bench.lyot, bench.lyot_offset, n)
    return optics.to_focal(lyot_field, to_image) / np.sqrt(peak(bench.lyot, n, bench.pupil))


def field(phase_nm, bench=config.Bench(), n=config.N_PUP):
    """The coronagraphic field (N_FOCAL², complex) for a phase in nm."""
    return propagate(pupil.entrance(bench.pupil, n) * np.exp(1j * optics.phase_rad(phase_nm)), bench, n)


def _log10(contrast_image, floor=1e-12):
    """log10 of the image, pixels below `floor` raised to the floor (no −inf)."""
    return np.log10(np.clip(contrast_image, floor, None))


def image(phase_nm, bench=config.Bench(), n=config.N_PUP, logscale=False):
    """The coronagraphic image, in contrast; logscale=True returns it in log10."""
    result = np.abs(field(phase_nm, bench, n)) ** 2
    return _log10(result) if logscale else result


def psf(phase_nm, bench=config.Bench(), n=config.N_PUP, logscale=False):
    """The image without the focal-plane mask, Lyot stop in place, in contrast (peak 1 without aberration)."""
    *_, to_image = _matrices(n)
    lyot_field = pupil.entrance(bench.pupil, n) * np.exp(1j * optics.phase_rad(phase_nm)) * lyot(bench.lyot, bench.lyot_offset, n)
    result = np.abs(optics.to_focal(lyot_field, to_image)) ** 2 / peak(bench.lyot, n, bench.pupil)
    return _log10(result) if logscale else result


def focal_coordinates():
    """u, v in λ/D on the science image, (0, 0) on the central pixel."""
    middle = (config.N_FOCAL - 1) / 2.0
    v, u = (np.mgrid[:config.N_FOCAL, :config.N_FOCAL] - middle) / config.Q
    return u, v


def zone(r_in=config.R_IN, r_out=config.R_OUT, shape='half', axis_offset=config.AXIS_OFFSET):
    """The dark hole, a boolean mask on the science image.

    shape:
        'half'     r_in ≤ r ≤ r_out and u > axis_offset (the default of darkhole.py)
        'annulus'  r_in ≤ r ≤ r_out
        'rect'     r_in ≤ u ≤ r_out and |v| ≤ r_out (the bench rectangle)
        'rectfull' the same rectangle, on both sides: |u| in [r_in, r_out]

    A phase-only DM creates conjugate speckles: digging at (u, v) lights up
    (−u, −v). The half annulus and 'rect' can be dug; the annulus and 'rectfull'
    hit the coronagraph leak, which lies in the other quadrature.
    """
    u, v = focal_coordinates()
    r = np.hypot(u, v)
    if shape == 'half':
        return (r >= r_in) & (r <= r_out) & (u > axis_offset)
    if shape == 'annulus':
        return (r >= r_in) & (r <= r_out)
    if shape in ('rect', 'rectfull'):
        du = np.abs(u) if shape == 'rectfull' else u
        return (du >= r_in) & (du <= r_out) & (np.abs(v) <= r_out)
    raise ValueError("shape: 'half', 'annulus', 'rect' or 'rectfull'")


def contrast(contrast_image, zone_):
    """The mean contrast over the zone."""
    return float(np.mean(contrast_image[zone_]))


def radial_contrast(contrast_image, r_in=0.0, r_out=config.HALF_FIELD_LD, step=0.25, half=False):
    """The contrast profile: the mean contrast of annuli `step` λ/D wide.

    half: False reads full annuli; True only their side of the dark hole (u > AXIS_OFFSET).
          A half dark hole hardly shows on full annuli: the other half is not dug.
    Returns (radii, contrasts), two arrays (n_annuli,): the middle of each
    annulus in λ/D, and its mean contrast (nan if empty).
    """
    u, v = focal_coordinates()
    r = np.hypot(u, v)
    side = u > config.AXIS_OFFSET if half else np.ones(r.shape, dtype=bool)    # the pixels that count
    edges = np.arange(r_in, r_out, step)                         # the inner radius of each annulus
    contrasts = []
    for a in edges:
        ring = (r >= a) & (r < a + step) & side                  # the pixels of this annulus
        contrasts.append(float(np.mean(contrast_image[ring])) if np.any(ring) else np.nan)
    return edges + step / 2, np.array(contrasts)


def gain(reference_image, contrast_image, zone_):
    """The contrast gain over the zone: contrast of the reference / contrast of the image."""
    return contrast(reference_image, zone_) / contrast(contrast_image, zone_)
