# -*- coding: utf-8 -*-
"""
The bench DM: the BMC 492, a 24x24 grid without its corners, of which 484 actuators are kept.

    map_nm = Σ_k command_k · IF_k(x, y)        (command in nm of OPD at the peak of each IF)


Two kinds of influence functions, chosen by Bench.dm:
    'real'  : the measured cube (data/ifun_bmc492_92x92.fits), resampled on the pupil;
    'gauss' : Gaussians of σ = 0.55 pitch, peaking at 1.

Both are placed at the same spot, the bench grid (bench_modes.fourier_mode_492):

    x = (gx − 11.5) / 18.55 D,   y = (gy − 11.5) / 18.55 D,

then moved by the misregistration. A Fourier mode built as on the bench thus
puts its speckle at f λ/D for both DMs.

The cube(if file) has 3.95 px per actuator pitch (centroids of the 484 influence
functions), not 92/24 = 3.83: it is placed by its centroids, not by its size.
The former twin (ghost_pkg, build_dm_real) stretched it over 24 pitches, that
is 18.0 actuators across the pupil instead of 18.55.

The command is a vector of 484 nm of OPD, in the bench order (dm_coord.mat,
restricted to the kept actuators: `active_actuators()`).
"""
from functools import lru_cache

import numpy as np
from scipy import sparse    #stock a matrix full of 0 without using memory
#Since the influence matrix is huge and full of 0 ( the actuatiors don't have an ipact everywhere)
from scipy.interpolate import PchipInterpolator
# i did't had acces to the python curve of the V=f(microm) DM's law, only the pdf
# So i took several points on it and used PchipInterpolator to interpolate 

from ghost_twin import config, optics


#Before going in the coddes, i want to clarify a bit about the influence matrix of the DM
# The influence matrix of the DM named B is coded thanks to the .fits file of the influence function
# Why do we need it?
# Because if we put a command (484sized vector) ion the DM we want to know (and to simulate) the reel effect on the wavefront
# Dimension of B: (65 536, 484)
# So We have exactly 65 536*484= 31 719 424 coefficients which are mainly 0
#that's why  i used the module sparse from spicy
# each line is one pixel of the pupil of the DM (256*256) ( i choose thius number)
# Each coulm is an actuators





# ------------------------------------------------------------ the bench grid
@lru_cache
def bench_grid():
    """(gx, gy), the integer positions 0..23 of the 492 actuators, in the order of the bench vector."""
    from scipy.io import loadmat
    coord = loadmat(config.COORD_FILE)
    gx = np.asarray(coord['x']).ravel().astype(int)
    gy = np.asarray(coord['y']).ravel().astype(int)
    return optics._freeze(gx), optics._freeze(gy)


@lru_cache
def _cube():
    """The cube of measured influence functions (492, 92, 92), put back in the bench order. Lot of struggle with this

    The cube scans the DM transposed with respect to dm_coord.mat (measured on
    18/07, ghost_pkg twin._to_bench_order): bench actuator b, at (gx_b, gy_b), is
    the cube slice k such that (gx_k, gy_k) = (gy_b, gx_b). After this
    reordering, the peak of slice b is at a column ∝ gx_b and a row ∝ gy_b.
    """
    from astropy.io import fits
    cube = fits.getdata(config.IF_FILE).astype(float)
    gx, gy = bench_grid()
    index = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(gx, gy))}
    slices = np.array([index[(int(b), int(a))] for a, b in zip(gx, gy)])
    return optics._freeze(cube[slices])


@lru_cache
def active_actuators():
    """The indices (0..491, bench order) of the kept actuators: measured IF peak > 0.1. 484 of them."""
    peaks = _cube().reshape(len(_cube()), -1).max(axis=1)
    return optics._freeze(np.flatnonzero(peaks > config.ACTUATOR_THRESHOLD))


def n_actuators():
    """The number of kept actuators: 484."""
    return len(active_actuators())


@lru_cache
def cube_placement():
    """Where the bench grid falls in the cube: column = ax·gx + bx, row = ay·gy + by.

    Fitted on the centroids of the cores (> 0.3 of the peak) of the IFs, without
    the two outer rows, which the cube cuts. Returns (ax, bx, ay, by) in cube px.
    """
    cube, (gx, gy) = _cube(), bench_grid()
    rows, columns = np.mgrid[:cube.shape[1], :cube.shape[2]]
    k = active_actuators()
    k = k[(gx[k] >= 2) & (gx[k] <= 21) & (gy[k] >= 2) & (gy[k] <= 21)]
    cx, cy = [], []
    for j in k:
        weights = np.where(cube[j] > 0.3 * cube[j].max(), cube[j], 0.0)
        cx.append(np.sum(weights * columns) / weights.sum())
        cy.append(np.sum(weights * rows) / weights.sum())
    ax, bx = np.polyfit(gx[k], cx, 1)
    ay, by = np.polyfit(gy[k], cy, 1)
    return float(ax), float(bx), float(ay), float(by)


# -------------------------------------------------------------- the positions
def normalized_positions():
    """(xn, yn) of the kept actuators on the bench grid, in D: (g − 11.5)/18.55."""
    gx, gy = bench_grid()
    k = active_actuators()
    return ((gx[k] - config.GRID_CENTER) / config.ACT_PUPIL,
            (gy[k] - config.GRID_CENTER) / config.ACT_PUPIL)

#---------------------------------- Computing the reel pos of actuators with misregistration -------------------

def _dm_to_pupil(xn, yn, misreg):
    """A position on the DM (in D, bench grid) to the pupil: magnification, rotation, translation."""
    t = np.deg2rad(misreg.rotation_deg)
    x, y = misreg.scale_x * xn, misreg.scale_y * yn
    return np.cos(t) * x - np.sin(t) * y + misreg.dx, np.sin(t) * x + np.cos(t) * y + misreg.dy


def _pupil_to_dm(x, y, misreg):
    """The inverse of `_dm_to_pupil`."""
    t = np.deg2rad(misreg.rotation_deg)
    x, y = x - misreg.dx, y - misreg.dy
    return ((np.cos(t) * x + np.sin(t) * y) / misreg.scale_x,
            (-np.sin(t) * x + np.cos(t) * y) / misreg.scale_y)
#----------------------------------------------------------------------------------------------------------------
def positions(misreg=config.Misregistration()):
    """(x, y) in D of the kept actuators, seen from the pupil."""
    return _dm_to_pupil(*normalized_positions(), misreg)


# --------------------------------------------------- the influence matrix

################################ THIS IS WHERE I NEED TO BE 1000000000000000000000% sure
@lru_cache
def influence_matrix(dm_type='real', misreg=config.Misregistration(), n=config.N_PUP):
    """The influence matrix B (n², n_act), sparse: the map is B @ command.

    Each IF is computed only in a window of 3 pitches around its actuator (the
    measured IF vanishes at 2.5 pitches) and inside the pupil, where only the
    phase matters.
    """
    x, y = optics.coordinates(n)
    inside = optics.pupil(n) > 0
    pitch_px = n / config.ACT_PUPIL * min(misreg.scale_x, misreg.scale_y)
    half = int(np.ceil(3 * pitch_px))
    xa, ya = positions(misreg)
    if dm_type == 'real':
        from scipy.ndimage import map_coordinates
        cube = _cube()
        ax, bx, ay, by = cube_placement()
    elif dm_type != 'gauss':
        raise ValueError("dm_type: 'real' or 'gauss'")
    sigma = config.SIGMA_GAUSS / config.ACT_PUPIL
    xn, yn = normalized_positions()
    rows, columns, values = [], [], []
    for j, (k, xk, yk) in enumerate(zip(active_actuators(), xa, ya)):
        ic = int(round(xk * n + (n - 1) / 2.0))
        il = int(round(yk * n + (n - 1) / 2.0))
        window = (slice(max(il - half, 0), min(il + half + 1, n)),
                  slice(max(ic - half, 0), min(ic + half + 1, n)))
        xd, yd = _pupil_to_dm(x[window], y[window], misreg)     # the pixel, seen on the DM
        if dm_type == 'gauss':
            v = np.exp(-((xd - xn[j]) ** 2 + (yd - yn[j]) ** 2) / (2 * sigma ** 2))
        else:
            gxd = xd * config.ACT_PUPIL + config.GRID_CENTER     # in pitches of the bench grid
            gyd = yd * config.ACT_PUPIL + config.GRID_CENTER
            v = map_coordinates(cube[k], [ay * gyd + by, ax * gxd + bx], order=1, cval=0.0)
        keep = inside[window] & (np.abs(v) > 1e-6)
        li, co = np.nonzero(keep)
        rows.append((li + window[0].start) * n + (co + window[1].start))
        columns.append(np.full(li.size, j))
        values.append(v[keep])
    b = sparse.csc_matrix((np.concatenate(values), (np.concatenate(rows), np.concatenate(columns))),
                          shape=(n * n, len(xa)))
    return b.tocsr()


def opd_map(command, bench=config.Bench(), n=config.N_PUP):
    """The OPD map of the DM in nm (n×n), for a command of n_act nm."""
    return (influence_matrix(bench.dm, bench.misregistration, n) @ np.asarray(command, float)).reshape(n, n)


def influence_function(k, bench=config.Bench(), n=config.N_PUP):
    """The IF of kept actuator k (0..n_act−1) on the pupil, peaking at ~1."""
    return np.asarray(influence_matrix(bench.dm, bench.misregistration, n)[:, k].todense()).reshape(n, n)


# ------------------------------------------------------- the bench units
def bench_flat():
    """The vendor flat (492,), in bench units 0..1 (25CW019#039_FLAT_MAP_COMMANDS.txt)."""
    return np.loadtxt(config.FLAT_FILE)


def to_bench(command):
    """A twin command (n_act nm) as a bench command offset (492, units 0..1), linear."""
    result = np.zeros(len(bench_grid()[0]))
    result[active_actuators()] = np.asarray(command, float) / config.NM_PER_UNIT
    return result


def from_bench(offset_492):
    """A bench command offset (492, units 0..1) as a twin command (n_act nm), linear."""
    return np.asarray(offset_492, float)[active_actuators()] * config.NM_PER_UNIT


_LAWS = {'region': PchipInterpolator(config.CURVE_COMMAND, config.CURVE_REGION_NM),
         'actuator': PchipInterpolator(config.CURVE_COMMAND, config.CURVE_ACTUATOR_NM)}


def from_bench_nonlinear(offset_492, flat=None, curve='region'):
    """Like `from_bench`, with the V² deflection law of the BMC (dm_deflection.command_to_opd).

    The OPD of an actuator depends on the flat it already sits at: d(flat + δ) − d(flat).
    NM_PER_UNIT is fitted on the bench around the flat: it is the mean gain, and
    the law is rescaled to it by its mean slope over the flat.

    Over the flat (0.54 to 0.66), the 'region' curve (the default, as in
    dm_deflection) is almost straight: local gain within ±0.7 %. The 'actuator'
    curve goes as V²: local gain from −7 % to +10 %, and a ±0.01 probe pair leaves
    a 0.19 nm residual. The "−9 % to +12 %" of dm_deflection.py holds for that curve.
    """
    flat = bench_flat() if flat is None else np.asarray(flat, float)
    law = _LAWS[curve]
    offset = np.asarray(offset_492, float)
    deflection = law(np.clip(flat + offset, 0.0, 1.0)) - law(np.clip(flat, 0.0, 1.0))
    mean_slope = np.mean(law.derivative()(flat[active_actuators()]))
    return deflection[active_actuators()] * config.NM_PER_UNIT / mean_slope


# ------------------------------------------------------------- the display
def on_grid(command):
    """The command (n_act,) laid on the 24x24 bench grid, nan where there is no actuator."""
    gx, gy = bench_grid()
    k = active_actuators()
    result = np.full((config.N_ACT, config.N_ACT), np.nan)
    result[gy[k], gx[k]] = command
    return result
