# -*- coding: utf-8 -*-
"""
The bench DM: the BMC 492, a 24x24 grid without its corners, of which 484 actuators are kept.

    map_nm = Σ_k command_k · IF_k(x, y)        (command in nm of OPD at the peak of each IF)

This is GHOST's corrector: where MITHiC corrects with its SLM, GHOST corrects
with this DM, and its SLM only injects aberrations (Etat.slm).

Two kinds of influence functions, chosen by Banc.dm:
    'reel'  : the measured cube (donnees/ifun_bmc492_92x92.fits), resampled on the pupil;
    'gauss' : Gaussians of σ = 0.55 pitch, peaking at 1.

Both are placed at the same spot, the bench grid (bench_modes.fourier_mode_492):

    x = (gx − 11.5) / 18.55 D,   y = (gy − 11.5) / 18.55 D,

then moved by the misregistration. A Fourier mode built as on the bench thus
puts its speckle at f λ/D for both DMs.

The cube has 3.95 px per actuator pitch (centroids of the 484 influence
functions), not 92/24 = 3.83: it is placed by its centroids, not by its size.
The former twin (ghost_pkg, build_dm_real) stretched it over 24 pitches, that
is 18.0 actuators across the pupil instead of 18.55.

The command is a vector of 484 nm of OPD, in the bench order (dm_coord.mat,
restricted to the kept actuators: `actifs()`).
"""
from functools import lru_cache

import numpy as np
from scipy import sparse
from scipy.interpolate import PchipInterpolator

from . import config, optique


# ------------------------------------------------------------ the bench grid
@lru_cache
def grille_banc():
    """(gx, gy), the integer positions 0..23 of the 492 actuators, in the order of the bench vector."""
    from scipy.io import loadmat
    coord = loadmat(config.FICHIER_COORD)
    gx = np.asarray(coord['x']).ravel().astype(int)
    gy = np.asarray(coord['y']).ravel().astype(int)
    return optique._figer(gx), optique._figer(gy)


@lru_cache
def _cube():
    """The cube of measured influence functions (492, 92, 92), put back in the bench order.

    The cube scans the DM transposed with respect to dm_coord.mat (measured on
    18/07, ghost_pkg twin._to_bench_order): bench actuator b, at (gx_b, gy_b), is
    the cube slice k such that (gx_k, gy_k) = (gy_b, gx_b). After this
    reordering, the peak of slice b is at a column ∝ gx_b and a row ∝ gy_b.
    """
    from astropy.io import fits
    cube = fits.getdata(config.FICHIER_IF).astype(float)
    gx, gy = grille_banc()
    indice = {(int(a), int(b)): k for k, (a, b) in enumerate(zip(gx, gy))}
    tranche = np.array([indice[(int(b), int(a))] for a, b in zip(gx, gy)])
    return optique._figer(cube[tranche])


@lru_cache
def actifs():
    """The indices (0..491, bench order) of the kept actuators: measured IF peak > 0.1. 484 of them."""
    pics = _cube().reshape(len(_cube()), -1).max(axis=1)
    return optique._figer(np.flatnonzero(pics > config.SEUIL_ACTIONNEUR))


def n_actionneurs():
    """The number of kept actuators: 484."""
    return len(actifs())


@lru_cache
def placement_cube():
    """Where the bench grid falls in the cube: column = ax·gx + bx, row = ay·gy + by.

    Fitted on the centroids of the cores (> 0.3 of the peak) of the IFs, without
    the two outer rows, which the cube cuts. Returns (ax, bx, ay, by) in cube px.
    """
    cube, (gx, gy) = _cube(), grille_banc()
    lignes, colonnes = np.mgrid[:cube.shape[1], :cube.shape[2]]
    k = actifs()
    k = k[(gx[k] >= 2) & (gx[k] <= 21) & (gy[k] >= 2) & (gy[k] <= 21)]
    cx, cy = [], []
    for j in k:
        poids = np.where(cube[j] > 0.3 * cube[j].max(), cube[j], 0.0)
        cx.append(np.sum(poids * colonnes) / poids.sum())
        cy.append(np.sum(poids * lignes) / poids.sum())
    ax, bx = np.polyfit(gx[k], cx, 1)
    ay, by = np.polyfit(gy[k], cy, 1)
    return float(ax), float(bx), float(ay), float(by)


# -------------------------------------------------------------- the positions
def normalisees():
    """(xn, yn) of the kept actuators on the bench grid, in D: (g − 11.5)/18.55."""
    gx, gy = grille_banc()
    k = actifs()
    return ((gx[k] - config.CENTRE_GRILLE) / config.ACT_PUPILLE,
            (gy[k] - config.CENTRE_GRILLE) / config.ACT_PUPILLE)


def _dm_vers_pupille(xn, yn, misreg):
    """A position on the DM (in D, bench grid) to the pupil: magnification, rotation, translation."""
    t = np.deg2rad(misreg.rotation_deg)
    x, y = misreg.echelle_x * xn, misreg.echelle_y * yn
    return np.cos(t) * x - np.sin(t) * y + misreg.dx, np.sin(t) * x + np.cos(t) * y + misreg.dy


def _pupille_vers_dm(x, y, misreg):
    """The inverse of `_dm_vers_pupille`."""
    t = np.deg2rad(misreg.rotation_deg)
    x, y = x - misreg.dx, y - misreg.dy
    return ((np.cos(t) * x + np.sin(t) * y) / misreg.echelle_x,
            (-np.sin(t) * x + np.cos(t) * y) / misreg.echelle_y)


def positions(misreg=config.Misregistration()):
    """(x, y) in D of the kept actuators, seen from the pupil."""
    return _dm_vers_pupille(*normalisees(), misreg)


# --------------------------------------------------- the influence matrix
@lru_cache
def matrice(type_dm='reel', misreg=config.Misregistration(), n=config.N_PUP):
    """The influence matrix B (n², n_act), sparse: the map is B @ command.

    Each IF is computed only in a window of 3 pitches around its actuator (the
    measured IF vanishes at 2.5 pitches) and inside the pupil, where only the
    phase matters.
    """
    x, y = optique.coordonnees(n)
    dedans = optique.pupille(n) > 0
    pas_px = n / config.ACT_PUPILLE * min(misreg.echelle_x, misreg.echelle_y)
    demi = int(np.ceil(3 * pas_px))
    xa, ya = positions(misreg)
    if type_dm == 'reel':
        from scipy.ndimage import map_coordinates
        cube = _cube()
        ax, bx, ay, by = placement_cube()
    elif type_dm != 'gauss':
        raise ValueError("type_dm: 'reel' or 'gauss'")
    sigma = config.SIGMA_GAUSS / config.ACT_PUPILLE
    xn, yn = normalisees()
    lignes, colonnes, valeurs = [], [], []
    for j, (k, xk, yk) in enumerate(zip(actifs(), xa, ya)):
        ic = int(round(xk * n + (n - 1) / 2.0))
        il = int(round(yk * n + (n - 1) / 2.0))
        fenetre = (slice(max(il - demi, 0), min(il + demi + 1, n)),
                   slice(max(ic - demi, 0), min(ic + demi + 1, n)))
        xd, yd = _pupille_vers_dm(x[fenetre], y[fenetre], misreg)     # the pixel, seen on the DM
        if type_dm == 'gauss':
            v = np.exp(-((xd - xn[j]) ** 2 + (yd - yn[j]) ** 2) / (2 * sigma ** 2))
        else:
            gxd = xd * config.ACT_PUPILLE + config.CENTRE_GRILLE      # in pitches of the bench grid
            gyd = yd * config.ACT_PUPILLE + config.CENTRE_GRILLE
            v = map_coordinates(cube[k], [ay * gyd + by, ax * gxd + bx], order=1, cval=0.0)
        garde = dedans[fenetre] & (np.abs(v) > 1e-6)
        li, co = np.nonzero(garde)
        lignes.append((li + fenetre[0].start) * n + (co + fenetre[1].start))
        colonnes.append(np.full(li.size, j))
        valeurs.append(v[garde])
    b = sparse.csc_matrix((np.concatenate(valeurs), (np.concatenate(lignes), np.concatenate(colonnes))),
                          shape=(n * n, len(xa)))
    return b.tocsr()


def carte(commande, banc=config.Banc(), n=config.N_PUP):
    """The OPD map of the DM in nm (n×n), for a command of n_act nm."""
    return (matrice(banc.dm, banc.misregistration, n) @ np.asarray(commande, float)).reshape(n, n)


def fonction_influence(k, banc=config.Banc(), n=config.N_PUP):
    """The IF of kept actuator k (0..n_act−1) on the pupil, peaking at ~1."""
    return np.asarray(matrice(banc.dm, banc.misregistration, n)[:, k].todense()).reshape(n, n)


# ------------------------------------------------------- the bench units
def plat_banc():
    """The vendor flat (492,), in bench units 0..1 (25CW019#039_FLAT_MAP_COMMANDS.txt)."""
    return np.loadtxt(config.FICHIER_PLAT)


def vers_banc(commande):
    """A twin command (n_act nm) as a bench command offset (492, units 0..1), linear."""
    sortie = np.zeros(len(grille_banc()[0]))
    sortie[actifs()] = np.asarray(commande, float) / config.NM_PAR_UNITE
    return sortie


def depuis_banc(ecart_492):
    """A bench command offset (492, units 0..1) as a twin command (n_act nm), linear."""
    return np.asarray(ecart_492, float)[actifs()] * config.NM_PAR_UNITE


_LOIS = {'region': PchipInterpolator(config.COURBE_COMMANDE, config.COURBE_REGION_NM),
         'actionneur': PchipInterpolator(config.COURBE_COMMANDE, config.COURBE_ACTIONNEUR_NM)}


def depuis_banc_non_lineaire(ecart_492, plat=None, courbe='region'):
    """Like `depuis_banc`, with the V² deflection law of the BMC (dm_deflection.command_to_opd).

    The OPD of an actuator depends on the flat it already sits at: d(flat + δ) − d(flat).
    NM_PAR_UNITE is fitted on the bench around the flat: it is the mean gain, and
    the law is rescaled to it by its mean slope over the flat.

    Over the flat (0.54 to 0.66), the 'region' curve (the default, as in
    dm_deflection) is almost straight: local gain within ±0.7 %. The 'actionneur'
    curve goes as V²: local gain from −7 % to +10 %, and a ±0.01 probe pair leaves
    a 0.19 nm residual. The "−9 % to +12 %" of dm_deflection.py holds for that curve.
    """
    plat = plat_banc() if plat is None else np.asarray(plat, float)
    loi = _LOIS[courbe]
    ecart = np.asarray(ecart_492, float)
    deflexion = loi(np.clip(plat + ecart, 0.0, 1.0)) - loi(np.clip(plat, 0.0, 1.0))
    pente_moyenne = np.mean(loi.derivative()(plat[actifs()]))
    return deflexion[actifs()] * config.NM_PAR_UNITE / pente_moyenne


# ------------------------------------------------------------- the display
def sur_la_grille(commande):
    """The command (n_act,) laid on the 24x24 bench grid, nan where there is no actuator."""
    gx, gy = grille_banc()
    k = actifs()
    sortie = np.full((config.N_ACT, config.N_ACT), np.nan)
    sortie[gy[k], gx[k]] = commande
    return sortie
