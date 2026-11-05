# -*- coding: utf-8 -*-
"""
The constants of GHOST in its dark-hole configuration, and the defaults of its elements.

Every number that comes from the bench is here, with its source. The other
modules hard-code none. Sources: ghost_pkg/src/ghost/model.py (the HCIPy
twin), PO4NCPA3 (the bench code), detector.py.
"""
from dataclasses import dataclass
from pathlib import Path

RACINE = Path(__file__).resolve().parents[1]     # the repository root, above ghost_twin/
DONNEES = RACINE / 'donnees'                     # the bench DM: influence functions, coordinates, flat
RESULTATS = RACINE / 'resultats'                 # the figures (plot=True), kept out of the repository: see .gitignore

# --- the source and the focus of the mask ------------------------------------
LAMBDA = 770e-9                          # m, the bench sLED (model.WAVELENGTH_PHYS)
F_RATIO = 22.4                           # the focal ratio at the focal-plane mask (ghost_lyot_design.docx)
LAMBDA_F_UM = LAMBDA * F_RATIO * 1e6     # 17.25 µm: one λ/D in the mask plane

# --- the classical Lyot coronagraph ------------------------------------------
FPM_DIAM_LD = 4.0                        # λ/D, the centre mask of the 3x3 wheel (69 µm), identified on 31/07
LYOT_RATIO = 0.876                       # Lyot stop diameter over the pupil diameter, measured on 30/06

# --- the grids ----------------------------------------------------------------
N_PUP = 256                              # px across the pupil diameter (model.N_PUP_PX)
Q = 4                                    # px per λ/D in the science image (bench: 3.99 at 770 nm)
DEMI_CHAMP_LD = 20                       # λ/D, the half-width of the science image (model.NUM_AIRY)
N_FOYER = 2 * int(round(DEMI_CHAMP_LD * Q)) + 1    # 161 px
PX_MASQUE = 128                          # px across the focal-plane mask (the fine Babinet grid)

# --- the DM: BMC 492 (24x24, 492 actuators) ------------------------------------
N_ACT = 24                               # actuators per side
ACT_PUPILLE = 18.55                      # actuators across the beam diameter, measured on 17/07
CENTRE_GRILLE = 11.5                     # the centre of the 0..23 grid (bench_modes.fourier_mode_492)
SIGMA_GAUSS = 0.55                       # σ of the Gaussians, in actuator pitches (Jalo's convention)
SEUIL_ACTIONNEUR = 0.1                   # keep the influence functions peaking above 0.1: 484 actuators
FICHIER_IF = DONNEES / 'ifun_bmc492_92x92.fits'
FICHIER_COORD = DONNEES / 'dm_coord.mat'
FICHIER_PLAT = DONNEES / '25CW019#039_FLAT_MAP_COMMANDS.txt'

# --- the bench units ------------------------------------------------------------
#     The bench drives the DM in voltage, from 0 to 1. The twin drives it in nm of OPD.
NM_PAR_UNITE = 1860.0                    # nm of OPD per command unit (export_bench.DM_CMD_TO_UM = 1.86,
                                         # fitted on 04/08; 1.69 before; degenerate with the normalisation)
SONDE_UNITES = 0.01                      # the typical amplitude of a probe on the bench
MODE_UNITES = 0.001                      # the typical amplitude of a calibration mode on the bench

#     The deflection law of the BMC 492-C S/N 25CW019#039 (vendor data sheet, p. 4,
#     "Command versus Deflection"): deflection goes as V², the response depends on the flat.
COURBE_COMMANDE = tuple(k / 10 for k in range(11))
COURBE_REGION_NM = (0, 27, 103, 231, 404, 602, 815, 1028, 1243, 1464, 1694)
COURBE_ACTIONNEUR_NM = (0, 10, 41, 91, 170, 266, 387, 526, 682, 851, 1030)

# --- the static aberration, default values (sim_config.py) ---------------------
STATIQUE_RMS_NM = 40.0
STATIQUE_EXPOSANT = 2.5                  # PSD in f^-2.5
STATIQUE_GRAINE = 1000

# --- the dark hole, default values (darkhole.py) --------------------------------
R_IN, R_OUT = 3.0, 5.0                   # λ/D
DECALAGE_AXE = 1.0                       # λ/D: the half annulus stops at u > 1
BORD_MODES = 1.0                         # c/p on either side of the dark hole for the modes (bench_iefc)
ROLLOFF_SIGMA = 8.5                      # c/p, the measured roll-off of the influence functions (04/08)
RCOND = 1e-2                             # Tikhonov, relative to the largest singular value
GAIN = 0.5                               # the bench loop gain (bench_iefc.iefc_step)


@dataclass(frozen=True)
class Decalage:
    """The displacement of the focal-plane mask from the nominal focus.

    dx_um, dy_um: in the mask plane, in µm (one λ/D is 17.25 µm).
    dz_mm: along the axis, in mm, positive when the mask moves away from the pupil.
    """
    dx_um: float = 0.0
    dy_um: float = 0.0
    dz_mm: float = 0.0


@dataclass(frozen=True)
class DecalageLyot:
    """The displacement of the Lyot stop, as a fraction of the pupil diameter."""
    dx: float = 0.0
    dy: float = 0.0


@dataclass(frozen=True)
class Misregistration:
    """The DM as seen from the pupil: rotation, translation, magnification.

    rotation_deg: rotation of the actuator grid about the pupil centre
    dx, dy      : translation, as a fraction of the pupil diameter
    echelle_x, echelle_y: magnification of the grid (1: 18.55 actuators across the pupil)
    """
    rotation_deg: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    echelle_x: float = 1.0
    echelle_y: float = 1.0


@dataclass(frozen=True)
class Banc:
    """The DM and where the masks are. Banc(): the measured DM, everything in place.

    dm: 'reel' (the measured influence functions of the BMC 492) or 'gauss'
    """
    dm: str = 'reel'
    misregistration: Misregistration = Misregistration()
    fpm: Decalage = Decalage()
    lyot: DecalageLyot = DecalageLyot()
