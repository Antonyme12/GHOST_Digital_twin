# -*- coding: utf-8 -*-
"""
The constants of GHOST in its dark-hole configuration, and the defaults of its elements.

Every number that comes from the bench is in config.ini (at the root of the repository),
with its source; this module reads it once, at import, and gives the values as constants.
The other modules hold no number of their own.

A second file, config_local.ini, can sit next to config.ini: it holds what THIS computer
measured (for instance the peak of the PSF, written by the bench), and its values replace
those of config.ini. It is not sent to GitHub.
"""
import configparser
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]       # the repository root, above ghost_twin/
CONFIG_FILE = ROOT / 'config.ini'
LOCAL_FILE = ROOT / 'config_local.ini'           # what this computer measured; not sent to GitHub (.gitignore)


def read_config(path, local_path=None):
    """The config file as a ConfigParser; ';' starts a comment. The values of `local_path`, if it exists, replace them."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(';',), interpolation=None)
    with open(path, encoding='utf-8') as file:
        parser.read_file(file)
    if local_path is not None and Path(local_path).exists():
        with open(local_path, encoding='utf-8') as file:
            parser.read_file(file)                       # the same keys, measured here: they win
    return parser


def save_local(section, key, value):
    """Writes one measured value in config_local.ini. It replaces the value of config.ini at the next start of Python."""
    parser = configparser.ConfigParser(inline_comment_prefixes=(';',), interpolation=None)
    if LOCAL_FILE.exists():
        with open(LOCAL_FILE, encoding='utf-8') as file:
            parser.read_file(file)                       # keep what was measured before
    if not parser.has_section(section):
        parser.add_section(section)
    parser.set(section, key, str(value))
    with open(LOCAL_FILE, 'w', encoding='utf-8') as file:
        file.write('; config_local.ini: values measured on this computer. They replace those of config.ini.\n')
        file.write('; This file is written by the code (for instance bench.set_peak) and is not sent to GitHub.\n\n')
        parser.write(file)


def number(parser, section, key):
    """A value of the config file: an int if it is written as one, a float otherwise."""
    text = parser.get(section, key)
    try:
        return int(text)
    except ValueError:
        return float(text)


def numbers(parser, section, key):
    """A list of values separated by commas, as a tuple; each one is read like `number`."""
    values = []
    for text in parser.get(section, key).split(','):
        try:
            values.append(int(text))
        except ValueError:
            values.append(float(text))
    return tuple(values)


_ini = read_config(CONFIG_FILE, LOCAL_FILE)

DATA = ROOT / _ini.get('paths', 'data')          # the bench DM: influence functions, coordinates, flat
RESULTS = ROOT / _ini.get('paths', 'results')    # the figures (plot=True), kept out of the repository: see .gitignore

# --- the source and the focus of the mask ------------------------------------
LAMBDA = number(_ini, 'source', 'wavelength_m')                # m, the bench sLED
F_RATIO = number(_ini, 'source', 'f_ratio')                    # the focal ratio at the focal-plane mask
LAMBDA_F_UM = LAMBDA * F_RATIO * 1e6     # 17.25 µm: one λ/D in the mask plane

# --- the classical Lyot coronagraph ------------------------------------------
FPM_DIAM_LD = number(_ini, 'coronagraph', 'fpm_diameter_ld')   # λ/D
LYOT_RATIO = number(_ini, 'coronagraph', 'lyot_ratio')         # Lyot stop diameter over the pupil diameter
LYOT_FILE = DATA / _ini.get('coronagraph', 'lyot_file')        # the real stop, seen by the science camera

# --- the pupils of the ELT, simulation only (pupil.py) --------------------------
ELT_SYMMETRIC_FILE = DATA / _ini.get('pupil', 'elt_symmetric_file')      # the METIS mask, six equal spiders
ELT_ASYMMETRIC_FILE = DATA / _ini.get('pupil', 'elt_asymmetric_file')    # the METIS mask, one wide spider
ELT_DIAMETER = number(_ini, 'pupil', 'elt_diameter')           # beam diameters, the circle around the corners of the mask

# --- the grids ----------------------------------------------------------------
N_PUP = number(_ini, 'grids', 'n_pupil')                       # px across the pupil diameter
Q = number(_ini, 'grids', 'q')                                 # px per λ/D in the science image of the twin
HALF_FIELD_LD = number(_ini, 'grids', 'half_field_ld')         # λ/D, the half-width of the science image
N_FOCAL = 2 * int(round(HALF_FIELD_LD * Q)) + 1    # 161 px
MASK_PX = number(_ini, 'grids', 'mask_px')                     # px across the focal-plane mask

# --- the DM: BMC 492 (24x24, 492 actuators)  ------------------------------------
N_ACT = number(_ini, 'dm', 'n_act')                            # actuators per side
ACT_PUPIL = number(_ini, 'dm', 'act_pupil')                    # actuators across the beam diameter
GRID_CENTER = number(_ini, 'dm', 'grid_center')                # the centre of the 0..23 grid
SIGMA_GAUSS = number(_ini, 'dm', 'sigma_gauss')                # σ of the Gaussians, in actuator pitches
ACTUATOR_THRESHOLD = number(_ini, 'dm', 'actuator_threshold')  # keep the influence functions peaking above it
IF_FILE = DATA / _ini.get('dm', 'if_file')
COORD_FILE = DATA / _ini.get('dm', 'coord_file')
FLAT_FILE = DATA / _ini.get('dm', 'flat_file')

# --- the bench units ------------------------------------------------------------
#     The bench drives the DM in voltage, from 0 to 1. The twin drives it in nm of OPD.
NM_PER_UNIT = number(_ini, 'bench_units', 'nm_per_unit')       # nm of OPD per command unit
PROBE_UNITS = number(_ini, 'bench_units', 'probe_units')       # the typical amplitude of a probe on the bench
MODE_UNITS = number(_ini, 'bench_units', 'mode_units')         # the typical amplitude of a calibration mode
#     The deflection law of the BMC 492-C S/N: deflection goes as V², the response depends on the flat.
CURVE_COMMAND = numbers(_ini, 'bench_units', 'curve_command')
CURVE_REGION_NM = numbers(_ini, 'bench_units', 'curve_region_nm')
CURVE_ACTUATOR_NM = numbers(_ini, 'bench_units', 'curve_actuator_nm')

# --- the static aberration, default values ---------------------------------------
STATIC_RMS_NM = number(_ini, 'static', 'rms_nm')
STATIC_EXPONENT = number(_ini, 'static', 'exponent')           # PSD in f^-exponent
STATIC_SEED = number(_ini, 'static', 'seed')

# --- the dark hole, default values --------------------------------
R_IN = number(_ini, 'dark_hole', 'r_in_ld')                    # λ/D
R_OUT = number(_ini, 'dark_hole', 'r_out_ld')
AXIS_OFFSET = number(_ini, 'dark_hole', 'axis_offset_ld')      # λ/D: the half annulus stops at u > AXIS_OFFSET
MODE_MARGIN = number(_ini, 'dark_hole', 'mode_margin_cpp')     # c/p on either side of the dark hole for the modes
ROLLOFF_SIGMA = number(_ini, 'dark_hole', 'rolloff_sigma_cpp') # c/p, the roll-off of the influence functions
RCOND = number(_ini, 'dark_hole', 'rcond')                     # Tikhonov, relative to the largest singular value
GAIN = number(_ini, 'dark_hole', 'gain')                       # the bench loop gain

# --- the science camera ------------------------------------------------------------
BIAS_ADU = number(_ini, 'science_camera', 'bias_adu')
DARK_ADU_PER_S = number(_ini, 'science_camera', 'dark_adu_per_s')
MAX_ADU = number(_ini, 'science_camera', 'max_adu')            # 16 bits
GAIN_E_PER_ADU = number(_ini, 'science_camera', 'gain_e_per_adu')
READ_ADU = number(_ini, 'science_camera', 'read_adu')          # a single frame
PEAK_ADU_PER_US = number(_ini, 'science_camera', 'peak_adu_per_us')
T_CORO_US = number(_ini, 'science_camera', 't_coro_us')        # a coronagraphic exposure

# --- the real bench -------------------------------------------------------------------
BENCH_Q = number(_ini, 'bench', 'q_px_per_ld')                 # px per λ/D on the science camera
STAR_X = number(_ini, 'bench', 'star_x_px')                    # px on the sensor, where the star falls
STAR_Y = number(_ini, 'bench', 'star_y_px')
CAMERA_SIZE = number(_ini, 'bench', 'camera_size_px')          # px, the window read around the star
FRAMES_PER_IMAGE = number(_ini, 'bench', 'frames_per_image')   # frames averaged in one image
SESSIONS_FOLDER = Path(_ini.get('bench', 'sessions_folder')).expanduser()    # the measurements, one folder per day
CAMERA_TIMEOUT_MS = number(_ini, 'bench', 'camera_timeout_ms') # ms, the longest wait for one frame
MAX_OFFSET_UNITS = number(_ini, 'bench', 'max_offset_units')   # mirror units, the largest move around the flat
DM_SETTLE_S = number(_ini, 'bench', 'dm_settle_s')             # s, the wait after a command

# --- the water vapour of METIS, scaled to the bench (residuals.py) ---------------------
VAPOUR_DIAMETER_M = number(_ini, 'water_vapour', 'telescope_diameter_m')     # m, the pupil that the beam stands for
VAPOUR_R0_M = number(_ini, 'water_vapour', 'r0_m')                           # m, the Fried parameter at 11 µm
VAPOUR_OUTER_SCALE_M = number(_ini, 'water_vapour', 'outer_scale_m')         # m
VAPOUR_SHIFT_M = number(_ini, 'water_vapour', 'shift_per_step_m')            # m, what the screen moves at each step
VAPOUR_N_PUP = number(_ini, 'water_vapour', 'n_pupil')                       # px across the pupil for the screen
VAPOUR_FIT_MARGIN = number(_ini, 'water_vapour', 'fit_margin_pitch')         # pitches outside the beam, for the fit by the mirror
VAPOUR_FIT_REGULARISATION = number(_ini, 'water_vapour', 'fit_regularisation')    # Tikhonov weight of that fit


@dataclass(frozen=True)
class Offset:
    """The displacement of the focal-plane mask from the nominal focus.

    dx_um, dy_um: in the mask plane, in µm (one λ/D is 17.25 µm).
    dz_mm: along the axis, in mm, positive when the mask moves away from the pupil.
    """
    dx_um: float = 0.0
    dy_um: float = 0.0
    dz_mm: float = 0.0


@dataclass(frozen=True)
class LyotOffset:
    """The displacement of the Lyot stop, as a fraction of the pupil diameter."""
    dx: float = 0.0
    dy: float = 0.0


@dataclass(frozen=True)
class Misregistration:
    """The DM as seen from the pupil: rotation, translation, magnification.

    rotation_deg: rotation of the actuator grid about the pupil centre
    dx, dy      : translation, as a fraction of the pupil diameter
    scale_x, scale_y: magnification of the grid (1: 18.55 actuators across the pupil)
    """
    rotation_deg: float = 0.0
    dx: float = 0.0
    dy: float = 0.0
    scale_x: float = 1.0
    scale_y: float = 1.0


@dataclass(frozen=True)
class Bench:
    """The DM, the Lyot stop and where the masks are. Bench(): the measured DM, the measured stop, everything in place.

    dm  : 'real' (the measured influence functions of the BMC 492) or 'gauss'
    lyot: 'real' (the stop measured on the bench, LYOT_FILE: hexagonal, at its measured position) or
          'circ' (an ideal disc of LYOT_RATIO D, centred)
    lyot_offset: moves either stop, in fractions of D
    pupil: 'disc' (the beam of the bench), or the pupil of the ELT in simulation: 'elt_symmetric' or
          'elt_asymmetric' (pupil.py)
    """
    dm: str = 'real'
    lyot: str = 'real'
    misregistration: Misregistration = Misregistration()
    fpm: Offset = Offset()
    lyot_offset: LyotOffset = LyotOffset()
    pupil: str = 'disc'
