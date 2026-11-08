# -*- coding: utf-8 -*-
"""
The control: the bench state, EFC, iEFC and pair-wise probing.

Each step takes (bench, state) and returns a new state: the order is chosen in
the script, as in Morisot.

    state = initial_state()                           # 40 nm of static aberration, DM flat
    modes, frequencies = control_modes()              # the bench Fourier modes
    zone = coronagraph.zone()                         # the 3-5 λ/D half annulus
    G = efc_jacobian(bench, state, modes, zone)
    state = ideal_efc(bench, state, G, modes, zone)

"""
from dataclasses import dataclass, replace

import numpy as np

from . import config, coronagraph, dm, optics


@dataclass(frozen=True)
class State:
    """What the bench holds in a given state.

    static  : the bench aberration, map in nm (N_PUP²)
    command : the DM command, n_act nm of OPD, in the bench order
    slm     : what the SLM injects, map in nm (zero by default)
    history : one line per measurement, from the first step to the last
    """
    static: np.ndarray
    command: np.ndarray
    slm: np.ndarray
    history: tuple = ()

    def phase(self, bench=config.Bench(), command=None):
        """The phase seen by the coronagraph, in nm; `command` replaces the state's command."""
        command = self.command if command is None else command
        return self.static + self.slm + dm.opd_map(command, bench)


def initial_state(rms_nm=config.STATIC_RMS_NM, exponent=config.STATIC_EXPONENT, seed=config.STATIC_SEED):
    """The DM flat in front of the static aberration of sim_config.py: 40 nm, PSD in f^−2.5.

    Same recipe as ghost_pkg (piston and tip/tilt removed), not the same draw:
    HCIPy and numpy do not share the same random generator.
    """
    static = optics.phase_screen(rms_nm, exponent, seed=seed)
    zero = np.zeros_like(static)
    return State(static=static, command=np.zeros(dm.n_actuators()), slm=zero)


def add_residual(state, rms_nm=4.0, channel='static', exponent=2.0, f_min=1.0, f_max=None, seed=0):
    """Adds a screen of `rms_nm` (PSD in f^−exponent) to the static aberration or to the SLM."""
    screen = optics.phase_screen(rms_nm, exponent, f_min, f_max, seed)
    if channel == 'static':
        return replace(state, static=state.static + screen)
    if channel == 'slm':
        return replace(state, slm=state.slm + screen)
    raise ValueError("channel: 'static' or 'slm'")


# --------------------------------------------------- the bench control modes
def control_frequencies(r_in=config.R_IN, r_out=config.R_OUT, margin=config.MODE_MARGIN, rect=False):
    """The frequencies (fx, fy) of the control basis, from low to high (bench_iefc.control_mode_freqs).

    Half plane fx > 0 or (fx = 0, fy > 0): (fx, fy) and (−fx, −fy) give the same mode.
    Annulus r_in − margin ≤ |f| ≤ r_out + margin; rect=True: r_in − margin ≤ fx ≤ r_out + margin
    and |fy| ≤ r_out + margin. Returns an array (n_frequencies, 2).
    """
    low, high = max(0.0, r_in - margin), r_out + margin
    bound = int(np.ceil(high))
    found = []
    for fx in range(0, bound + 1):
        for fy in range(-bound, bound + 1):
            if fx == 0 and fy <= 0:
                continue
            r = np.hypot(fx, fy)
            inside = (low <= fx <= high and abs(fy) <= r_out + margin) if rect else (low <= r <= high)
            if inside:
                found.append((r, fx, fy))
    found.sort(key=lambda t: t[0])
    return np.array([(fx, fy) for _, fx, fy in found], float)


def fourier_mode(fx, fy, amplitude_nm=1.0, phase=0.0):
    """The bench mode: amplitude·sin(2π(fx·xn + fy·yn) + phase) on the actuators (bench_modes)."""
    xn, yn = dm.normalized_positions()
    return amplitude_nm * np.sin(2 * np.pi * (fx * xn + fy * yn) + phase)


def control_modes(r_in=config.R_IN, r_out=config.R_OUT, margin=config.MODE_MARGIN, rect=False, boost=True,
                  sigma_rolloff=config.ROLLOFF_SIGMA):
    """The bench Fourier modes, one (sin, cos) pair per frequency (bench_iefc.fourier_control_modes).

    Each mode peaks at 1 nm. boost=True (the bench) multiplies it by
    T(f_min)/T(f), T(f) = exp(−(f/8.5)²), capped at ×3: the IF roll-off compensated.
    Returns (modes (n_modes, n_act), frequencies (n_modes, 2)).
    """
    frequencies = control_frequencies(r_in, r_out, margin, rect)

    def roll_off(f):
        return np.exp(-(f / sigma_rolloff) ** 2)

    f_ref = np.hypot(*frequencies[0])
    modes, per_mode = [], []
    for fx, fy in frequencies:
        amplitude = min(roll_off(f_ref) / roll_off(np.hypot(fx, fy)), 3.0) if boost else 1.0
        for phase in (0.0, np.pi / 2):
            modes.append(fourier_mode(fx, fy, amplitude, phase))
            per_mode.append((fx, fy))
    return np.array(modes), np.array(per_mode)


def _add(command, coefficients, modes):
    """The command plus Σ coefficients_k · mode_k."""
    return command + np.tensordot(coefficients, modes, axes=1)


def _field_measurement(e, zone_):
    """[Re E ; Im E] over the zone: what EFC nulls."""
    return np.concatenate([e[zone_].real, e[zone_].imag])


# ----------------------------------------------------------------------- EFC
def efc_jacobian(bench, state, modes, zone_, step_nm=config.MODE_UNITS * config.NM_PER_UNIT):
    """The [Re ; Im] Jacobian of the field over the zone, per mode added to the command.

    Central difference of ±step_nm (1.86 nm: the amplitude of the bench modes):
    (2·n_zone, n_modes). The DM adds its map: command + step ↔ phase + step·map.
    """
    phase = state.phase(bench)
    columns = []
    for mode in modes:
        mode_map = dm.opd_map(mode, bench)
        plus = coronagraph.field(phase + step_nm * mode_map, bench)
        minus = coronagraph.field(phase - step_nm * mode_map, bench)
        columns.append(_field_measurement((plus - minus) / (2 * step_nm), zone_))
    return np.stack(columns, axis=1)


def reconstructor(matrix, rcond=config.RCOND):
    """The bench Tikhonov (bench_iefc.regularized_pinv): V·diag(s/(s² + (rcond·s_max)²))·Uᵀ."""
    u, s, vt = np.linalg.svd(matrix, full_matrices=False)
    alpha = rcond * s[0]
    return (vt.T * (s / (s ** 2 + alpha ** 2))) @ u.T


def _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, stage, plot=False, parameters=''):
    """The focal-plane loop shared by EFC and iEFC: command −= gain·modesᵀ·R·m(command)."""
    command = state.command
    history = list(state.history)
    for iteration in range(n_iter + 1):
        img = coronagraph.image(state.phase(bench, command), bench)
        history.append(dict(stage=stage, iteration=iteration, contrast=coronagraph.contrast(img, zone_)))
        if iteration == n_iter:
            break
        command = _add(command, -gain * (inverse @ measure(command)), modes)
    end = replace(state, command=command, history=tuple(history))
    if plot:
        from . import figures
        path = config.RESULTS / f'dig_{stage}.png' if plot is True else plot
        figures.dark_hole_summary(bench, state, end, zone_, history[-(n_iter + 1):],
                                  f"{stage.upper()}   n_iter = {n_iter}   gain = {gain}   {parameters}   "
                                  f"{len(modes)} modes", path)
    return end


def ideal_efc(bench, state, matrix, modes, zone_, rcond=config.RCOND, gain=config.GAIN, n_iter=10, plot=False):
    """Ideal EFC: the true complex field over the zone, read from the simulation, and the Jacobian.

    No bench measures this field: it is the limit of EFC, without estimation
    error. `real_efc` estimates it by pair-wise probing, as on the bench.
    plot: True saves the summary to results/dig_efc.png, a path saves it there.
    """
    inverse = reconstructor(matrix, rcond)

    def measure(command):
        return _field_measurement(coronagraph.field(state.phase(bench, command), bench), zone_)
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'efc', plot, f"rcond = {rcond}")


# ---------------------------------------------------------------------- iEFC
def sinc_probes(r_out=config.R_OUT, n_probes=2, amplitude_nm=config.PROBE_UNITS * config.NM_PER_UNIT):
    """The bench sinc probes (bench_probes.sinc_probes_492, Give'on 2011).

    sinc(umax·xn)·sinc(2·umax·yn)·cos(π·umax·xn + jπ/n), umax = r_out + 0.5:
    a top hat in u ∈ [0, umax], |v| ≤ umax. Each one peaks at `amplitude_nm`
    (0.01 bench unit = 18.6 nm). Returns (n_probes, n_act).
    """
    xn, yn = dm.normalized_positions()
    umax = float(r_out) + 0.5
    probes_ = []
    for j in range(max(2, int(n_probes))):
        pattern = (np.sinc(umax * xn) * np.sinc(2 * umax * yn)
                   * np.cos(np.pi * umax * xn + j * np.pi / max(2, int(n_probes))))
        probes_.append(amplitude_nm * pattern / np.max(np.abs(pattern)))
    return np.array(probes_)


def actuator_probes(r_in=config.R_IN, r_out=config.R_OUT, n_probes=2,
                    amplitude_nm=config.PROBE_UNITS * config.NM_PER_UNIT, spacing=None):
    """Single-actuator probes (Haffert 2023; bench_iefc.single_actuator_probes).

    Actuators on a circle of `spacing` pitches around the centre of the grid;
    by default 18.55/(4·r_middle), which gives 90° of diversity at the middle of
    the dark hole. Returns (n_probes, n_act).
    """
    gx, gy = dm.bench_grid()
    k = dm.active_actuators()
    index = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(gx[k], gy[k]))}
    r_middle = max(0.5 * (r_in + r_out), 0.5)
    d = config.ACT_PUPIL / (4.0 * r_middle) if spacing is None else float(spacing)
    seen, probes_ = set(), []
    for j in range(4 * n_probes):
        angle = np.pi * j / max(1, n_probes)
        g = (int(round(config.GRID_CENTER + d * np.cos(angle))),
             int(round(config.GRID_CENTER + d * np.sin(angle))))
        if g in seen or g not in index:
            continue
        seen.add(g)
        probe = np.zeros(len(k))
        probe[index[g]] = amplitude_nm
        probes_.append(probe)
        if len(probes_) == n_probes:
            break
    return np.array(probes_)


probes = sinc_probes


def _iefc_measurement(bench, state, command, probes_, zone_):
    """[I(c + s_p) − I(c − s_p)] over the zone, for each probe: nothing but images (bench_pwp)."""
    return np.concatenate([coronagraph.image(state.phase(bench, command + probe), bench)[zone_]
                           - coronagraph.image(state.phase(bench, command - probe), bench)[zone_]
                           for probe in probes_])


def iefc_matrix(bench, state, modes, zone_, probes_, step_nm=config.MODE_UNITS * config.NM_PER_UNIT):
    """The iEFC matrix, measured from images: four frames per mode and per probe.

    Column = [s(c + step·mode) − s(c − step·mode)] / (2·step): the bench column,
    0.5·(s⁺ − s⁻), divided by the mode amplitude.
    """
    columns = []
    for mode in modes:
        plus = _iefc_measurement(bench, state, state.command + step_nm * mode, probes_, zone_)
        minus = _iefc_measurement(bench, state, state.command - step_nm * mode, probes_, zone_)
        columns.append((plus - minus) / (2 * step_nm))
    return np.stack(columns, axis=1)


def dig_iefc(bench, state, matrix, modes, zone_, probes_, rcond=config.RCOND, gain=config.GAIN,
             n_iter=10, plot=False):
    """iEFC: the same loop, measured with probes instead of the model field.

    plot: True saves the summary to results/dig_iefc.png, a path saves it there.
    """
    inverse = reconstructor(matrix, rcond)

    def measure(command):
        return _iefc_measurement(bench, state, command, probes_, zone_)
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'iefc', plot,
                f"rcond = {rcond}   {len(probes_)} probes of {np.max(np.abs(probes_)):.1f} nm peak")


# ------------------------------------------------ realistic EFC: pair-wise probing
def estimate_field_pwp(bench, state, command, probes_, zone_, model_bench=config.Bench(), noise=None,
                       reg_pwp=1e-2):
    """The complex field over the zone, estimated by pair-wise probing (Give'on et al. 2011).

    For each probe s, two images with the command ± s: I(c + s) − I(c − s) = 4·Re(E·ΔE_s*),
    where ΔE_s, the field the probe creates, comes from the model. With at least two
    probes, each pixel gives Re E and Im E by least squares.

    The model is the one we would have on the bench: it does not know the aberrations
    and assumes a flat beam, and its DM and masks are those of `model_bench` (nominal by
    default), not necessarily those of the bench (`bench`).
    noise: None, or a function image → noisy image (for instance
    `lambda img: cameras.science(img, rng)`), applied to each frame.
    reg_pwp: the per-pixel regularisation, relative to the median energy of the probes.
    Returns (n_zone,) complex.
    """
    def expose(exposure_command):
        img = coronagraph.image(state.phase(bench, exposure_command), bench)
        return (noise(img) if noise is not None else img)[zone_]

    differences = np.stack([expose(command + s) - expose(command - s) for s in probes_], axis=1)
    probe_fields = np.stack([(coronagraph.field(dm.opd_map(s, model_bench), model_bench)
                              - coronagraph.field(dm.opd_map(-s, model_bench), model_bench))[zone_] / 2
                             for s in probes_], axis=1)                     # (n_zone, n_probes)
    a = np.stack([probe_fields.real, probe_fields.imag], axis=-1)          # (n_zone, n_probes, 2)
    ata = np.einsum('kpi,kpj->kij', a, a)
    atb = np.einsum('kpi,kp->ki', a, differences / 4)
    # where the probes vanish, the system is singular: we regularise, which pulls
    # the estimate towards 0 in those pixels instead of letting it blow up
    reg = reg_pwp * np.median(np.trace(ata, axis1=1, axis2=2)) / 2
    re_im = np.linalg.solve(ata + reg * np.eye(2), atb[..., None])[..., 0]
    return re_im[:, 0] + 1j * re_im[:, 1]


def real_efc(bench, state, matrix, modes, zone_, probes_, model_bench=config.Bench(), rcond=config.RCOND,
             gain=config.GAIN, n_iter=10, noise=None, plot=False):
    """EFC as on the bench: the field estimated by pair-wise probing, the model Jacobian.

    matrix: the Jacobian, to be computed on the model (for instance `efc_jacobian(model_bench, model_state, ...)`).
    Each iteration costs 2 frames per probe. Compare with `ideal_efc` (the true field) and
    with `dig_iefc` (no model).
    """
    inverse = reconstructor(matrix, rcond)

    def measure(command):
        e = estimate_field_pwp(bench, state, command, probes_, zone_, model_bench, noise)
        return np.concatenate([e.real, e.imag])
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'real_efc', plot,
                f"rcond = {rcond}   pair-wise probing: {len(probes_)} probes   "
                f"noise = {'yes' if noise else 'no'}")
