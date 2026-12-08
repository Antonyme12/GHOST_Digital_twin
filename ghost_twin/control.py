# -*- coding: utf-8 -*-
"""
The control: the bench state, EFC, iEFC and pair-wise probing.

Each step takes (bench, state) and returns a new state: the order is chosen in
the script, as in Morisot.

    state = initial_state()                           # the static aberration of config.ini, DM flat
    modes, frequencies = control_modes()              # the bench Fourier modes
    zone = coronagraph.zone()                         # the 3-5 λ/D half annulus
    G = efc_jacobian(bench, state, modes, zone)
    state = efc(bench, state, G, modes, zone)

"""
from dataclasses import dataclass, replace

import numpy as np

from . import cameras, config, coronagraph, dm, optics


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
    """The DM flat in front of the static aberration of config.ini: rms_nm, PSD in f^−exponent.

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


def is_real(bench):
    """True for the real bench (real_bench.RealBench), False for a simulated one (config.Bench)."""
    return not isinstance(bench, config.Bench)


def image(bench, state, command=None, noise=False, exposure_us=cameras.T_CORO_US, n_average=1, rng=None,
          plot=False):
    """The coronagraphic image for a DM command, in contrast (N_FOCAL x N_FOCAL).

    command    : n_act nm of OPD; None means the command of the state
    noise      : False gives the ideal image; True gives the image seen by the science camera
                 (cameras.py: photon and read noise, 16-bit ceiling, dark subtracted)
    exposure_us, n_average: the exposure and the number of averaged frames. They only act with
                 noise=True: the ideal image has no exposure time
    rng        : the random generator of the noise. None draws a new one: the noise then
                 changes from one run to the next, as on a real camera
    plot       : True also shows the image (figures.image)
    Every loop asks for its images here, and nowhere else.

    On the real bench the image comes from the camera: the mirror takes the command, and the
    exposure and the number of frames are those set on the bench (bench.set_exposure,
    bench.n_average). noise, exposure_us, n_average and rng are then not used.
    """
    if is_real(bench):
        result = bench.image(state.command if command is None else command)    # the real bench: its camera
    else:
        phase = state.phase(bench, command)              # the phase in front of the coronagraph, in nm
        result = coronagraph.image(phase, bench)         # the ideal image, in contrast
        if noise:
            if rng is None:
                rng = np.random.default_rng()            # a new generator: the noise changes at each run
            result = cameras.science(result, rng, exposure_us, n_average=n_average)    # the image seen by the camera
    if plot:
        from . import figures
        figures.image(result, 'bench' if is_real(bench) else 'twin')
    return result


def residuals(bench, state, command=None):
    """The aberration left in front of the coronagraph, map in nm (N_PUP x N_PUP), zero outside the pupil.

    It is the sum of the three maps of the state: the static aberration, what the SLM injects
    and the DM map. `optics.rms(residuals(bench, state))` gives its rms in nm.
    command : n_act nm of OPD; None means the command of the state
    Only the simulation knows this map: a real bench cannot give it.
    A deep dark hole does not mean a small residual: the DM adds its own map to dig it.
    """
    if is_real(bench):
        raise RuntimeError('Only the simulation knows the residual aberration: the real bench cannot give it.')
    phase = state.phase(bench, command)                  # static + SLM + DM, in nm
    return np.where(optics.zone(), phase, 0.0)           # nothing is read outside the pupil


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


def _check(measurement):
    """Stops if a measurement holds a pixel without value (NaN), which only happens on the real bench."""
    if not np.all(np.isfinite(measurement)):
        raise RuntimeError('The dark hole holds pixels without value: saturated, or outside the camera window. '
                           'Lower the exposure.')


def _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, stage, plot=False, parameters='', leak=0.0):
    """The focal-plane loop shared by EFC and iEFC: command −= gain·modesᵀ·R·m(command).

    leak: before each correction, this part of what the loop has added to the starting command
    (state.command) is forgotten. 0: nothing is forgotten.
    """
    command = state.command
    history = list(state.history)
    for iteration in range(n_iter + 1):
        img = image(bench, state, command)
        if iteration == 0:
            first_image = img                            # kept for the summary figure
        history.append(dict(stage=stage, iteration=iteration, contrast=coronagraph.contrast(img, zone_)))
        if is_real(bench):
            print(f'{stage} iteration {iteration}: contrast {history[-1]["contrast"]:.2e}')    # one line per iteration
        if iteration == n_iter:
            break
        measurement = measure(command)
        _check(measurement)
        kept = state.command + (1.0 - leak) * (command - state.command)    # the leak: a part of what the loop added is forgotten
        command = _add(kept, -gain * (inverse @ measurement), modes)
    end = replace(state, command=command, history=tuple(history))
    if plot:
        from . import figures
        path = config.RESULTS / f'dig_{stage}.png' if plot is True else plot
        figures.dark_hole_summary(first_image, img, end.command - state.command, zone_, history[-(n_iter + 1):],
                                  f"{stage.upper()}   n_iter = {n_iter}   gain = {gain}   {parameters}   "
                                  f"{len(modes)} modes", path)
    return end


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


def central_probes(n_probes=3, amplitude_nm=config.PROBE_UNITS * config.NM_PER_UNIT):
    """Single-actuator probes on the actuators closest to the centre of the grid.

    The first three are (11, 11), (12, 11) and (11, 12): one step in x and one in y.
    Two neighbours alone give parallel fields along a whole line of the image,
    where Re E and Im E cannot be separated; the third one removes that line.
    Cost time :1 probe more= 4 more images
    Returns (n_probes, n_act).
    """
    gx, gy = dm.bench_grid()
    k = dm.active_actuators()
    distance = np.hypot(gx[k] - config.GRID_CENTER, gy[k] - config.GRID_CENTER)
    order = np.lexsort((gx[k], gy[k], np.round(distance, 6)))       # the closest first, then row by row
    probes_ = np.zeros((n_probes, len(k)))
    probes_[np.arange(n_probes), order[:n_probes]] = amplitude_nm
    return probes_


probes = sinc_probes


def _iefc_measurement(bench, state, command, probes_, zone_, noise=False, exposure_us=cameras.T_CORO_US,
                      n_average=1, rng=None):
    """[I(c + s_p) − I(c − s_p)] over the zone, for each probe: nothing but images (bench_pwp).

    noise, exposure_us, n_average, rng: the camera, passed as they are to `image` for each frame.
    """
    differences = []
    for probe in probes_:
        plus = image(bench, state, command + probe, noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
        minus = image(bench, state, command - probe, noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
        differences.append(plus[zone_] - minus[zone_])   # what this probe sees, over the zone
    return np.concatenate(differences)


def iefc_matrix(bench, state, modes, zone_, probes_, step_nm=config.MODE_UNITS * config.NM_PER_UNIT, noise=False,
                exposure_us=cameras.T_CORO_US, n_average=1, rng=None):
    """The iEFC matrix, measured from images: four frames per mode and per probe.

    Column = [s(c + step·mode) − s(c − step·mode)] / (2·step): the bench column,
    0.5·(s⁺ − s⁻), divided by the mode amplitude.
    noise, exposure_us, n_average, rng: the camera, passed as they are to `image` for each
    frame (noise=False: ideal images).
    """
    columns = []
    for k, mode in enumerate(modes):
        if is_real(bench) and k % 10 == 0:
            print(f'iEFC matrix: mode {k} of {len(modes)}')         # on the bench the matrix takes minutes
        plus = _iefc_measurement(bench, state, state.command + step_nm * mode, probes_, zone_,
                                 noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
        minus = _iefc_measurement(bench, state, state.command - step_nm * mode, probes_, zone_,
                                  noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
        _check(plus - minus)
        columns.append((plus - minus) / (2 * step_nm))
    return np.stack(columns, axis=1)


def matrix_agreement(measured, model):
    """Does the model describe the bench? Compares a measured iEFC matrix with the model's, mode by mode.

    measured, model: (n_measurements, n_modes), as `iefc_matrix` gives them, for the same modes and probes.
    For each mode, the two columns are compared:
        ratio      : measured / model, the size of the response. 1: the model is right
        correlation: do they have the same shape? 1: the same; 0: nothing in common; -1: opposite
    Returns (ratio, correlation), two arrays of n_modes values.
    """
    n_modes = measured.shape[1]
    ratio = np.zeros(n_modes)
    correlation = np.zeros(n_modes)
    for k in range(n_modes):
        bench_column = measured[:, k]                            # what the bench answers to mode k
        model_column = model[:, k]                               # what the model predicts for mode k
        ratio[k] = np.sum(bench_column * model_column) / np.sum(model_column ** 2)
        correlation[k] = np.sum(bench_column * model_column) / np.sqrt(np.sum(bench_column ** 2) * np.sum(model_column ** 2))
    return ratio, correlation


def iefc(bench, state, matrix, modes, zone_, probes_, rcond=config.RCOND, gain=config.GAIN, n_iter=10,
         noise=False, exposure_us=cameras.T_CORO_US, n_average=1, rng=None, plot=False, leak=0.0):
    """iEFC: the same loop as EFC, measured with probed images instead of a field, and no model.

    matrix: the matrix measured by `iefc_matrix`. Each iteration costs 2 frames per probe.
    noise, exposure_us, n_average, rng: the camera, passed as they are to `image` for each
    frame (noise=False: ideal images).
    plot: True saves the summary to results/dig_iefc.png, a path saves it there.
    leak: at each iteration, this part of what the loop has added to the starting command is forgotten
          (0.005 on the bench in August 2026). 0: nothing is forgotten.
    """
    inverse = reconstructor(matrix, rcond)               # the inverse of the measured matrix (Tikhonov)

    def measure(command):
        return _iefc_measurement(bench, state, command, probes_, zone_,
                                 noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'iefc', plot,
                f"rcond = {rcond}   {len(probes_)} probes of {np.max(np.abs(probes_)):.1f} nm peak   "
                f"noise = {'yes' if noise else 'no'}", leak)


# ------------------------------------------- pair-wise probing, then the EFC loop
def _probe_fields(probes_, zone_, model_bench):
    """ΔE_s over the zone for each probe s, computed on the model: (n_zone, n_probes) complex."""
    return np.stack([(coronagraph.field(dm.opd_map(s, model_bench), model_bench)
                      - coronagraph.field(dm.opd_map(-s, model_bench), model_bench))[zone_] / 2
                     for s in probes_], axis=1)


def estimate_field_pwp(bench, state, command, probes_, zone_, model_bench=config.Bench(), noise=False,
                       exposure_us=cameras.T_CORO_US, n_average=1, rng=None, reg_pwp=1e-2):
    """The complex field over the zone, estimated by pair-wise probing (Give'on et al. 2011).

    For each probe s, two images with the command ± s: I(c + s) − I(c − s) = 4·Re(E·ΔE_s*),
    where ΔE_s, the field the probe creates, comes from the model. With at least two
    probes, each pixel gives Re E and Im E by least squares.

    The model is the one we would have on the bench: it does not know the aberrations
    and assumes a flat beam, and its DM and masks are those of `model_bench` (nominal by
    default), not necessarily those of the bench (`bench`).
    noise, exposure_us, n_average, rng: the camera, passed as they are to `image` for each
    frame (noise=False: ideal images).
    reg_pwp: the per-pixel regularisation, relative to the median energy of the probes.
    Returns (n_zone,) complex.
    """
    def expose(exposure_command):
        img = image(bench, state, exposure_command, noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
        return img[zone_]

    differences = np.stack([expose(command + s) - expose(command - s) for s in probes_], axis=1)
    probe_fields = _probe_fields(probes_, zone_, model_bench)              # (n_zone, n_probes)
    a = np.stack([probe_fields.real, probe_fields.imag], axis=-1)          # (n_zone, n_probes, 2)
    ata = np.einsum('kpi,kpj->kij', a, a)
    atb = np.einsum('kpi,kp->ki', a, differences / 4)
    # where the probes vanish, the system is singular: we regularise, which pulls
    # the estimate towards 0 in those pixels instead of letting it blow up
    reg = reg_pwp * np.median(np.trace(ata, axis1=1, axis2=2)) / 2
    re_im = np.linalg.solve(ata + reg * np.eye(2), atb[..., None])[..., 0]
    return re_im[:, 0] + 1j * re_im[:, 1]


def efc(bench, state, matrix, modes, zone_, probes_=None, model_bench=config.Bench(), rcond=config.RCOND,
        gain=config.GAIN, n_iter=10, noise=False, exposure_us=cameras.T_CORO_US, n_average=1, rng=None,
        plot=False, leak=0.0):
    """EFC: at each iteration the field over the zone is measured, and the Jacobian removes it.

    probes_ : the probes of the pair-wise probing, (n_probes, n_act) in nm.
              With probes, the loop works as on the bench: the field is estimated from images
              (`estimate_field_pwp`, 2 frames per probe and per iteration) and `matrix` is the
              Jacobian of the model (for instance `efc_jacobian(model_bench, model_state, ...)`).
              None (no probes): the true field is read from the simulation. No bench measures
              it: it is the limit of EFC, without estimation error.
    model_bench: the bench that the pair-wise probing assumes (see `estimate_field_pwp`)
    noise, exposure_us, n_average, rng: the camera, passed as they are to `estimate_field_pwp`.
              They only act with probes: the true field needs no image.
    plot    : True saves the summary to results/dig_efc.png (dig_efc_pwp.png with probes),
              a path saves it there.
    leak    : at each iteration, this part of what the loop has added to the starting command is forgotten.
              0: nothing is forgotten.
    Compare with `iefc` (no model).
    """
    if is_real(bench) and probes_ is None:
        raise RuntimeError('The true field is only known in simulation: on the real bench, give probes.')
    inverse = reconstructor(matrix, rcond)               # the inverse of the Jacobian (Tikhonov)

    def measure(command):
        # the field over the zone for this command, as [Re E ; Im E]
        if probes_ is None:
            e = coronagraph.field(state.phase(bench, command), bench)[zone_]    # the true field (simulation only)
        else:
            e = estimate_field_pwp(bench, state, command, probes_, zone_, model_bench,
                                   noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)    # estimated from images
        return np.concatenate([e.real, e.imag])

    if probes_ is None:
        return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'efc', plot, f"rcond = {rcond}", leak)
    return _dig(bench, state, measure, inverse, modes, zone_, gain, n_iter, 'efc_pwp', plot,
                f"rcond = {rcond}   pair-wise probing: {len(probes_)} probes   "
                f"noise = {'yes' if noise else 'no'}", leak)

#######################################################################################################################################


#servus, to what extent can we increase the contrast?
#at best, we are limited by the bench: the incoherent light
# the best way to quantify it is to measure it.
# We use the PWP pix/pix estimation

# ------------------------------------ coherent and incoherent light, pixel by pixel
@dataclass(frozen=True)
class CoherentLight:
    # Creating a class just to simply the access to the following matrices
    #calling them directly by their names
    """One image split pixel by pixel: maps of N_FOCAL², NaN where nothing is estimated.

    E_real, E_imag: the coherent field, in √contrast
    coherent      : |E|², in contrast
    incoherent    : total − |E|², in contrast
    """
    E_real: np.ndarray
    E_imag: np.ndarray
    coherent: np.ndarray
    incoherent: np.ndarray


def coherent_light(bench, state, exposure_us=cameras.T_CORO_US, roi=(-10.0, 10.0, -10.0, 10.0), probes_=None,
                   n_average=2, noise=False, model_bench=config.Bench(), min_probe=0.1, rng=None):
    """The image of the current state, split into coherent and incoherent light, pixel by pixel.

    Classical pair-wise probing (`estimate_field_pwp`) gives E in each pixel of the roi;
    then coherent = |E|² and incoherent = total − |E|².

    roi        : (u_min, u_max, v_min, v_max) in λ/D, or a boolean mask such as `coronagraph.zone()`
    probes_    : (n_probes, n_act) in nm; by default `central_probes()`, three single actuators
    exposure_us, n_average: the exposure and the number of averaged frames. They only act with
                 noise=True (the camera of cameras.py): the ideal image has no exposure time
    rng        : the random generator of the noise (see `image`); None draws a new one
    min_probe  : two probes give Re E and Im E only if their fields point in different directions.
                 A pixel is kept if, for its best pair of probes, the part of the weaker field
                 that is perpendicular to the other reaches `min_probe` times the median probe
                 amplitude. Elsewhere the four maps are NaN, and also where a probed frame
                 would reach the camera ceiling (noise=True)

    The simulation has no incoherent light: here `incoherent` is the error of the estimate.
    Measured without noise over ±10 λ/D: exact when there is no static aberration; with the
    40 nm of static aberration, which the model does not know, |E|² is off by about 25 % per
    pixel (median) and the mean coherent light is 6 % too low.
    Returns a CoherentLight.
    """
    # 1. the pixels where the light is split
    u, v = coronagraph.focal_coordinates()                    # u, v of every pixel of the image, in λ/D
    if np.ndim(roi) == 2:                                     # the roi is already a mask
        zone_ = np.asarray(roi, dtype=bool)
    else:                                                     # the roi is four numbers
        u_min, u_max, v_min, v_max = roi
        zone_ = (u >= u_min) & (u <= u_max) & (v >= v_min) & (v <= v_max)

    # 2. the probes
    if probes_ is None:
        probes_ = central_probes()                            # three single actuators at the centre
    probes_ = np.asarray(probes_, dtype=float)                # (n_probes, n_act), in nm

    # 3. the image without probe, in contrast (N_FOCAL x N_FOCAL): ideal, or seen by the camera
    total_image = image(bench, state, noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng)
    total = total_image[zone_]                                # only the pixels of the roi: (n_pixels,)

    # 4. the coherent field, by pair-wise probing
    e = estimate_field_pwp(bench, state, state.command, probes_, zone_, model_bench,
                           noise=noise, exposure_us=exposure_us, n_average=n_average, rng=rng, reg_pwp=1e-6)
    e_real = e.real                                           # Re E in each pixel
    e_imag = e.imag                                           # Im E in each pixel
    coherent = e_real ** 2 + e_imag ** 2                      # |E|²
    incoherent = total - coherent                             # what the field does not explain

    # 5. the pixels we can trust: at least two probe fields must point in different directions
    fields = _probe_fields(probes_, zone_, model_bench)       # ΔE of each probe, from the model: (n_pixels, n_probes)
    amplitude = np.abs(fields)                                # |ΔE| of each probe in each pixel
    n_probes = fields.shape[1]
    perpendicular = np.zeros(len(total))                      # the best pair found so far, in each pixel
    for i in range(n_probes):
        for j in range(i + 1, n_probes):                      # every pair of probes (i, j)
            area = np.abs(np.imag(np.conj(fields[:, i]) * fields[:, j]))    # |ΔE_i| |ΔE_j| sin(angle between them)
            stronger = np.maximum(amplitude[:, i], amplitude[:, j])         # the stronger field of the two
            part = area / np.maximum(stronger, 1e-30)                       # the weaker field × sin(angle)
            perpendicular = np.maximum(perpendicular, part)                 # keep the best pair
    keep = perpendicular >= min_probe * np.median(amplitude)  # large enough next to a typical probe

    # 6. with the camera, no pixel may saturate
    if noise:
        dark = cameras.BIAS_ADU + cameras.DARK_ADU_PER_S * exposure_us * 1e-6           # ADU without light
        ceiling = (cameras.MAX_ADU - dark) / (cameras.PEAK_ADU_PER_US * exposure_us)    # the 16-bit ceiling, in contrast
        strongest_probe = np.max(amplitude, axis=1)                                      # the largest |ΔE| in each pixel
        brightest_frame = (np.sqrt(np.clip(total, 0.0, None)) + strongest_probe) ** 2   # the brightest probed frame
        keep = keep & (brightest_frame < ceiling)

    # 7. the four maps
    def to_map(values):                                       # (n_pixels,) -> an image, NaN where nothing is kept
        image_map = np.full(zone_.shape, np.nan)              # an image full of NaN
        image_map[zone_] = np.where(keep, values, np.nan)     # the kept pixels of the roi
        return image_map

    return CoherentLight(to_map(e_real), to_map(e_imag), to_map(coherent), to_map(incoherent))
