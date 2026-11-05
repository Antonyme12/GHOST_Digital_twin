# -*- coding: utf-8 -*-
"""
The control: the bench state, EFC, iEFC and pair-wise probing.

Each step takes (banc, state) and returns a new state: the order is chosen in
the script, as in Morisot.

    etat = depart()                                   # 40 nm of static aberration, DM flat
    modes, frequences = modes_controle()              # the bench Fourier modes
    zone = coronographe.zone()                        # the 3-5 λ/D half annulus
    G = jacobien_efc(banc, etat, modes, zone)
    etat = ideal_efc(banc, etat, G, modes, zone)

What changes with respect to Morisot:
    - the corrector is the DM (484 actuators), not the SLM: the command is a
      vector of nm of OPD, and the DM adds its map (no sign flip);
    - the SLM only injects aberrations (Etat.slm): the AO residuals, later;
    - no ZELDA, hence no NCPA loop;
    - the modes and probes are those of the bench (PO4NCPA3): Fourier modes on
      the actuator grid, sinc or single-actuator probes;
    - the regularisation is the bench one: Tikhonov relative to s_max.
"""
from dataclasses import dataclass, replace

import numpy as np

from . import config, coronographe, dm, optique


@dataclass(frozen=True)
class Etat:
    """What the bench holds in a given state.

    statique : the bench aberration, map in nm (N_PUP²)
    commande : the DM command, n_act nm of OPD, in the bench order
    slm      : what the SLM injects, map in nm (zero by default)
    journal  : one line per measurement, from the first step to the last
    """
    statique: np.ndarray
    commande: np.ndarray
    slm: np.ndarray
    journal: tuple = ()

    def phase(self, banc=config.Banc(), commande=None):
        """The phase seen by the coronagraph, in nm; `commande` replaces the state's command."""
        commande = self.commande if commande is None else commande
        return self.statique + self.slm + dm.carte(commande, banc)


def depart(rms_nm=config.STATIQUE_RMS_NM, exposant=config.STATIQUE_EXPOSANT, graine=config.STATIQUE_GRAINE):
    """The DM flat in front of the static aberration of sim_config.py: 40 nm, PSD in f^−2.5.

    Same recipe as ghost_pkg (piston and tip/tilt removed), not the same draw:
    HCIPy and numpy do not share the same random generator.
    """
    statique = optique.ecran(rms_nm, exposant, graine=graine)
    zero = np.zeros_like(statique)
    return Etat(statique=statique, commande=np.zeros(dm.n_actionneurs()), slm=zero)


def ajouter_residu(etat, rms_nm=4.0, voie='statique', exposant=2.0, f_min=1.0, f_max=None, graine=0):
    """Adds a screen of `rms_nm` (PSD in f^−exposant) to the static aberration or to the SLM."""
    carte = optique.ecran(rms_nm, exposant, f_min, f_max, graine)
    if voie == 'statique':
        return replace(etat, statique=etat.statique + carte)
    if voie == 'slm':
        return replace(etat, slm=etat.slm + carte)
    raise ValueError("voie: 'statique' or 'slm'")


# --------------------------------------------------- the bench control modes
def frequences_controle(r_in=config.R_IN, r_out=config.R_OUT, bord=config.BORD_MODES, rect=False):
    """The frequencies (fx, fy) of the control basis, from low to high (bench_iefc.control_mode_freqs).

    Half plane fx > 0 or (fx = 0, fy > 0): (fx, fy) and (−fx, −fy) give the same mode.
    Annulus r_in − bord ≤ |f| ≤ r_out + bord; rect=True: r_in − bord ≤ fx ≤ r_out + bord
    and |fy| ≤ r_out + bord. Returns an array (n_frequencies, 2).
    """
    bas, haut = max(0.0, r_in - bord), r_out + bord
    borne = int(np.ceil(haut))
    liste = []
    for fx in range(0, borne + 1):
        for fy in range(-borne, borne + 1):
            if fx == 0 and fy <= 0:
                continue
            r = np.hypot(fx, fy)
            dedans = (bas <= fx <= haut and abs(fy) <= r_out + bord) if rect else (bas <= r <= haut)
            if dedans:
                liste.append((r, fx, fy))
    liste.sort(key=lambda t: t[0])
    return np.array([(fx, fy) for _, fx, fy in liste], float)


def mode_fourier(fx, fy, amplitude_nm=1.0, phase=0.0):
    """The bench mode: amplitude·sin(2π(fx·xn + fy·yn) + phase) on the actuators (bench_modes)."""
    xn, yn = dm.normalisees()
    return amplitude_nm * np.sin(2 * np.pi * (fx * xn + fy * yn) + phase)


def modes_controle(r_in=config.R_IN, r_out=config.R_OUT, bord=config.BORD_MODES, rect=False, egaliser=True,
                   sigma_rolloff=config.ROLLOFF_SIGMA):
    """The bench Fourier modes, one (sin, cos) pair per frequency (bench_iefc.fourier_control_modes).

    Each mode peaks at 1 nm. egaliser=True (the bench) multiplies it by
    T(f_min)/T(f), T(f) = exp(−(f/8.5)²), capped at ×3: the IF roll-off compensated.
    Returns (modes (n_modes, n_act), frequencies (n_modes, 2)).
    """
    frequences = frequences_controle(r_in, r_out, bord, rect)

    def roll_off(f):
        return np.exp(-(f / sigma_rolloff) ** 2)

    f_ref = np.hypot(*frequences[0])
    modes, par_mode = [], []
    for fx, fy in frequences:
        boost = min(roll_off(f_ref) / roll_off(np.hypot(fx, fy)), 3.0) if egaliser else 1.0
        for phase in (0.0, np.pi / 2):
            modes.append(mode_fourier(fx, fy, boost, phase))
            par_mode.append((fx, fy))
    return np.array(modes), np.array(par_mode)


def _ajouter(commande, coefficients, modes):
    """The command plus Σ coefficients_k · mode_k."""
    return commande + np.tensordot(coefficients, modes, axes=1)


def _mesure_champ(champ, zone_):
    """[Re E ; Im E] over the zone: what EFC nulls."""
    return np.concatenate([champ[zone_].real, champ[zone_].imag])


# ----------------------------------------------------------------------- EFC
def jacobien_efc(banc, etat, modes, zone_, pas_nm=config.MODE_UNITES * config.NM_PAR_UNITE):
    """The [Re ; Im] Jacobian of the field over the zone, per mode added to the command.

    Central difference of ±pas_nm (1.86 nm: the amplitude of the bench modes):
    (2·n_zone, n_modes). The DM adds its map: command + step ↔ phase + step·map.
    """
    phase = etat.phase(banc)
    colonnes = []
    for mode in modes:
        carte = dm.carte(mode, banc)
        plus = coronographe.champ(phase + pas_nm * carte, banc)
        moins = coronographe.champ(phase - pas_nm * carte, banc)
        colonnes.append(_mesure_champ((plus - moins) / (2 * pas_nm), zone_))
    return np.stack(colonnes, axis=1)


def reconstructeur(matrice, rcond=config.RCOND):
    """The bench Tikhonov (bench_iefc.regularized_pinv): V·diag(s/(s² + (rcond·s_max)²))·Uᵀ."""
    u, s, vt = np.linalg.svd(matrice, full_matrices=False)
    alpha = rcond * s[0]
    return (vt.T * (s / (s ** 2 + alpha ** 2))) @ u.T


def _creuser(banc, etat, mesurer, inverse, modes, zone_, gain, n_iter, etape, plot=False, parametres=''):
    """The focal-plane loop shared by EFC and iEFC: command −= gain·modesᵀ·R·m(command)."""
    commande = etat.commande
    journal = list(etat.journal)
    for tour in range(n_iter + 1):
        img = coronographe.image(etat.phase(banc, commande), banc)
        journal.append(dict(etape=etape, tour=tour, contraste=coronographe.contraste(img, zone_)))
        if tour == n_iter:
            break
        commande = _ajouter(commande, -gain * (inverse @ mesurer(commande)), modes)
    fin = replace(etat, commande=commande, journal=tuple(journal))
    if plot:
        from . import figures
        chemin = config.RESULTATS / f'creuser_{etape}.png' if plot is True else plot
        figures.bilan_dark_hole(banc, etat, fin, zone_, journal[-(n_iter + 1):],
                                f"{etape.upper()}   n_iter = {n_iter}   gain = {gain}   {parametres}   "
                                f"{len(modes)} modes", chemin)
    return fin


def ideal_efc(banc, etat, matrice, modes, zone_, rcond=config.RCOND, gain=config.GAIN, n_iter=10, plot=False):
    """Ideal EFC: the true complex field over the zone, read from the simulation, and the Jacobian.

    No bench measures this field: it is the limit of EFC, without estimation
    error. `real_efc` estimates it by pair-wise probing, as on the bench.
    plot: True saves the summary to resultats/creuser_efc.png, a path saves it there.
    """
    inverse = reconstructeur(matrice, rcond)

    def mesurer(commande):
        return _mesure_champ(coronographe.champ(etat.phase(banc, commande), banc), zone_)
    return _creuser(banc, etat, mesurer, inverse, modes, zone_, gain, n_iter, 'efc', plot, f"rcond = {rcond}")


creuser_efc = ideal_efc


# ---------------------------------------------------------------------- iEFC
def sondes_sinc(r_out=config.R_OUT, n_sondes=2, amplitude_nm=config.SONDE_UNITES * config.NM_PAR_UNITE):
    """The bench sinc probes (bench_probes.sinc_probes_492, Give'on 2011).

    sinc(umax·xn)·sinc(2·umax·yn)·cos(π·umax·xn + jπ/n), umax = r_out + 0.5:
    a top hat in u ∈ [0, umax], |v| ≤ umax. Each one peaks at `amplitude_nm`
    (0.01 bench unit = 18.6 nm). Returns (n_probes, n_act).
    """
    xn, yn = dm.normalisees()
    umax = float(r_out) + 0.5
    sorties = []
    for j in range(max(2, int(n_sondes))):
        motif = (np.sinc(umax * xn) * np.sinc(2 * umax * yn)
                 * np.cos(np.pi * umax * xn + j * np.pi / max(2, int(n_sondes))))
        sorties.append(amplitude_nm * motif / np.max(np.abs(motif)))
    return np.array(sorties)


def sondes_actionneur(r_in=config.R_IN, r_out=config.R_OUT, n_sondes=2,
                      amplitude_nm=config.SONDE_UNITES * config.NM_PAR_UNITE, espacement=None):
    """Single-actuator probes (Haffert 2023; bench_iefc.single_actuator_probes).

    Actuators on a circle of `espacement` pitches around the centre of the grid;
    by default 18.55/(4·r_middle), which gives 90° of diversity at the middle of
    the dark hole. Returns (n_probes, n_act).
    """
    gx, gy = dm.grille_banc()
    k = dm.actifs()
    indice = {(int(a), int(b)): j for j, (a, b) in enumerate(zip(gx[k], gy[k]))}
    r_milieu = max(0.5 * (r_in + r_out), 0.5)
    d = config.ACT_PUPILLE / (4.0 * r_milieu) if espacement is None else float(espacement)
    vus, sorties = set(), []
    for j in range(4 * n_sondes):
        angle = np.pi * j / max(1, n_sondes)
        g = (int(round(config.CENTRE_GRILLE + d * np.cos(angle))),
             int(round(config.CENTRE_GRILLE + d * np.sin(angle))))
        if g in vus or g not in indice:
            continue
        vus.add(g)
        sonde = np.zeros(len(k))
        sonde[indice[g]] = amplitude_nm
        sorties.append(sonde)
        if len(sorties) == n_sondes:
            break
    return np.array(sorties)


sondes = sondes_sinc


def _mesure_iefc(banc, etat, commande, sondes_, zone_):
    """[I(c + s_p) − I(c − s_p)] over the zone, for each probe: nothing but images (bench_pwp)."""
    return np.concatenate([coronographe.image(etat.phase(banc, commande + sonde), banc)[zone_]
                           - coronographe.image(etat.phase(banc, commande - sonde), banc)[zone_]
                           for sonde in sondes_])


def matrice_iefc(banc, etat, modes, zone_, sondes_, pas_nm=config.MODE_UNITES * config.NM_PAR_UNITE):
    """The iEFC matrix, measured from images: four frames per mode and per probe.

    Column = [s(c + step·mode) − s(c − step·mode)] / (2·step): the bench column,
    0.5·(s⁺ − s⁻), divided by the mode amplitude.
    """
    colonnes = []
    for mode in modes:
        plus = _mesure_iefc(banc, etat, etat.commande + pas_nm * mode, sondes_, zone_)
        moins = _mesure_iefc(banc, etat, etat.commande - pas_nm * mode, sondes_, zone_)
        colonnes.append((plus - moins) / (2 * pas_nm))
    return np.stack(colonnes, axis=1)


def creuser_iefc(banc, etat, matrice, modes, zone_, sondes_, rcond=config.RCOND, gain=config.GAIN,
                 n_iter=10, plot=False):
    """iEFC: the same loop, measured with probes instead of the model field.

    plot: True saves the summary to resultats/creuser_iefc.png, a path saves it there.
    """
    inverse = reconstructeur(matrice, rcond)

    def mesurer(commande):
        return _mesure_iefc(banc, etat, commande, sondes_, zone_)
    return _creuser(banc, etat, mesurer, inverse, modes, zone_, gain, n_iter, 'iefc', plot,
                    f"rcond = {rcond}   {len(sondes_)} probes of {np.max(np.abs(sondes_)):.1f} nm peak")


# ------------------------------------------------ realistic EFC: pair-wise probing
def estimer_champ_pwp(banc, etat, commande, sondes_, zone_, banc_modele=config.Banc(), bruit=None,
                      regul_pwp=1e-2):
    """The complex field over the zone, estimated by pair-wise probing (Give'on et al. 2011).

    For each probe s, two images with the command ± s: I(c + s) − I(c − s) = 4·Re(E·ΔE_s*),
    where ΔE_s, the field the probe creates, comes from the model. With at least two
    probes, each pixel gives Re E and Im E by least squares.

    The model is the one we would have on the bench: it does not know the aberrations
    and assumes a flat beam, and its DM and masks are those of `banc_modele` (nominal by
    default), not necessarily those of the bench (`banc`).
    bruit: None, or a function image → noisy image (for instance
    `lambda img: cameras.science(img, rng)`), applied to each frame.
    regul_pwp: the per-pixel regularisation, relative to the median energy of the probes.
    Returns (n_zone,) complex.
    """
    def poser(commande_pose):
        img = coronographe.image(etat.phase(banc, commande_pose), banc)
        return (bruit(img) if bruit is not None else img)[zone_]

    differences = np.stack([poser(commande + s) - poser(commande - s) for s in sondes_], axis=1)
    champs_sondes = np.stack([(coronographe.champ(dm.carte(s, banc_modele), banc_modele)
                               - coronographe.champ(dm.carte(-s, banc_modele), banc_modele))[zone_] / 2
                              for s in sondes_], axis=1)                    # (n_zone, n_probes)
    a = np.stack([champs_sondes.real, champs_sondes.imag], axis=-1)        # (n_zone, n_probes, 2)
    ata = np.einsum('kpi,kpj->kij', a, a)
    atb = np.einsum('kpi,kp->ki', a, differences / 4)
    # where the probes vanish, the system is singular: we regularise, which pulls
    # the estimate towards 0 in those pixels instead of letting it blow up
    regul = regul_pwp * np.median(np.trace(ata, axis1=1, axis2=2)) / 2
    re_im = np.linalg.solve(ata + regul * np.eye(2), atb[..., None])[..., 0]
    return re_im[:, 0] + 1j * re_im[:, 1]


def real_efc(banc, etat, matrice, modes, zone_, sondes_, banc_modele=config.Banc(), rcond=config.RCOND,
             gain=config.GAIN, n_iter=10, bruit=None, plot=False):
    """EFC as on the bench: the field estimated by pair-wise probing, the model Jacobian.

    matrice: the Jacobian, to be computed on the model (for instance `jacobien_efc(banc_modele, etat_modele, ...)`).
    Each iteration costs 2 frames per probe. Compare with `ideal_efc` (the true field) and
    with `creuser_iefc` (no model).
    """
    inverse = reconstructeur(matrice, rcond)

    def mesurer(commande):
        champ = estimer_champ_pwp(banc, etat, commande, sondes_, zone_, banc_modele, bruit)
        return np.concatenate([champ.real, champ.imag])
    return _creuser(banc, etat, mesurer, inverse, modes, zone_, gain, n_iter, 'real_efc', plot,
                    f"rcond = {rcond}   pair-wise probing: {len(sondes_)} probes   "
                    f"noise = {'yes' if bruit else 'no'}")
