# GHOST Digital Twin

The digital twin of the GHOST bench (ESO) in its dark-hole configuration: a BMC 492 DM corrects,
a classical Lyot coronagraph (4 λ/D focal-plane mask, hexagonal Lyot stop of 0.876 D) blocks the star, and a
dark hole is dug by EFC, iEFC or pair-wise probing.

The code is written in numpy, without HCIPy. It has the same architecture as Morisot, the MITHiC
twin: independent functions that a script chains together, and a frozen state passed from step
to step. By default the DM and the Lyot stop are the measured ones, and everything else is ideal:
no misregistration, masks in place, no noise.

**Start with [`tutorial.ipynb`](tutorial.ipynb)**: it goes through the bench, the state, the DM,
the coronagraph, EFC, iEFC and pair-wise probing, with a figure for each step.

I coded everything from scratch, to understand it myself and, later, to make this twin differentiable, as was done for the MagAO-X digital twin.

The next steps are the following:

- Introduce quasi-static and dynamic NCPA, with frozen flow and boiling
- Simulate spiders (ELT, METIS)
- Add other components, for instance a vortex coronagraph
- Couple the AO digital twin with this one (its DM simulations will probably be better than mine)
- Add Po4NCPA

For any questions don't hesitate to contact me: anton.neisius@gmail.com

## Install

```bash
git clone https://github.com/Antonyme12/GHOST_Digital_Twin.git
cd GHOST_Digital_Twin
python3 -m venv .venv
source .venv/bin/activate
pip install -e . jupyter
```

`-e` installs the folder itself, without copying it: when the code is edited, Python sees the
change. The data (`data/`) are read next to the code, hence this install rather than a plain
`pip install .`. `jupyter` is only needed for the tutorial.

## Simulate

```python
import ghost_twin
from ghost_twin import control, coronagraph

bench = ghost_twin.Bench()                         # measured DM and Lyot stop, everything in place
state = control.initial_state()                    # 40 nm rms of static aberration, DM flat
zone = coronagraph.zone()                          # 3-5 λ/D half annulus, u > 1: 337 px
modes, frequencies = control.control_modes()       # the 104 Fourier modes of the bench

G = control.efc_jacobian(bench, state, modes, zone)
state = control.ideal_efc(bench, state, G, modes, zone, n_iter=30, plot=True)   # -> results/dig_efc.png
print(state.history[-1]['contrast'])               # ~1e-7

probes = control.sinc_probes()
M = control.iefc_matrix(bench, state, modes, zone, probes)
state = control.dig_iefc(bench, state, M, modes, zone, probes, n_iter=30)
```

To change the bench: `ghost_twin.Bench(dm='gauss')` for Gaussian influence functions,
`lyot='circ'` for an ideal disc of 0.876 D instead of the Lyot stop measured on the bench (the default, `'real'`),
`misregistration=ghost_twin.Misregistration(rotation_deg=5)` to rotate the DM,
`fpm=ghost_twin.Offset(dx_um=5)` to shift the focal-plane mask, `lyot_offset=ghost_twin.LyotOffset(dx=0.01)`
to shift the stop.

## The code

| module | what it does |
|---|---|
| `config.py` | the bench constants, with their sources; `Bench`, `Misregistration`, `Offset`, `LyotOffset` |
| `optics.py` | the pupil, the MFT, the shifted mask, the Zernike polynomials, the phase screens |
| `dm.py` | the BMC 492: the bench grid, the measured or Gaussian IFs, the bench units |
| `coronagraph.py` | the Lyot coronagraph via Babinet, the circular or measured Lyot stop, the contrast image, the dark-hole shapes |
| `cameras.py` | the science camera: bias, dark current, photons, read noise, 16 bits |
| `control.py` | the state, the bench modes and probes, EFC, iEFC, pair-wise probing |
| `figures.py` | the summary figure of a dark hole (`plot=True`) |

The conventions: a phase map is an OPD in nm on 256 × 256 px; the DM command is a vector of
484 nm of OPD, in the bench order (`dm_coord.mat`); u, v are in λ/D.

## The data

| file | what it is |
|---|---|
| `data/ifun_bmc492_92x92.fits` | the 492 measured influence functions of the DM (32 MB) |
| `data/dm_coord.mat` | the position of each actuator on the 24 × 24 grid |
| `data/25CW019#039_FLAT_MAP_COMMANDS.txt` | the vendor flat |
| `data/lyot_stop_20260630.npz` | the Lyot stop seen by the science camera in a pupil plane on 30/06, binarised (`Bench()`, `lyot='real'`) |

These are GHOST bench data: do not make this repository public without the team's agreement.

## The files of this repository

| file | why it is here |
|---|---|
| `README.md` | the front page GitHub shows: this text |
| `tutorial.ipynb` | how to use the twin, step by step, with its outputs |
| `RENAMING.md` | the former French names and their English replacements |
| `pyproject.toml` | the package name and its dependencies; read by `pip install -e .` |
| `.gitignore` | what git must not send: the Python caches, the figures, the environment |
| `ghost_twin/` | the code |
| `data/` | what the code reads from the bench |

No licence for now: without one, the code remains its author's. To be decided with the team
before making the repository public.

## Not yet carried over from the former twin (ghost_pkg, HCIPy)

The measured pupil amplitude, the measured misregistration (the `Misregistration` structure is ready
to receive it) and broadband light. The measured Lyot stop is in since 8 November, and is the default.
