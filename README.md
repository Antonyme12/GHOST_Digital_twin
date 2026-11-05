# GHOST Digital Twin

The digital twin of the GHOST bench (ESO) in its dark-hole configuration: a BMC 492 DM corrects,
a classical Lyot coronagraph (4 λ/D focal-plane mask, 0.876 D Lyot stop) blocks the star, and a
dark hole is dug by EFC, iEFC or pair-wise probing.

The code is written in numpy, without HCIPy. It has the same architecture as Morisot, the MITHiC
twin: independent functions that a script chains together, and a frozen state passed from step
to step. Everything is ideal by default: measured DM but no misregistration, masks in place,
no noise.

The function and variable names are in French (`depart`, `creuser_iefc`, `commande`…): they
match the original version of the code.

## Install

```bash
git clone https://github.com/Antonyme12/GHOST_Digital_Twin.git
cd GHOST_Digital_Twin
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

`-e` installs the folder itself, without copying it: when the code is edited, Python sees the
change. The data (`donnees/`) are read next to the code, hence this install rather than a plain
`pip install .`.

## Simulate

```python
import ghost_twin
from ghost_twin import controle, coronographe

banc = ghost_twin.Banc()                        # measured DM, everything in place
etat = controle.depart()                        # 40 nm rms of static aberration, DM flat
zone = coronographe.zone()                      # 3-5 λ/D half annulus, u > 1: 337 px
modes, frequences = controle.modes_controle()   # the 104 Fourier modes of the bench

G = controle.jacobien_efc(banc, etat, modes, zone)
etat = controle.ideal_efc(banc, etat, G, modes, zone, n_iter=30, plot=True)   # -> resultats/creuser_efc.png
print(etat.journal[-1]['contraste'])           # ~1e-7

sondes = controle.sondes_sinc()
M = controle.matrice_iefc(banc, etat, modes, zone, sondes)
etat = controle.creuser_iefc(banc, etat, M, modes, zone, sondes, n_iter=30)
```

To change the bench: `ghost_twin.Banc(dm='gauss')` for Gaussian influence functions,
`misregistration=ghost_twin.Misregistration(rotation_deg=5)` to rotate the DM,
`fpm=ghost_twin.Decalage(dx_um=5)` to shift the focal-plane mask.

## The code

| module | what it does |
|---|---|
| `config.py` | the bench constants, with their sources; `Banc`, `Misregistration`, `Decalage` |
| `optique.py` | the pupil, the MFT, the shifted mask, the Zernike polynomials, the phase screens |
| `dm.py` | the BMC 492: the bench grid, the measured or Gaussian IFs, the bench units |
| `coronographe.py` | the Lyot coronagraph via Babinet, the contrast image, the dark-hole shapes |
| `cameras.py` | the science camera: bias, dark current, photons, read noise, 16 bits |
| `controle.py` | the state, the bench modes and probes, EFC, iEFC, pair-wise probing |
| `figures.py` | the summary figure of a dark hole (`plot=True`) |

The conventions: a phase map is an OPD in nm on 256 × 256 px; the DM command is a vector of
484 nm of OPD, in the bench order (`dm_coord.mat`); u, v are in λ/D.

## The data

| file | what it is |
|---|---|
| `donnees/ifun_bmc492_92x92.fits` | the 492 measured influence functions of the DM (32 MB) |
| `donnees/dm_coord.mat` | the position of each actuator on the 24 × 24 grid |
| `donnees/25CW019#039_FLAT_MAP_COMMANDS.txt` | the vendor flat |

These are GHOST bench data: do not make this repository public without the team's agreement.

## The files of this repository

| file | why it is here |
|---|---|
| `README.md` | the front page GitHub shows: this text |
| `pyproject.toml` | the package name and its dependencies; read by `pip install -e .` |
| `.gitignore` | what git must not send: the Python caches, the figures, the environment |
| `ghost_twin/` | the code |
| `donnees/` | what the code reads from the bench |

No licence for now: without one, the code remains its author's. To be decided with the team
before making the repository public.

## Not yet carried over from the former twin (ghost_pkg, HCIPy)

The measured shape of the Lyot stop, the measured pupil amplitude, the measured misregistration
(the `Misregistration` structure is ready to receive it) and broadband light.
