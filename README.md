# GHOST Digital Twin

A simulation of the GHOST bench (ESO) in its dark-hole configuration, written in numpy.
It models the BMC 492 deformable mirror, the classical Lyot coronagraph (4 λ/D mask, the Lyot
stop measured on the bench) and the science camera, at 770 nm.
The same functions run on the simulation and on the real bench.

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

Python 3.10 or later.

## Start

Three notebooks, to run cell by cell. The last two need the bench PC:

- `tutorial_onlysimu.ipynb` runs on the twin alone: the PSF, the coronagraphic image,
  the EFC and iEFC matrices, a dark hole with each, the coherent light, then the ELT pupils
  and the water vapour.
- `tutorial_onbench.ipynb` runs the same commands on the real bench.
- `RL_tutorial.ipynb` shows the two environments, `EnvironmentSimu` and `EnvironmentBench`:
  a command goes to the mirror, an image comes back.

Units:

- Phase maps and DM commands are in nm of OPD. A command has 484 values, added to the flat.
- Images are in contrast: 1 is the peak of the PSF without the focal-plane mask. They are 161 × 161 px, 4 px per λ/D.
- Focal coordinates u, v are in λ/D.

## Simulation or bench

Every function takes the bench as its first argument.

```python
bench = ghost_twin.Bench()                 # the simulation
bench = RealBench()                        # the real bench (ghost_twin.real_bench)

image = control.image(bench, state, command)
```

On the bench PC, run `bench.py` cell by cell in VS Code. It goes from the connection to a dark
hole. `bench_checks.py` compares each step with the twin. `find_star.py` finds the star when it
has left the camera window.

Measured on the bench on 2 December 2026, in a 6–8 λ/D dark hole: iEFC converges with a gain
of 1. EFC, whose matrix comes from the twin, converges only with a gain of 0.1.

The simulated bench can be changed:

```python
ghost_twin.Bench(dm='gauss')                                    # Gaussian influence functions
ghost_twin.Bench(lyot='circ')                                   # a disc of 0.876 D instead of the measured stop
ghost_twin.Bench(misregistration=ghost_twin.Misregistration(rotation_deg=5))    # the DM rotated by 5°
ghost_twin.Bench(fpm=ghost_twin.Offset(dx_um=5))                # the focal-plane mask shifted by 5 µm
ghost_twin.Bench(lyot_offset=ghost_twin.LyotOffset(dx=0.01))    # the Lyot stop shifted by 1 % of D
ghost_twin.Bench(pupil='elt_asymmetric')                        # the ELT pupil, one wide spider ('elt_symmetric': six equal)
```

The water vapour of METIS is played by the mirror, on the twin and on the bench:

```python
vapour = WaterVapour()                     # ghost_twin.residuals
image = control.image(bench, state, state.command + vapour.command(t))    # t: the step of the wind
```

## The code

| file | content |
|---|---|
| `config.ini` | every number of the bench, with its source |
| `ghost_twin/config.py` | reads `config.ini`; `Bench`, `Misregistration`, `Offset`, `LyotOffset` |
| `ghost_twin/optics.py` | pupil, Fourier transforms, Zernike polynomials, phase screens |
| `ghost_twin/pupil.py` | the ELT pupils, symmetric and asymmetric (simulation only) |
| `ghost_twin/dm.py` | the BMC 492, with measured or Gaussian influence functions |
| `ghost_twin/coronagraph.py` | the Lyot coronagraph, the image in contrast, the dark-hole zones |
| `ghost_twin/cameras.py` | the science camera: photon noise, read noise, dark, 16 bits |
| `ghost_twin/control.py` | the state, the modes, the probes, EFC, iEFC, pair-wise probing |
| `ghost_twin/figures.py` | the figures |
| `ghost_twin/environment.py` | `EnvironmentSimu` and `EnvironmentBench`: `step(command)` returns the image |
| `ghost_twin/residuals.py` | `WaterVapour`: the water vapour of METIS, as a mirror command |
| `ghost_twin/real_bench.py` | the camera and the mirror of the real bench |
| `ghost_twin/registration.py` | where the star is on the camera and how the image is oriented |

## The data

`data/` holds what the code reads from the bench: the 492 measured influence functions of the
DM, the position of the actuators, the vendor flat, and the Lyot stop imaged on 30 June 2026.
It also holds the two ELT pupil masks of METIS.

## Not in the twin yet

The measured pupil amplitude, the measured misregistration, broadband light and incoherent light.
