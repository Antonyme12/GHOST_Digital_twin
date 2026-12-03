# The GHOST bench: from the connection to a dark hole.
# Run the cells one by one in VS Code on the bench PC. Close the old GUI first.
# If a cell fails, run the last cell before trying again. The checks are in bench_checks.py.

# %% 1. Connect: the camera, the mirror, the dark hole
import numpy as np

from ghost_twin import config, control, coronagraph
from ghost_twin.real_bench import RealBench

bench = RealBench()                              # the camera, on a 128 px window around the star
bench.connect_dm()                               # the mirror (nothing is sent: it does not move)
twin = config.Bench()                            # the twin: the model that EFC uses

state = control.initial_state()                  # the mirror on its flat
zone = coronagraph.zone(r_in=6, r_out=8)         # the dark hole: a half annulus, in λ/D
modes, frequencies = control.control_modes(r_in=6, r_out=8)     # the Fourier modes of this dark hole
probes = control.sinc_probes(r_out=8)            # two probes of 18.6 nm that light this dark hole

# %% 2. Registration: three sines give the star and the orientation of the image
bench.set_exposure(300)                          # the spots of the sines must not saturate
reg = bench.register()
print(f'star at ({reg.center[0]:.1f}, {reg.center[1]:.1f}) px   angle {reg.angle_deg:+.1f}°   mirrored: {reg.mirrored}')

# %% 3. The PSF. Take the focal-plane mask OUT (source ON), then run this cell
bench.set_exposure(30)                           # short: the PSF must not saturate
psf = bench.raw_image(plot=True)

# %% 4. The darks. Turn the source OFF, then run this cell
bench.set_peak(psf, bench.raw_image())           # the peak of the PSF, with its dark (same exposure)
bench.set_exposure(2000)                         # the exposure of the coronagraphic images: your choice
bench.dark = bench.raw_image()                   # their dark
print(f'peak of the PSF: {bench.peak_per_us:.0f} ADU per µs')

# %% 5. The image in contrast. Source ON, focal-plane mask IN, then run this cell
start = control.image(bench, state, plot=True)   # the same function as in simulation
print(f'contrast in the dark hole: {coronagraph.contrast(start, zone):.2e}')

# %% 6. iEFC: the matrix is measured on the bench, then the loop digs
M = control.iefc_matrix(bench, state, modes, zone, probes)       # 8 images per mode
dug = control.iefc(bench, state, M, modes, zone, probes, gain=0.5, n_iter=10)
print('saved in', bench.save('iefc', matrix=M, command=dug.command))

# %% 7. EFC: pair-wise probing estimates the field, the matrix comes from the twin
G = control.efc_jacobian(twin, control.initial_state(rms_nm=0.0), modes, zone)   # the model: a flat beam
dug_efc = control.efc(bench, state, G, modes, zone, probes, gain=0.1, n_iter=10)
print('saved in', bench.save('efc', command=dug_efc.command))

# %% 8. Coherent and incoherent light in the dark hole (pair-wise probing)
light = control.coherent_light(bench, dug)       # 7 images
print(f'coherent {np.nanmean(light.coherent[zone]):.2e}   incoherent {np.nanmean(light.incoherent[zone]):.2e}')

# %% Last cell. Disconnect: run it before leaving, and before opening the old GUI
bench.close()                                    # the mirror goes back to its flat, the camera is released
