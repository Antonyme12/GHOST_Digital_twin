# The GHOST bench, step by step.
#
# Open this file in VS Code on the bench PC and run the cells one by one ("Run Cell").
# Close the old GUI first: only one program can hold the camera.
# If a cell fails after the connection, run the last cell before trying again.
# If cell 5 says that the star is not in the camera window, run find_star.py.
# If a loop stops, bench.flat() puts the mirror back on its flat.
#
# Every image of the bench is shown next to the ones the twin gives for the same operation:
# the twin through the camera of the bench (same exposure, same frames), and the twin without noise.
# The twin has its own aberration (20 nm rms, config.ini): same layout, not the same speckles.
# The figures are in ghost_twin/figures.py.

# %% 1. Connect to the science camera (the mirror is not touched)
import time

import numpy as np

from ghost_twin import cameras, config, control, coronagraph, figures, registration
from ghost_twin.real_bench import RealBench

bench = RealBench()                              # the real bench: the camera, on a 128 px window around the star
twin = config.Bench()                            # the twin: the same functions, in simulation
print('camera window (left, top, right, bottom):', bench.window)

probe_nm = config.PROBE_UNITS * config.NM_PER_UNIT       # 18.6 nm: the usual amplitude of a probe (config.ini)
state = control.initial_state()                  # the mirror on its flat (on the bench only the command is used)
r_in, r_out = 6, 8                               # the dark hole: a half annulus between these two radii, in λ/D
zone = coronagraph.zone(r_in=r_in, r_out=r_out)
modes, frequencies = control.control_modes(r_in=r_in, r_out=r_out)    # the Fourier modes of this dark hole
probes = control.sinc_probes(r_out=r_out)        # two probes of 18.6 nm that light this dark hole


def twin_camera(twin_state):
    # the image of the twin as the camera of the bench would record it: same exposure, same number of frames
    return control.image(twin, twin_state, noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)


# %% 2. One raw image
bench.set_exposure(2000)                         # in µs; the camera keeps the nearest value it can do
bench.n_average = 5                              # the frames averaged in one image
img = bench.raw_image(plot=True)                 # ADU
print(f'exposure {bench.exposure_us} µs   shape {img.shape}   min {img.min():.0f} ADU   max {img.max():.0f} ADU   '
      f'saturated pixels: {(img >= config.MAX_ADU).sum()}')

# %% 3. Connect to the mirror (nothing is sent: the mirror does not move)
bench.connect_dm()
print('mirror connected')

# %% 4. Mirror test: a sine makes two spots, the flat removes them
sine = control.fourier_mode(6, 0, amplitude_nm=probe_nm) # 6 cycles across the pupil, 18.6 nm
bench.flat()                                             # the mirror goes to its flat
before = bench.raw_image()
bench.send_command(sine)                                 # the mirror holds flat + sine
with_sine = bench.raw_image()
bench.flat()                                             # back to the flat
after = bench.raw_image()

y, x = np.unravel_index(np.argmax(with_sine - before), before.shape)    # the brightest spot the sine made
print(f'brightest spot at ({x}, {y}): {(with_sine - before)[y, x]:+.0f} ADU with the sine, '
      f'{(after - before)[y, x]:+.0f} ADU back on the flat   (image maximum with the sine: {with_sine.max():.0f} ADU)')
figures.raw(with_sine - before, 'with the sine, minus the flat')
figures.raw(after - before, 'back on the flat, minus the flat')

# %% 5. Registration: three sines give the star and the orientation of the image
bench.set_exposure(300)                          # the spots of the sines must not saturate: lower it if they do
reg = bench.register()                           # three sines, in the window of the camera
print(f'star at ({reg.center[0]:.1f}, {reg.center[1]:.1f}) px of the sensor   (config.ini: {config.STAR_X}, {config.STAR_Y})')
print(f'angle {reg.angle_deg:+.1f}°   mirrored: {reg.mirrored}')
print(f'scale used: {reg.scale} px per λ/D (fixed)   measured by the sines: {reg.measured_scale:.3f} px per cycle')

# %% 6. Check: a sine falls at the same place on the bench and in the twin
fx, fy = 5, 3                                            # any frequency: its spots must fall at ±(5, 3) λ/D
sine = control.fourier_mode(fx, fy, amplitude_nm=probe_nm)
# on the bench: with the sine, with its opposite, on the flat (raw images, put on the grid of the twin)
bench.send_command(sine)
plus = bench.raw_image()
bench.send_command(-sine)
minus = bench.raw_image()
bench.flat()
on_flat = bench.raw_image()
bench_spots = registration.to_twin_grid((plus + minus) / 2 - on_flat, reg, bench.window)
# in the twin: the same three images
twin_spots = (control.image(twin, state, sine) + control.image(twin, state, -sine)) / 2 - control.image(twin, state)
figures.spots(bench_spots, twin_spots, fx, fy, zone)     # the spots must fall under the crosses

# %% 7. The PSF. Take the focal-plane mask OUT (source ON), then run this cell
bench.set_exposure(30)                           # short: the PSF must not saturate
psf = bench.raw_image(plot=True)
print(f'PSF at {bench.exposure_us} µs: maximum {psf.max():.0f} ADU   saturated pixels: {(psf >= config.MAX_ADU).sum()}')

# %% 8. The darks. Turn the source OFF, then run this cell
dark_psf = bench.raw_image()                     # the dark of the PSF: same exposure, same frames
bench.set_peak(psf, dark_psf)                    # the peak of the PSF: refused if it saturates, saved in config_local.ini
print(f'peak of the PSF: {bench.peak_per_us:.0f} ADU per µs   (the camera of the twin uses {config.PEAK_ADU_PER_US:.0f} until the next restart)')
# the PSF without the mask: the bench, the twin through the camera, the twin without noise
bench_psf = registration.to_twin_grid((psf - dark_psf) / (bench.peak_per_us * bench.exposure_us), reg, bench.window)
twin_psf = coronagraph.psf(state.phase(twin), twin)
twin_psf_camera = cameras.science(twin_psf, np.random.default_rng(), bench.exposure_us, n_average=bench.n_average)
figures.trio(bench_psf, twin_psf_camera, twin_psf, 'PSF without the mask')

bench.set_exposure(2000)                         # the exposure of the coronagraphic images: your choice
bench.dark = bench.raw_image()                   # their dark: same exposure, same frames
print(f'dark at {bench.exposure_us} µs: {bench.dark.mean():.1f} ADU on average')
print('saved in', bench.save('reference', psf=psf, dark_psf=dark_psf, dark=bench.dark,
                             peak_per_us=bench.peak_per_us, exposure_us=bench.exposure_us))

# %% 9. The image in contrast. Source ON, focal-plane mask IN, then run this cell
start = control.image(bench, state)              # the bench, on its flat: the same function as in simulation
twin_start = control.image(twin, state)          # the twin, on its flat, without noise
print(f'contrast in the dark hole: bench {coronagraph.contrast(start, zone):.2e}   twin {coronagraph.contrast(twin_start, zone):.2e}')
print(f'pixels without value in the dark hole of the bench (saturated): {np.isnan(start[zone]).sum()}')
figures.trio(start, twin_camera(state), twin_start, 'mirror on its flat', zone)

# %% 10. iEFC: the matrix is measured, then the loop digs. Bench first, then the same in the twin
gain = 0.5                                       # the gain of the iEFC loop
clock = time.time()
M = control.iefc_matrix(bench, state, modes, zone, probes)       # on the bench: 8 images per mode
print(f'matrix measured in {time.time() - clock:.0f} s')
print('saved in', bench.save('iefc_matrix', matrix=M))
dug = control.iefc(bench, state, M, modes, zone, probes, n_iter=10, gain=gain)
after = control.image(bench, dug)                # the mirror keeps the command of the dark hole
print('saved in', bench.save('iefc', command=dug.command, start=start, after=after,
                             contrast=[line['contrast'] for line in dug.history]))

twin_M = control.iefc_matrix(twin, state, modes, zone, probes)   # in the twin without noise: the same calls
twin_dug = control.iefc(twin, state, twin_M, modes, zone, probes, n_iter=10, gain=gain)
twin_after = control.image(twin, twin_dug)
# in the twin through the camera of the bench: every image of the matrix and of the loop has its noise
noisy_M = control.iefc_matrix(twin, state, modes, zone, probes,
                              noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)
noisy_dug = control.iefc(twin, state, noisy_M, modes, zone, probes, n_iter=10, gain=gain,
                         noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)
print(f'iEFC, contrast in the dark hole: bench {coronagraph.contrast(start, zone):.2e} -> {coronagraph.contrast(after, zone):.2e}')
print(f'            twin through the camera {coronagraph.contrast(twin_start, zone):.2e} -> {noisy_dug.history[-1]["contrast"]:.2e}   '
      f'twin without noise -> {twin_dug.history[-1]["contrast"]:.2e}')
figures.trio(after, twin_camera(noisy_dug), twin_after, 'after iEFC', zone)

# %% 11. Does the model describe the bench? The matrix measured on the bench against the model's, mode by mode
# To reuse a matrix saved earlier, measured for the same dark hole (the file name is printed by cell 10):
# M = np.load(config.SESSIONS_FOLDER / '2026-12-02' / 'HHMMSS_iefc_matrix.npz')['matrix']
model_state = control.initial_state(rms_nm=0.0)                  # the model: a flat beam
M_model = control.iefc_matrix(twin, model_state, modes, zone, probes)       # the same matrix, from the model
ratio, correlation = control.matrix_agreement(M, M_model)
print(f'size of the response, bench / model: median {np.median(ratio):.2f}   from {ratio.min():.2f} to {ratio.max():.2f}')
print(f'shape of the response, correlation : median {np.median(correlation):.2f}   worst {correlation.min():.2f}   '
      f'modes below 0.5: {(correlation < 0.5).sum()} of {len(correlation)}')
figures.matrix_agreement(frequencies, ratio, correlation)        # which modes agree, which do not

# %% 12. EFC: pair-wise probing estimates the field, the Jacobian comes from the model. Bench, then twin
gain = 0.1                                                       # the gain of the EFC loop (0.5 goes up again on the bench: 02/12)
model_state = control.initial_state(rms_nm=0.0)                  # the model: a flat beam
G_model = control.efc_jacobian(twin, model_state, modes, zone)
dug_efc = control.efc(bench, state, G_model, modes, zone, probes, n_iter=10, gain=gain)    # the bench starts again from its flat
after_efc = control.image(bench, dug_efc)
print('saved in', bench.save('efc', command=dug_efc.command, start=start, after=after_efc,
                             contrast=[line['contrast'] for line in dug_efc.history]))

twin_dug_efc = control.efc(twin, state, G_model, modes, zone, probes, n_iter=10, gain=gain)    # in the twin without noise
twin_after_efc = control.image(twin, twin_dug_efc)
noisy_dug_efc = control.efc(twin, state, G_model, modes, zone, probes, n_iter=10, gain=gain,   # in the twin through the camera
                            noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)
print(f'EFC, contrast in the dark hole: bench {coronagraph.contrast(start, zone):.2e} -> {coronagraph.contrast(after_efc, zone):.2e}')
print(f'            twin through the camera {coronagraph.contrast(twin_start, zone):.2e} -> {noisy_dug_efc.history[-1]["contrast"]:.2e}   '
      f'twin without noise -> {twin_dug_efc.history[-1]["contrast"]:.2e}')
figures.trio(after_efc, twin_camera(noisy_dug_efc), twin_after_efc, 'after EFC', zone)

# %% 13. Coherent and incoherent light, pixel by pixel (pair-wise probing). Bench, then twin
bench_state, twin_state = dug, twin_dug          # the dark holes of iEFC; put (state, state) to look at the flat
light = control.coherent_light(bench, bench_state)       # on the bench: 7 images (3 probes, both signs, and no probe)
twin_light = control.coherent_light(twin, twin_state)    # in the twin, which has no incoherent light
print(f'bench, in the dark hole: coherent {np.nanmean(light.coherent[zone]):.2e}   '
      f'incoherent {np.nanmean(light.incoherent[zone]):.2e}')
print(f'twin,  in the dark hole: coherent {np.nanmean(twin_light.coherent[zone]):.2e}   '
      f'incoherent {np.nanmean(twin_light.incoherent[zone]):.2e}   (its incoherent is the error of the estimate)')
print('saved in', bench.save('coherent_light', command=bench_state.command, E_real=light.E_real, E_imag=light.E_imag,
                             coherent=light.coherent, incoherent=light.incoherent))
figures.pair(light.coherent, twin_light.coherent, 'coherent light', zone)
figures.pair(light.incoherent, twin_light.incoherent, 'incoherent light', zone)

# %% Last cell. Disconnect: run it before leaving, and before opening the old GUI
bench.close()                                    # the mirror goes back to its flat, the camera is released
print('mirror on its flat, camera released')
