# The checks of the GHOST bench, next to bench.py.
#
# Run these cells in the same window as bench.py ("Run Cell"): they use what its cells have made
# (bench, twin, state, zone, modes, probes, reg, psf, start, M, dug, G, dug_efc, light).
# Each title says after which cell of bench.py the check can be run.
#
# Every image of the bench is shown next to the ones the twin gives for the same operation:
# the twin through the camera of the bench (same exposure, same frames), and the twin without noise.
# The twin has its own aberration (20 nm rms, config.ini): same layout, not the same speckles.
# The figures are in ghost_twin/figures.py.

# %% A. After cell 1, before any other check: what the checks need
import numpy as np

from ghost_twin import cameras, config, control, coronagraph, figures, registration

probe_nm = config.PROBE_UNITS * config.NM_PER_UNIT       # 18.6 nm: the usual amplitude of a probe (config.ini)


def twin_camera(twin_state):
    # the image of the twin as the camera of the bench would record it: same exposure, same number of frames
    return control.image(twin, twin_state, noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)


# %% B. After cell 1: one raw image, at the current exposure
img = bench.raw_image(plot=True)                 # ADU
print(f'exposure {bench.exposure_us} µs   shape {img.shape}   min {img.min():.0f} ADU   max {img.max():.0f} ADU   '
      f'saturated pixels: {(img >= config.MAX_ADU).sum()}')

# %% C. After cell 2: the mirror test. A sine makes two spots, the flat removes them
sine = control.fourier_mode(6, 0, amplitude_nm=probe_nm) # 6 cycles across the pupil, 18.6 nm
bench.flat()                                             # the mirror goes to its flat
before = bench.raw_image()
bench.send_command(sine)                                 # the mirror holds flat + sine
with_sine = bench.raw_image()
bench.flat()                                             # back to the flat
after_sine = bench.raw_image()

y, x = np.unravel_index(np.argmax(with_sine - before), before.shape)    # the brightest spot the sine made
print(f'brightest spot at ({x}, {y}): {(with_sine - before)[y, x]:+.0f} ADU with the sine, '
      f'{(after_sine - before)[y, x]:+.0f} ADU back on the flat   (image maximum with the sine: {with_sine.max():.0f} ADU)')
figures.raw(with_sine - before, 'with the sine, minus the flat')
figures.raw(after_sine - before, 'back on the flat, minus the flat')

# %% D. After cell 2: a sine falls at the same place on the bench and in the twin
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

# %% E. After cell 3, with the source OFF (just before cell 4): the PSF without the mask, bench and twin
dark_psf = bench.raw_image()                     # the dark of the PSF: same exposure, same frames
print(f'PSF at {bench.exposure_us} µs: maximum {psf.max():.0f} ADU   saturated pixels: {(psf >= config.MAX_ADU).sum()}')
# the PSF without the mask: the bench, the twin through the camera, the twin without noise
bench_psf = registration.to_twin_grid((psf - dark_psf) / (psf - dark_psf).max(), reg, bench.window)
twin_psf = coronagraph.psf(state.phase(twin), twin)
twin_psf_camera = cameras.science(twin_psf, np.random.default_rng(), bench.exposure_us, n_average=bench.n_average)
figures.trio(bench_psf, twin_psf_camera, twin_psf, 'PSF without the mask')
print('saved in', bench.save('psf', psf=psf, dark_psf=dark_psf, exposure_us=bench.exposure_us))

# %% F. After cell 5: the mirror on its flat, bench and twin
twin_start = control.image(twin, state)          # the twin, on its flat, without noise
print(f'contrast in the dark hole: bench {coronagraph.contrast(start, zone):.2e}   twin {coronagraph.contrast(twin_start, zone):.2e}')
print(f'pixels without value in the dark hole of the bench (saturated): {np.isnan(start[zone]).sum()}')
figures.trio(start, twin_camera(state), twin_start, 'mirror on its flat', zone)

# %% G. After cell 6 (and F): the same iEFC in the twin
gain = 0.5                                       # the gain of cell 6 of bench.py
after = control.image(bench, dug)                # the bench, with the command of its dark hole
print('saved in', bench.save('iefc_images', start=start, after=after,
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

# %% H. After cell 6: does the model describe the bench? The matrix measured on the bench against the model's, mode by mode
# To reuse a matrix saved earlier, measured for the same dark hole (the file name is printed by cell 6 of bench.py):
# M = np.load(config.SESSIONS_FOLDER / '2026-12-02' / 'HHMMSS_iefc.npz')['matrix']
model_state = control.initial_state(rms_nm=0.0)                  # the model: a flat beam
M_model = control.iefc_matrix(twin, model_state, modes, zone, probes)       # the same matrix, from the model
ratio, correlation = control.matrix_agreement(M, M_model)
print(f'size of the response, bench / model: median {np.median(ratio):.2f}   from {ratio.min():.2f} to {ratio.max():.2f}')
print(f'shape of the response, correlation : median {np.median(correlation):.2f}   worst {correlation.min():.2f}   '
      f'modes below 0.5: {(correlation < 0.5).sum()} of {len(correlation)}')
figures.matrix_agreement(frequencies, ratio, correlation)        # which modes agree, which do not

# %% I. After cell 7 (and F): the same EFC in the twin
gain = 0.1                                       # the gain of cell 7 of bench.py
after_efc = control.image(bench, dug_efc)        # the bench, with the command of its dark hole
print('saved in', bench.save('efc_images', start=start, after=after_efc,
                             contrast=[line['contrast'] for line in dug_efc.history]))

twin_dug_efc = control.efc(twin, state, G, modes, zone, probes, n_iter=10, gain=gain)      # in the twin without noise
twin_after_efc = control.image(twin, twin_dug_efc)
noisy_dug_efc = control.efc(twin, state, G, modes, zone, probes, n_iter=10, gain=gain,     # in the twin through the camera
                            noise=True, exposure_us=bench.exposure_us, n_average=bench.n_average)
print(f'EFC, contrast in the dark hole: bench {coronagraph.contrast(start, zone):.2e} -> {coronagraph.contrast(after_efc, zone):.2e}')
print(f'            twin through the camera {coronagraph.contrast(twin_start, zone):.2e} -> {noisy_dug_efc.history[-1]["contrast"]:.2e}   '
      f'twin without noise -> {twin_dug_efc.history[-1]["contrast"]:.2e}')
figures.trio(after_efc, twin_camera(noisy_dug_efc), twin_after_efc, 'after EFC', zone)

# %% J. After cell 8 (and G): coherent and incoherent light, bench and twin
twin_light = control.coherent_light(twin, twin_dug)      # in the twin, which has no incoherent light
print(f'bench, in the dark hole: coherent {np.nanmean(light.coherent[zone]):.2e}   '
      f'incoherent {np.nanmean(light.incoherent[zone]):.2e}')
print(f'twin,  in the dark hole: coherent {np.nanmean(twin_light.coherent[zone]):.2e}   '
      f'incoherent {np.nanmean(twin_light.incoherent[zone]):.2e}   (its incoherent is the error of the estimate)')
print('saved in', bench.save('coherent_light', command=dug.command, E_real=light.E_real, E_imag=light.E_imag,
                             coherent=light.coherent, incoherent=light.incoherent))
figures.pair(light.coherent, twin_light.coherent, 'coherent light', zone)
figures.pair(light.incoherent, twin_light.incoherent, 'incoherent light', zone)
