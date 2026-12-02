# The GHOST bench, step by step.
#
# Open this file in VS Code on the bench PC and run the cells one by one ("Run Cell").
# Close the old GUI first: only one program can hold the camera.
# If a cell fails after the connection, run the last cell before trying again.
# If cell 5 says that the star is not in the camera window, run find_star.py.

# %% 1. Connect to the science camera (the mirror is not touched)
import matplotlib.pyplot as plt
import numpy as np

from ghost_twin import config, control, coronagraph, registration
from ghost_twin.real_bench import RealBench

probe_nm = config.PROBE_UNITS * config.NM_PER_UNIT       # 18.6 nm: the usual amplitude of a probe (config.ini)

bench = RealBench()                              # opens the camera on a 128 px window around the star (config.ini)
print('camera window (left, top, right, bottom):', bench.window)

# %% 2. One raw image
exposure_us = bench.set_exposure(2000)           # in µs; the camera answers what it accepted
img = bench.raw_image(n_average=5)               # ADU, the mean of 5 frames
print(f'exposure {exposure_us} µs   shape {img.shape}   min {img.min():.0f} ADU   max {img.max():.0f} ADU   '
      f'saturated pixels: {(img >= config.MAX_ADU).sum()}')

plt.imshow(img, origin='lower')                  # same orientation as the old GUI
plt.colorbar(label='ADU')
plt.title(f'raw image, {exposure_us} µs')
plt.show()

# %% 3. Connect to the mirror (nothing is sent: the mirror does not move)
bench.connect_dm()
print('mirror connected')

# %% 4. Mirror test: a sine makes two spots, the flat removes them
bench.flat()                                             # the mirror goes to its flat
before = bench.raw_image(n_average=5)
sine = control.fourier_mode(6, 0, amplitude_nm=probe_nm) # 6 cycles across the pupil, 18.6 nm
bench.send_command(sine)                                 # the mirror holds flat + sine
with_sine = bench.raw_image(n_average=5)
bench.flat()                                             # back to the flat
after = bench.raw_image(n_average=5)

y, x = np.unravel_index(np.argmax(with_sine - before), before.shape)    # the brightest spot the sine made
print(f'brightest spot at ({x}, {y}): {(with_sine - before)[y, x]:+.0f} ADU with the sine, '
      f'{(after - before)[y, x]:+.0f} ADU back on the flat   (image maximum with the sine: {with_sine.max():.0f} ADU)')

bound = (with_sine - before).max()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(with_sine - before, origin='lower', vmin=-bound, vmax=bound, cmap='RdBu_r')
axes[0].set_title('with the sine, minus the flat')
axes[1].imshow(after - before, origin='lower', vmin=-bound, vmax=bound, cmap='RdBu_r')
axes[1].set_title('back on the flat, minus the flat')
plt.show()

# %% 5. Registration: three sines give the star and the orientation of the image
exposure_us = bench.set_exposure(300)            # the spots of the sines must not saturate: lower it if they do
reg = bench.register()                           # three sines, in the window of the camera
print(f'star at ({reg.center[0]:.1f}, {reg.center[1]:.1f}) px of the sensor   (config.ini: {config.STAR_X}, {config.STAR_Y})')
print(f'angle {reg.angle_deg:+.1f}°   mirrored: {reg.mirrored}')
print(f'scale used: {reg.scale} px per λ/D (fixed)   measured by the sines: {reg.measured_scale:.3f} px per cycle')
print('camera window (left, top, right, bottom):', bench.window)

# %% 6. Check: on the grid of the twin, a sine falls where the twin expects it
fx, fy = 5, 3                                            # any frequency: its spots must fall at ±(5, 3) λ/D
sine = control.fourier_mode(fx, fy, amplitude_nm=probe_nm)
before = bench.raw_image(n_average=5)                    # the small window, on the flat
bench.send_command(sine)
plus = bench.raw_image(n_average=5)                      # with the sine
bench.send_command(-sine)
minus = bench.raw_image(n_average=5)                     # with its opposite
bench.flat()

spots = (plus + minus) / 2 - before                      # the spots alone (same recipe as the registration)
on_grid = registration.to_twin_grid(spots, reg, bench.window)    # the same image, on the grid of the twin
u, v = coronagraph.focal_coordinates()                   # λ/D
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(before, origin='lower')
axes[0].set_title('camera window, on the flat (ADU)')
axes[1].imshow(on_grid, origin='lower', extent=[u.min(), u.max(), v.min(), v.max()], cmap='RdBu_r',
               vmin=-np.nanmax(on_grid), vmax=np.nanmax(on_grid))
axes[1].plot([fx, -fx], [fy, -fy], 'k+', ms=14)          # where the two spots are expected
axes[1].contour(u, v, coronagraph.zone().astype(float), levels=[0.5], colors='g', linewidths=0.8)    # the dark hole
axes[1].set(xlim=(-10, 10), ylim=(-10, 10), xlabel='u (λ/D)', ylabel='v (λ/D)',
            title='a sine, on the grid of the twin')        # the spots must fall under the crosses
plt.show()

# %% Last cell. Disconnect: run it before leaving, and before opening the old GUI
bench.close()                                    # the mirror goes back to its flat, the camera is released
print('mirror on its flat, camera released')
