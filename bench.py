# The GHOST bench, step by step.
#
# Open this file in VS Code on the bench PC and run the cells one by one ("Run Cell").
# Close the old GUI first: only one program can hold the camera.
# If a cell fails after the connection, run the last cell before trying again.

# %% 1. Connect to the science camera (the mirror is not touched)
import matplotlib.pyplot as plt
import numpy as np

from ghost_twin import control
from ghost_twin.real_bench import RealBench

bench = RealBench()                              # opens the camera on its whole sensor
print('camera window (left, top, right, bottom):', bench.window)

# %% 2. One raw image of the whole sensor
exposure_us = bench.set_exposure(2000)           # in µs; the camera answers what it accepted
img = bench.raw_image(n_average=5)               # ADU, the mean of 5 frames
print(f'exposure {exposure_us} µs   shape {img.shape}   min {img.min():.0f} ADU   max {img.max():.0f} ADU   '
      f'saturated pixels: {(img >= 65535).sum()}')

plt.imshow(img, origin='lower')                  # same orientation as the old GUI
plt.colorbar(label='ADU')
plt.title(f'raw image, {exposure_us} µs')
plt.show()

# %% 3. Connect to the mirror (nothing is sent: the mirror does not move)
bench.connect_dm()
state = bench.dm_state()                         # what the mirror was given last: 492 values
print(f'mirror state: {len(state)} values between {state.min():.3f} and {state.max():.3f}')
print(f'largest difference with the flat of the twin: {np.abs(state - bench.flat_units).max():.4f} units')

# %% 4. Mirror test: a sine makes two spots, the flat removes them
bench.flat()                                             # the mirror goes to its flat
before = bench.raw_image(n_average=5)
sine = control.fourier_mode(6, 0, amplitude_nm=18.6)     # 6 cycles across the pupil, 18.6 nm
bench.send_command(sine)                                 # the mirror holds flat + sine
with_sine = bench.raw_image(n_average=5)
bench.flat()                                             # back to the flat
after = bench.raw_image(n_average=5)

y, x = np.unravel_index(np.argmax(with_sine - before), before.shape)    # the brightest spot the sine made
print(f'brightest spot at ({x}, {y}): {(with_sine - before)[y, x]:+.0f} ADU with the sine, '
      f'{(after - before)[y, x]:+.0f} ADU back on the flat')

bound = (with_sine - before).max()
fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].imshow(with_sine - before, origin='lower', vmin=-bound, vmax=bound, cmap='RdBu_r')
axes[0].set_title('with the sine, minus the flat')
axes[1].imshow(after - before, origin='lower', vmin=-bound, vmax=bound, cmap='RdBu_r')
axes[1].set_title('back on the flat, minus the flat')
for ax in axes:
    ax.set(xlim=(x - 80, x + 80), ylim=(y - 80, y + 80))    # zoom around the spots
plt.show()

# %% Last cell. Disconnect: run it before leaving, and before opening the old GUI
bench.close()                                    # the mirror goes back to its flat, the camera is released
print('mirror on its flat, camera released')
