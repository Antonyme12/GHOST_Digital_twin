# The GHOST bench, step by step.
#
# Open this file in VS Code on the bench PC and run the cells one by one ("Run Cell").
# Close the old GUI first: only one program can hold the camera.
# If a cell fails after the connection, run the last cell before trying again.

# %% 1. Connect to the science camera (the mirror is not touched)
import matplotlib.pyplot as plt

from ghost_twin.real_bench import RealBench

bench = RealBench()                              # opens the camera
print('camera window (left, top, right, bottom):', bench.window)

# %% 2. One raw image
exposure_us = bench.set_exposure(2000)           # in µs; the camera answers what it accepted
img = bench.raw_image(n_average=5)               # ADU, the mean of 5 frames
print(f'exposure {exposure_us} µs   shape {img.shape}   min {img.min():.0f} ADU   max {img.max():.0f} ADU')

plt.imshow(img, origin='lower')                  # same orientation as the old GUI
plt.colorbar(label='ADU')
plt.title(f'raw image, {exposure_us} µs')
plt.show()

# %% Last cell. Disconnect: run it before leaving, and before opening the old GUI
bench.close()
print('camera released')
