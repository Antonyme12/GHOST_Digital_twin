# Find the star on the whole sensor of the science camera.
#
# Only needed when the star is no longer in the 128 px window that bench.py opens
# (bench.py then says: "the star is not in the camera window").
# Close the old GUI and bench.py first, then run this file (the "Run Python File" button).
# It prints two numbers: write them in config.ini, section [bench], star_x_px and star_y_px.

import matplotlib.pyplot as plt

from ghost_twin.real_bench import RealBench

bench = RealBench()                              # opens the camera where config.ini says the star is
try:
    bench.set_window()                           # the whole sensor instead (no image was taken yet)
    exposure_us = bench.set_exposure(300)        # the spots of the sines must not saturate: lower it if they do
    bench.connect_dm()
    reg = bench.register()                       # three sines: their spots give the star
    img = bench.raw_image(n_average=5)
finally:
    bench.close()                                # the mirror goes back to its flat, the camera is released

print(f'star at ({reg.center[0]:.1f}, {reg.center[1]:.1f}) px of the sensor')
print('Write these two numbers in config.ini, section [bench]: star_x_px and star_y_px.')

plt.imshow(img, origin='lower')
plt.plot(reg.center[0], reg.center[1], 'r+', ms=20)      # the star found
plt.title(f'whole sensor, {exposure_us} µs: the cross is the star')
plt.show()
