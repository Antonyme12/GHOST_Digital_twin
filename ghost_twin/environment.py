# -*- coding: utf-8 -*-
"""
The environments: a command goes to the mirror, an image comes back.

Two classes with the same functions, one for the simulation and one for the real bench.
Nothing has to be created before them.

    env = EnvironmentSimu()                      # the twin; on the bench PC: EnvironmentBench()
    image = env.reset()                          # the mirror flat, then a new NCPA pattern on it
    image = env.step(command)                    # command: 484 nm of OPD, added to what the mirror holds
    image = env.flatten()                        # the mirror back on its flat
    print(env.previous)                          # what the mirror holds: the sum of the commands
    print(env.step_time)                         # the seconds the last step took

The image of the simulation is in contrast (161 x 161). The image of the bench is raw: ADU, on
the window of the camera, nothing subtracted. The source and the darks are left to the user.
"""
import time

import numpy as np

from . import cameras, config, control, dm


def ncpa_pattern(rms_nm, exponent=2.0, tip_tilt=False):
    """A new NCPA pattern for the mirror: a random map with a PSD in f^-exponent, one value per actuator (484 nm of OPD).

    Same construction as HCIPy's make_power_law_error. exponent = 0 gives white noise;
    2 to 4 give smooth maps, where the large shapes dominate.
    tip_tilt: True keeps the tip and the tilt of the map; False removes them, like the piston.
    """
    n = config.N_ACT                                     # the mirror is a grid of 24 x 24 actuators
    # 1. white noise on the grid of the actuators
    noise = np.random.default_rng().normal(size=(n, n))
    # 2. the weight of each spatial frequency: f^(-exponent/2) in amplitude, so f^-exponent in PSD
    fx, fy = np.meshgrid(np.fft.fftfreq(n), np.fft.fftfreq(n))
    f = np.hypot(fx, fy)                                 # the spatial frequency, in cycles per actuator
    f[0, 0] = 1.0                                        # avoids a division by zero
    weight = f ** (-exponent / 2.0)
    weight[0, 0] = 0.0                                   # no piston
    # 3. the weighted noise, back as a map
    full_map = np.real(np.fft.ifft2(np.fft.fft2(noise) * weight))
    # 4. one value per actuator
    gx, gy = dm.bench_grid()                             # where the 492 actuators are on the grid
    kept = dm.active_actuators()                         # the 484 the twin drives
    pattern = full_map[gy[kept], gx[kept]]
    # 5. without tip_tilt: the plane that the beam sees in the map is removed (its piston, its tip and its tilt)
    if not tip_tilt:
        xn, yn = dm.normalized_positions()               # where the actuators are, in pupil diameters
        in_pupil = np.hypot(xn, yn) <= 0.5               # the actuators under the beam
        plane = np.column_stack([np.ones(len(xn)), xn, yn])              # piston, tip, tilt
        coefficients = np.linalg.lstsq(plane[in_pupil], pattern[in_pupil], rcond=None)[0]    # the plane closest to the map, under the beam
        pattern = pattern - plane @ coefficients         # removed on the whole mirror
    # 6. scaled to rms_nm
    return pattern * rms_nm / np.sqrt(np.mean(pattern ** 2))    # rms_nm rms over the actuators


class EnvironmentSimu:
    """The environment in simulation: the twin and its static aberration."""

    def __init__(self, noise=False, exposure_us=cameras.T_CORO_US, n_average=1):
        self.bench = config.Bench()                      # the twin: the measured mirror and Lyot stop
        self.state = control.initial_state()             # the static aberration of config.ini, the mirror on its flat
        self.noise = noise                               # True: the image as the science camera sees it
        self.exposure_us = exposure_us                   # only with noise
        self.n_average = n_average                       # only with noise
        self.previous = np.zeros(dm.n_actuators())       # what the mirror holds: the sum of the commands
        self.step_time = None                            # the seconds the last step took

    def step(self, command):
        """Adds `command` (484 nm of OPD) to what the mirror holds and returns the image, in contrast."""
        clock = time.time()
        self.previous = self.previous + command          # the commands add up
        image = control.image(self.bench, self.state, self.previous, noise=self.noise,
                              exposure_us=self.exposure_us, n_average=self.n_average)
        self.step_time = time.time() - clock
        return image

    def flatten(self):
        """Puts the mirror on its flat and returns the image, in contrast."""
        self.previous = np.zeros(dm.n_actuators())       # nothing is left on the mirror
        return self.step(np.zeros(dm.n_actuators()))

    def reset(self, rms_nm=10.0, exponent=2.0, tip_tilt=False):
        """Flattens the mirror, puts a new NCPA pattern on it and returns the image, in contrast."""
        self.previous = np.zeros(dm.n_actuators())       # the mirror forgets its commands
        return self.step(ncpa_pattern(rms_nm, exponent, tip_tilt))       # the new pattern goes on the mirror


class EnvironmentBench:
    """The environment on the real bench: its camera and its mirror. The images are raw: ADU, on the camera window."""

    def __init__(self, exposure_us=2000):
        from .real_bench import RealBench                # the bench code only runs on the bench PC
        self.bench = RealBench()                         # the camera, on its window around the star
        try:
            self.bench.connect_dm()                      # the mirror (nothing is sent: it does not move)
            self.bench.set_exposure(exposure_us)         # the exposure of every image, in µs
        except BaseException:
            self.bench.close()                           # a start that fails must not keep the camera
            raise
        self.previous = np.zeros(dm.n_actuators())       # what the mirror holds: the sum of the commands
        self.step_time = None                            # the seconds the last step took

    def step(self, command):
        """Adds `command` (484 nm of OPD) to what the mirror holds and returns the raw image, in ADU."""
        clock = time.time()
        total = self.previous + command                  # the commands add up
        self.bench.send_command(total)                   # refused above the limit: then nothing changes
        self.previous = total                            # what the mirror holds now
        image = self.bench.raw_image()                   # the camera takes the image: nothing is subtracted
        self.step_time = time.time() - clock
        return image

    def flatten(self):
        """Puts the mirror on its flat and returns the raw image, in ADU."""
        self.previous = np.zeros(dm.n_actuators())       # nothing is left on the mirror
        return self.step(np.zeros(dm.n_actuators()))

    def reset(self, rms_nm=10.0, exponent=2.0, tip_tilt=False):
        """Flattens the mirror, puts a new NCPA pattern on it and returns the raw image, in ADU."""
        self.previous = np.zeros(dm.n_actuators())       # the mirror forgets its commands
        return self.step(ncpa_pattern(rms_nm, exponent, tip_tilt))       # the new pattern goes on the mirror

    def close(self):
        """Puts the mirror back on its flat and releases the camera. Run it before leaving."""
        self.bench.close()
