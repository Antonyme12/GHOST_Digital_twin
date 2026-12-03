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


def ncpa_pattern(rms_nm):
    """A new NCPA pattern for the mirror: a random sum of the Fourier modes, 484 nm of OPD."""
    modes, frequencies = control.control_modes()         # the Fourier modes of the dark hole of config.ini
    weights = np.random.default_rng().normal(size=len(modes))    # one random weight per mode
    pattern = np.zeros(dm.n_actuators())
    for k in range(len(modes)):
        pattern = pattern + weights[k] * modes[k]        # the weighted sum of the modes
    return pattern * rms_nm / np.std(pattern)            # scaled: rms_nm rms over the actuators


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

    def reset(self, rms_nm=10.0):
        """Flattens the mirror, puts a new NCPA pattern on it and returns the image, in contrast."""
        self.previous = np.zeros(dm.n_actuators())       # the mirror forgets its commands
        return self.step(ncpa_pattern(rms_nm))           # the new pattern goes on the mirror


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

    def reset(self, rms_nm=10.0):
        """Flattens the mirror, puts a new NCPA pattern on it and returns the raw image, in ADU."""
        self.previous = np.zeros(dm.n_actuators())       # the mirror forgets its commands
        return self.step(ncpa_pattern(rms_nm))           # the new pattern goes on the mirror

    def close(self):
        """Puts the mirror back on its flat and releases the camera. Run it before leaving."""
        self.bench.close()
