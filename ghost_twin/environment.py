# -*- coding: utf-8 -*-
"""
The environments: a command goes to the mirror, an image comes back.

Two classes with the same functions, one for the simulation and one for the real bench.
Nothing has to be created before them.

    env = EnvironmentSimu()                      # the twin; on the bench PC: EnvironmentBench()
    image = env.flatten()                        # the mirror on its flat
    image = env.step(command)                    # command: 484 nm of OPD, added to the flat
    print(env.step_time)                         # the seconds the last step took

The image of the simulation is in contrast (161 x 161). The image of the bench is raw: ADU, on
the window of the camera, nothing subtracted. The source and the darks are left to the user.
"""
import time

import numpy as np

from . import cameras, config, control, dm


class EnvironmentSimu:
    """The environment in simulation: the twin and its static aberration."""

    def __init__(self, noise=False, exposure_us=cameras.T_CORO_US, n_average=1):
        self.bench = config.Bench()                      # the twin: the measured mirror and Lyot stop
        self.state = control.initial_state()             # the static aberration of config.ini, the mirror on its flat
        self.noise = noise                               # True: the image as the science camera sees it
        self.exposure_us = exposure_us                   # only with noise
        self.n_average = n_average                       # only with noise
        self.step_time = None                            # the seconds the last step took

    def step(self, command):
        """Sends `command` to the mirror (484 nm of OPD, added to the flat) and returns the image, in contrast."""
        clock = time.time()
        image = control.image(self.bench, self.state, command, noise=self.noise,
                              exposure_us=self.exposure_us, n_average=self.n_average)
        self.step_time = time.time() - clock
        return image

    def flatten(self):
        """Puts the mirror on its flat and returns the image, in contrast."""
        return self.step(np.zeros(dm.n_actuators()))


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
        self.step_time = None                            # the seconds the last step took

    def step(self, command):
        """Sends `command` to the mirror (484 nm of OPD, added to the flat) and returns the raw image, in ADU."""
        clock = time.time()
        self.bench.send_command(command)                 # the mirror takes the command
        image = self.bench.raw_image()                   # the camera takes the image: nothing is subtracted
        self.step_time = time.time() - clock
        return image

    def flatten(self):
        """Puts the mirror on its flat and returns the raw image, in ADU."""
        return self.step(np.zeros(dm.n_actuators()))

    def close(self):
        """Puts the mirror back on its flat and releases the camera. Run it before leaving."""
        self.bench.close()
