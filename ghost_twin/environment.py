# -*- coding: utf-8 -*-
"""
The environment: a command goes to the mirror, an image comes back. In simulation or on the real bench.

    env = Environment(ghost_twin.Bench())        # the twin; RealBench() for the real bench
    image = env.flatten()                        # the mirror on its flat
    image = env.step(command)                    # command: 484 nm of OPD, added to the flat
    print(env.step_time)                         # the seconds the last step took
"""
import time

import numpy as np

from . import cameras, control, dm


class Environment:
    def __init__(self, bench, state=None, noise=False, exposure_us=cameras.T_CORO_US, n_average=1):
        self.bench = bench                               # config.Bench() (simulation) or RealBench() (the bench)
        self.state = control.initial_state() if state is None else state    # simulation: the static aberration
        self.noise = noise                               # simulation only: the camera noise
        self.exposure_us = exposure_us                   # simulation only, with noise
        self.n_average = n_average                       # simulation only, with noise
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
