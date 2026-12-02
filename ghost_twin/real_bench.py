# -*- coding: utf-8 -*-
"""
The real GHOST bench, seen from the twin.

This is the only file that talks to the hardware and that knows its units (ADU,
sensor pixels). The rest of the twin keeps its own: nm, λ/D, contrast.

It needs the Thorlabs camera library (`thorlabs_tsi_sdk`), installed on the bench
PC only. The library is imported when a RealBench is created, never before: the
rest of the twin runs on any computer.

    bench = RealBench()                      # opens the science camera
    exposure_us = bench.set_exposure(2000)   # in µs; returns what the camera accepted
    img = bench.raw_image(n_average=5)       # ADU, 128 x 128
    bench.close()                            # always, at the end

Only one program can hold the camera: close the old GUI before, and call
`close()` before opening it again.
"""
import numpy as np

# --- the window read on the sensor of the science camera -----------------------
CAMERA_CENTER_X = 892                    # px on the sensor, where the PSF falls (bench code: approxcenx = 992 - 100)
CAMERA_CENTER_Y = 444                    # px on the sensor (bench code: approxceny)
CAMERA_SIZE = 128                        # px, the side of the window (bench code: rawimsize)
CAMERA_TIMEOUT_MS = 2000                 # ms, the longest wait for one frame


def camera_window(center_x=CAMERA_CENTER_X, center_y=CAMERA_CENTER_Y, size=CAMERA_SIZE):
    """The window read on the sensor: (left, top, right, bottom) in px, both ends included.

    The corner is rounded to a multiple of 4 px, as the bench code does (connect_TLcam).
    """
    left = int(np.rint((center_x - size / 2) / 4) * 4)       # 828 for the default values
    top = int(np.rint((center_y - size / 2) / 4) * 4)        # 380
    return (left, top, left + size - 1, top + size - 1)      # (828, 380, 955, 507)


class RealBench:
    """The science camera of the bench. The deformable mirror comes in a later step: here it is not touched."""

    def __init__(self, camera_index=0):
        # 1. the camera library: it only exists on the bench PC
        try:
            from thorlabs_tsi_sdk.tl_camera import TLCameraSDK
        except ImportError as error:
            raise ImportError('thorlabs_tsi_sdk is not installed: a RealBench only runs on the bench PC.') from error
        # 2. start the library and look for the cameras
        self.sdk = TLCameraSDK()
        try:
            cameras = self.sdk.discover_available_cameras()     # the serial numbers of the cameras found
            if not cameras:
                raise RuntimeError('No camera detected: is another program (the old GUI) still connected?')
            # 3. open the science camera and read only the window around the PSF
            self.camera = self.sdk.open_camera(cameras[camera_index])
            self.camera.image_poll_timeout_ms = CAMERA_TIMEOUT_MS
            self.camera.roi = camera_window()
            self.window = tuple(self.camera.roi)                # what the camera accepted: (left, top, right, bottom)
        except Exception:
            self.sdk.dispose()                                  # a failed connection must not keep the library busy
            raise
        # 4. the exposure the camera has now, in µs
        self.exposure_us = int(self.camera.exposure_time_us)

    def set_exposure(self, exposure_us):
        """Sets the exposure, in µs, and returns the one the camera accepted.

        The camera has a minimum (29 µs): below it, the value returned is not the value asked.
        Use the returned value to normalise an image.
        """
        self.camera.exposure_time_us = int(exposure_us)         # ask
        self.exposure_us = int(self.camera.exposure_time_us)    # read back what the camera really uses
        return self.exposure_us

    def raw_image(self, n_average=1):
        """One image in ADU, (CAMERA_SIZE, CAMERA_SIZE): the mean of `n_average` frames.

        Nothing is subtracted: the dark and the normalisation come in the next step.
        """
        self.camera.frames_per_trigger_zero_for_unlimited = 1   # one frame per trigger
        self.camera.arm(2)                                      # get the camera ready, with room for 2 frames
        frames = []
        try:
            for i in range(n_average):
                self.camera.issue_software_trigger()            # take one frame
                frame = self.camera.get_pending_frame_or_null() # wait for it, CAMERA_TIMEOUT_MS at most
                if frame is None:
                    raise RuntimeError('Camera timeout: no frame received.')
                frames.append(np.array(frame.image_buffer, dtype=float))    # a copy of the frame, in ADU
        finally:
            self.camera.disarm()                                # always release the camera, even after an error
        return np.mean(frames, axis=0)                          # the mean frame

    def close(self):
        """Releases the camera and its library. Without it, no other program can connect."""
        try:
            self.camera.dispose()                               # the camera
        finally:
            self.sdk.dispose()                                  # the library, even if the camera refused
