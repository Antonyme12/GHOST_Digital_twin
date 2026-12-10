# -*- coding: utf-8 -*-
"""
The real GHOST bench, seen from the twin.

This is the only file that talks to the hardware and that knows its units (ADU,
sensor pixels, mirror units). The rest of the twin keeps its own: nm, λ/D, contrast.

It needs two libraries that are installed on the bench PC only: `thorlabs_tsi_sdk`
(the science camera) and `CacaoInterfaceWrap` (the deformable mirror). They are
imported when they are used, never before: the rest of the twin runs on any computer.

    bench = RealBench()                      # opens the science camera, on a window around the star
    bench.set_exposure(2000)                 # in µs; returns what the camera accepted
    bench.n_average = 5                      # the frames averaged in one image
    raw = bench.raw_image()                  # ADU: every image is taken with it, darks and PSF included
    bench.connect_dm()                       # opens the mirror; nothing is sent
    bench.send_command(command_nm)           # the mirror holds flat + command
    bench.flat()                             # back to the flat
    reg = bench.register()                   # three sines: the star and the orientation of the image
    bench.close()                            # always, at the end

For an image in contrast, the bench must be given two things, taken with `raw_image`:

    bench.dark = dark                        # an image with the source off, same exposure, same frames
    bench.set_peak(psf, dark_psf)            # the peak of the PSF without the focal-plane mask: checked, kept, saved
    img = bench.image(command_nm)            # contrast, on the grid of the twin: what control.image asks for

Only one program can hold the camera: close the old GUI before, and call
`close()` before opening it again.
"""
import time
from datetime import datetime

import numpy as np

from . import config, control, dm, figures, registration

def camera_window(center_x, center_y, size=config.CAMERA_SIZE):
    """A window of `size` px around a point of the sensor: (left, top, right, bottom), both ends included.

    The corner is rounded to a multiple of 4 px, as the bench code does (connect_TLcam):
    the point is then within 2 px of the middle of the window.
    """
    left = int(np.rint((center_x - size / 2) / 4) * 4)
    top = int(np.rint((center_y - size / 2) / 4) * 4)
    return (left, top, left + size - 1, top + size - 1)


class RealBench:
    """The science camera and the deformable mirror of the bench."""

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
            # 3. open the science camera, on a small window around the star (config.ini)
            self.serial = cameras[camera_index]
            self.window = None
            self._open_camera()
            self.set_window((config.STAR_X, config.STAR_Y))
        except Exception:
            self.sdk.dispose()                                  # a failed connection must not keep the library busy
            raise
        # 4. the exposure the camera has now, in µs
        self.exposure_us = int(self.camera.exposure_time_us)
        # 5. the mirror is not connected yet (see connect_dm), the registration is not measured yet (see register)
        self.dm_send = None
        self.registration = None
        # 6. the images: how many frames are averaged, and what is needed to turn ADU into contrast
        self.n_average = config.FRAMES_PER_IMAGE
        self.dark = None                                        # an image with the source off: to be given
        self.peak_per_us = None                                 # the peak of the PSF, in ADU per µs: to be given

    # ------------------------------------------------------------------ the camera
    def _open_camera(self):
        """Opens the camera. A camera that was just opened has taken no frame yet."""
        self.camera = self.sdk.open_camera(self.serial)
        self.camera.image_poll_timeout_ms = config.CAMERA_TIMEOUT_MS
        self.has_taken_frames = False
        self.armed = False

    def _arm(self):
        """Gets the camera ready to take frames, if it is not already, and leaves it ready.

        Arming and releasing the camera at each image took most of the time of an image
        (about 0.7 s per image on 02/12): it now stays armed from one image to the next.
        """
        if not self.armed:
            self.camera.frames_per_trigger_zero_for_unlimited = 1   # one frame per trigger
            self.camera.arm(2)                                      # with room for 2 frames
            self.armed = True
            self.has_taken_frames = True                            # from now on its window cannot be changed (see set_window)

    def _disarm(self):
        """Releases the camera, if it is armed: needed before changing its exposure or its window, and before closing it."""
        if self.armed:
            self.camera.disarm()
            self.armed = False

    def sensor_size(self):
        """(width, height) of the whole sensor, in px."""
        return int(self.camera.sensor_width_pixels), int(self.camera.sensor_height_pixels)

    def set_window(self, center=None, size=config.CAMERA_SIZE):
        """Chooses the part of the sensor that the camera reads.

        center: None reads the whole sensor; (x, y) in sensor px reads `size` x `size` px around it.
        Returns the window the camera accepted: (left, top, right, bottom), both ends included.

        The window is only changed on a camera that has taken no frame yet. On 02/12, the first
        image after a change of window on a camera in use killed Python: so a camera that has
        already taken frames is closed and opened again first, and keeps its exposure.
        """
        if center is None:
            width, height = self.sensor_size()
            asked = (0, 0, width - 1, height - 1)               # the whole sensor
        else:
            asked = camera_window(center[0], center[1], size)   # a small window around the point
        if asked == self.window:
            return self.window                                  # nothing to change
        self._disarm()
        if self.has_taken_frames:
            exposure_us = int(self.camera.exposure_time_us)     # remember the exposure
            self.camera.dispose()                               # close the camera...
            self._open_camera()                                 # ...and open it again
            self.camera.exposure_time_us = exposure_us
        self.camera.roi = asked                                 # ask
        self.window = tuple(self.camera.roi)                    # read back what the camera accepted
        self.dark = None                                        # a dark belongs to one window: it must be taken again
        return self.window

    def set_exposure(self, exposure_us):
        """Sets the exposure, in µs, and returns the one the camera accepted.

        The camera has a minimum (29 µs): below it, the value returned is not the value asked.
        Use the returned value to normalise an image.
        A dark belongs to one exposure: if the exposure changes, `self.dark` is forgotten.
        """
        before = self.exposure_us
        self._disarm()                                          # the exposure is changed on a camera at rest
        self.camera.exposure_time_us = int(exposure_us)         # ask
        self.exposure_us = int(self.camera.exposure_time_us)    # read back what the camera really uses
        if self.exposure_us != before:
            self.dark = None                                    # the dark of the other exposure is no longer valid
        return self.exposure_us

    def raw_image(self, n_average=None, plot=False):
        """One image of the window, in ADU: the mean of `n_average` frames at the current exposure.

        n_average: None uses `self.n_average`.
        plot     : True also shows the image (figures.raw)
        Nothing is subtracted. The darks and the PSF are taken with this same function.
        """
        if n_average is None:
            n_average = self.n_average
        self._arm()                                             # ready to take frames; it stays ready afterwards
        frames = []
        try:
            for i in range(n_average):
                self.camera.issue_software_trigger()            # take one frame
                frame = self.camera.get_pending_frame_or_null() # wait for it, config.CAMERA_TIMEOUT_MS at most
                if frame is None:
                    raise RuntimeError('Camera timeout: no frame received.')
                frames.append(np.array(frame.image_buffer, dtype=float))    # a copy of the frame, in ADU
        except Exception:
            self._disarm()                                      # after an error, release the camera: no old frame is left waiting
            raise
        mean_frame = np.mean(frames, axis=0)                    # the mean frame
        if plot:
            figures.raw(mean_frame, f'raw image, {self.exposure_us} µs, {n_average} frames')
        return mean_frame

    def image(self, command_nm=None):
        """The image for a command of the mirror, in contrast, on the grid of the twin.

        command_nm: n_act values (484), nm of OPD; None leaves the mirror as it is.
        This is what `control.image` asks for, so that every loop of the twin runs on the bench.
        The image is taken with the current exposure and `self.n_average` frames:
            contrast = (raw − self.dark) / (self.peak_per_us × exposure)
        then it is put on the grid of the twin (registration.to_twin_grid).
        A saturated pixel has no value: it is NaN.
        """
        # 1. the three things that must have been given before
        if self.registration is None:
            raise RuntimeError('No registration: run register() first.')
        if self.dark is None:
            raise RuntimeError('No dark for this exposure: take one with the source off, bench.dark = bench.raw_image().')
        if self.peak_per_us is None:
            raise RuntimeError('No reference: give the peak of the PSF without the focal-plane mask, bench.peak_per_us = ...')
        # 2. the command, then the image in ADU
        if command_nm is not None:
            self.send_command(command_nm)
        raw = self.raw_image()
        # 3. from ADU to contrast
        contrast = (raw - self.dark) / (self.peak_per_us * self.exposure_us)
        contrast[raw >= 0.98 * config.MAX_ADU] = np.nan         # a saturated pixel has no value
        # 4. on the grid of the twin
        return registration.to_twin_grid(contrast, self.registration, self.window)

    def set_peak(self, psf, dark_psf):
        """Gives the bench the peak of the PSF without the focal-plane mask, and saves it.

        psf, dark_psf: two images taken with raw_image at the current exposure, source on then off.
        The peak, in ADU per µs, is kept in `self.peak_per_us` and written in config_local.ini
        (section [science_camera]): the camera of the twin uses it at the next start of Python.
        A saturated PSF is refused: nothing is kept and nothing is saved.
        Returns the peak.
        """
        if psf.max() >= 0.98 * config.MAX_ADU:
            raise ValueError('The PSF saturates: shorten the exposure or lower the source. Nothing was saved.')
        self.peak_per_us = float((psf - dark_psf).max() / self.exposure_us)
        config.save_local('science_camera', 'peak_adu_per_us', round(self.peak_per_us, 1))
        config.save_local('science_camera', 'peak_measured_on', datetime.now().strftime('%Y-%m-%d %H:%M'))
        return self.peak_per_us

    def save(self, name, **arrays):
        """Saves arrays in the folder of the day, outside the repository. Returns the path of the file.

        The file is <SESSIONS_FOLDER>/<year-month-day>/<hour-minute-second>_<name>.npz (config.ini).
        """
        now = datetime.now()
        folder = config.SESSIONS_FOLDER / now.strftime('%Y-%m-%d')
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / (now.strftime('%H%M%S') + '_' + name + '.npz')
        np.savez(path, **arrays)
        return path

    # ------------------------------------------------------------------ the mirror
    def connect_dm(self):
        """Opens the shared memories of the mirror. Nothing is sent: the mirror does not move."""
        try:
            import CacaoInterfaceWrap as ciw
        except ImportError as error:
            raise ImportError('CacaoInterfaceWrap is not installed: the mirror is only reachable from the bench PC.') from error
        self.dm_send = ciw.CacaoInterfaceFloat('disturbance_shm')       # where a command is written (float32)
        self.flat_units = dm.bench_flat()                               # the flat: 492 values between 0 and 1

    def send_command(self, command_nm):
        """Sends a command to the mirror: the flat plus `command_nm`.

        command_nm: n_act values (484), nm of OPD, in the twin order; zeros give the flat.
        The command is refused, and nothing is sent, if it moves an actuator by more than
        config.MAX_OFFSET_UNITS around the flat or if it leaves the 0..1 range of the mirror.
        """
        if self.dm_send is None:
            raise RuntimeError('The mirror is not connected: call connect_dm() first.')
        # 1. the command must be complete and finite
        command_nm = np.asarray(command_nm, dtype=float)
        if command_nm.shape != (dm.n_actuators(),):
            raise ValueError(f'The command must have {dm.n_actuators()} values, not {command_nm.shape}: nothing was sent.')
        if not np.all(np.isfinite(command_nm)):
            raise ValueError('The command holds NaN or infinite values: nothing was sent.')
        # 2. from nm to mirror units, and the limit around the flat
        offset = dm.to_bench(command_nm)                        # 492 values, 0 where the twin has no actuator
        largest = np.max(np.abs(offset))
        if largest > config.MAX_OFFSET_UNITS:
            raise ValueError(f'The command moves an actuator by {largest * config.NM_PER_UNIT:.0f} nm; '
                             f'the limit is {config.MAX_OFFSET_UNITS * config.NM_PER_UNIT:.0f} nm: nothing was sent.')
        # 3. the mirror receives flat + offset, which must stay between 0 and 1
        total = self.flat_units + offset
        if total.min() < 0.0 or total.max() > 1.0:
            raise ValueError('flat + command leaves the 0..1 range of the mirror: nothing was sent.')
        # 4. send, then wait for the mirror
        self.dm_send.send(total)
        time.sleep(config.DM_SETTLE_S)

    def flat(self):
        """Puts the mirror back to its flat."""
        self.send_command(np.zeros(dm.n_actuators()))

    # ------------------------------------------------------------ the registration
    def register(self, frequency=6, diagonal=4, amplitude_nm=config.PROBE_UNITS * config.NM_PER_UNIT,
                 n_average=None, scale=config.BENCH_Q):
        """Measures where the star falls on the sensor and how the image is turned, with three sines,
        then centres the window of the camera on the star.

        The mirror takes three sines in turn, (frequency, 0), (0, frequency) and (diagonal, diagonal)
        cycles across the pupil, and each one makes two spots (see registration.py). Each sine is
        sent with both signs.
        The focal-plane mask can stay in place. The spots must not saturate: choose the exposure before.
        If the camera has moved and the spots are not all inside its window, the sines are sent again
        with the whole sensor. The window is then centred on the star (it stays where it is if the star
        is within 4 px of its middle), and the star is written in config_local.ini: the next RealBench()
        opens its window there.
        A dark belongs to one window: when the window moves, `self.dark` is forgotten.
        scale: px per λ/D on the camera. It is fixed; the sines only check it (`measured_scale`).
        Returns the Registration, also kept in `self.registration`.
        """
        before = self.window                                    # the window the camera has now
        # 1. the three sines in this window
        try:
            found = self._three_sines(frequency, diagonal, amplitude_nm, n_average, scale)
        except ValueError:
            # 2. the spots are not all there: the same sines, with the whole sensor
            print('The spots of the sines are not all in the camera window: looking for the star on the whole sensor.')
            self.set_window()
            try:
                found = self._three_sines(frequency, diagonal, amplitude_nm, n_average, scale)
            except ValueError as error:
                size = before[2] - before[0] + 1
                self.set_window((before[0] + size / 2, before[1] + size / 2), size)    # not found either: the window it had
                raise ValueError('The spots of the sines were not found on the whole sensor either: '
                                 'is the source on, and the exposure long enough to see them?') from error
        # 3. the window of the camera centred on the star, unless the star is already within 4 px of its
        #    middle (the window moves by steps of 4 px: a star that has not moved must not move it)
        left, top, right, bottom = self.window
        in_place = (right - left + 1 == config.CAMERA_SIZE and abs(found.center[0] - (left + right) / 2) <= 4
                    and abs(found.center[1] - (top + bottom) / 2) <= 4)
        if not in_place:
            self.set_window(found.center)
        # 4. the star is remembered: the next RealBench() opens its window there
        config.save_local('bench', 'star_x_px', round(found.center[0], 1))
        config.save_local('bench', 'star_y_px', round(found.center[1], 1))
        self.registration = found
        return self.registration

    def _three_sines(self, frequency, diagonal, amplitude_nm, n_average, scale):
        """The Registration given by the three sines, in the window the camera has now.

        Raises ValueError if the spots are not found, or if one of them is cut by the edge of the window.
        """
        corner = np.array([self.window[0], self.window[1]])     # the corner of the window on the sensor, in px
        self.flat()
        on_flat = self.raw_image(n_average)                     # 1. the image on the flat
        pairs = []
        try:
            for fx, fy in ((frequency, 0), (0, frequency), (diagonal, diagonal)):
                sine = control.fourier_mode(fx, fy, amplitude_nm)
                self.send_command(sine)                         # 2. the sine on the mirror, then its opposite
                plus = self.raw_image(n_average)
                self.send_command(-sine)
                minus = self.raw_image(n_average)
                # 3. the mean of the two signs: the interference between the spots and the speckles
                #    changes sign with the sine and cancels; the spots alone are left
                spots, peaks = registration.two_spots((plus + minus) / 2 - on_flat)
                # the spots themselves must not saturate (the centre of the image may: it is not used)
                for position in spots:
                    x, y = int(round(position[0])), int(round(position[1]))
                    if min(x, y, plus.shape[1] - 1 - x, plus.shape[0] - 1 - y) < 8:
                        raise ValueError(f'A spot of the sine ({fx}, {fy}) is cut by the edge of the camera window.')
                    around_plus = plus[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]       # the raw frames around the spot
                    around_minus = minus[max(y - 3, 0):y + 4, max(x - 3, 0):x + 4]
                    if max(around_plus.max(), around_minus.max()) >= 0.98 * config.MAX_ADU:
                        print(f'WARNING: a spot of the sine ({fx}, {fy}) saturates: lower the exposure.')
                pairs.append([spots[0] + corner, spots[1] + corner])               # 4. in px of the whole sensor
        finally:
            self.flat()                                         # the mirror goes back to its flat, even after an error
        # 5. the star and the orientation, with the fixed scale of the bench
        return registration.from_sines(pairs[0], pairs[1], pairs[2], frequency, diagonal, scale)

    # -------------------------------------------------------------------- the end
    def close(self):
        """Puts the mirror back to its flat (if it is connected), then releases the camera and its library.

        Without it, no other program can connect to the camera.
        """
        try:
            if self.dm_send is not None:
                self.flat()                                     # never leave a command on the mirror
        finally:
            try:
                self._disarm()
                self.camera.dispose()                           # the camera
            finally:
                self.sdk.dispose()                              # the library, even if the camera refused
