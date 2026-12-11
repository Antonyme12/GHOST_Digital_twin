# -*- coding: utf-8 -*-
"""
The figures: an image, a bench image next to its twin, the summary of a dark hole.

Nothing physical here: each function receives images that are already computed or
measured, and draws them. matplotlib is only imported when plotting, so that the
rest of the twin does not depend on it.

    figures.image(img, 'the twin')                          # one image in contrast (plot=True in control.image)
    figures.pair(bench_image, twin_image, 'on the flat')    # the bench next to the twin
    figures.trio(bench_image, twin_camera, twin_image, 'on the flat')    # bench, twin with the camera, twin without noise
    figures.raw(frame, 'raw image')                         # a camera frame in ADU (plot=True in raw_image)
    figures.matrix_agreement(frequencies, ratio, correlation)    # the bench against the model, mode by mode
    figures.images([flat, after], ['flat', 'after'], zone)  # several images side by side, each with its title
    figures.setup(bench, state, zone)                       # the static aberration, the Lyot stop, the dark hole
    figures.radial_contrast([flat, after], ['flat', 'after'], zone, half=True)    # the contrast against the radius
    figures.convergence([dug], ['EFC'])                     # the mean contrast in the dark hole at each iteration
"""
import numpy as np

from . import config, coronagraph, dm, optics


def _contrast_panel(axis, img, title, zone_):
    """One image on the grid of the twin, in log10 contrast, with the outline of the dark hole."""
    u, v = coronagraph.focal_coordinates()
    rendered = axis.imshow(np.log10(np.clip(img, 1e-8, None)), origin='lower', extent=[u.min(), u.max(), v.min(), v.max()],
                           vmin=-7, vmax=-2)
    if zone_ is not None:
        axis.contour(u, v, zone_.astype(float), levels=[0.5], colors='c', linewidths=0.8)
    axis.set(title=title, xlim=(-12, 12), ylim=(-12, 12), xlabel='u (λ/D)', ylabel='v (λ/D)')
    return rendered


def image(img, title='', zone_=None):
    """Shows one image in contrast (N_FOCAL x N_FOCAL, the grid of the twin). zone_: the dark hole to outline."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.5, 4.4))
    rendered = _contrast_panel(axis, img, title, zone_)
    figure.colorbar(rendered, ax=axis, label='log10 contrast')
    plt.show()


def pair(bench_image, twin_image, title='', zone_=None):
    """Shows the same image on the bench and in the twin, side by side, in contrast."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    _contrast_panel(axes[0], bench_image, 'bench: ' + title, zone_)
    rendered = _contrast_panel(axes[1], twin_image, 'twin: ' + title, zone_)
    figure.colorbar(rendered, ax=axes, label='log10 contrast')
    plt.show()


def trio(bench_image, twin_camera_image, twin_image, title='', zone_=None):
    """Shows the same image three times, in contrast: on the bench, in the twin through the camera, in the twin without noise."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    _contrast_panel(axes[0], bench_image, 'bench', zone_)
    _contrast_panel(axes[1], twin_camera_image, 'twin through the camera', zone_)
    rendered = _contrast_panel(axes[2], twin_image, 'twin without noise', zone_)
    figure.colorbar(rendered, ax=axes, label='log10 contrast')
    figure.suptitle(title)
    plt.show()


def images(imgs, titles, zone_=None):
    """Shows several images in contrast side by side, each with its title. zone_: the dark hole to outline."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, len(imgs), figsize=(5 * len(imgs), 4.3), squeeze=False)
    for axis, img, title in zip(axes[0], imgs, titles):
        rendered = _contrast_panel(axis, img, title, zone_)
    figure.colorbar(rendered, ax=axes, label='log10 contrast')
    plt.show()


def setup(bench, state, zone_):
    """Shows what the twin holds: the static aberration, the Lyot stop in the pupil, the dark hole around the mask."""
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    # 1. the static aberration, on the pupil
    in_pupil = optics.zone()
    bound = np.abs(state.static[in_pupil]).max()
    rendered = axes[0].imshow(np.where(in_pupil, state.static, np.nan), origin='lower', cmap='RdBu_r', vmin=-bound, vmax=bound)
    axes[0].set(title=f'static aberration: {optics.rms(state.static):.1f} nm rms', xlabel='pupil px', ylabel='pupil px')
    figure.colorbar(rendered, ax=axes[0], label='nm of OPD')
    # 2. the Lyot stop of this bench, and the edge of the pupil
    axes[1].imshow(coronagraph.lyot(bench.lyot, bench.lyot_offset), origin='lower', cmap='gray')
    axes[1].contour(optics.pupil(), levels=[0.5], colors='c', linewidths=0.8)
    axes[1].set(title='Lyot stop (white) in the pupil (line)', xlabel='pupil px', ylabel='pupil px')
    # 3. the dark hole on the science image, and the focal-plane mask
    u, v = coronagraph.focal_coordinates()
    axes[2].imshow(zone_, origin='lower', extent=[u.min(), u.max(), v.min(), v.max()], cmap='gray')
    axes[2].add_patch(plt.Circle((0, 0), config.FPM_DIAM_LD / 2, fill=False, color='c'))
    axes[2].set(title='dark hole (white), focal-plane mask (circle)', xlim=(-12, 12), ylim=(-12, 12),
                xlabel='u (λ/D)', ylabel='v (λ/D)')
    figure.tight_layout()
    plt.show()


def radial_contrast(imgs, labels, zone_=None, half=False):
    """Plots the contrast against the distance to the star, one curve per image (coronagraph.radial_contrast).

    zone_: the dark hole, to shade its radii
    half : False reads full annuli; True only their side of the dark hole (u > AXIS_OFFSET)
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for img, label in zip(imgs, labels):
        radii, contrasts = coronagraph.radial_contrast(img, half=half)
        axis.semilogy(radii, contrasts, label=label)
    if zone_ is not None:
        u, v = coronagraph.focal_coordinates()
        r = np.hypot(u, v)[zone_]                                    # the radii of the pixels of the dark hole
        axis.axvspan(r.min(), r.max(), color='c', alpha=0.15)        # the dark hole, shaded
    axis.set(xlabel='distance to the star (λ/D)', ylabel='mean contrast', xlim=(0, 12))
    axis.grid(alpha=0.3)
    axis.legend()
    plt.show()


def convergence(states, labels, images_per_iteration=None):
    """Plots the mean contrast in the dark hole at each iteration, one curve per loop (the history of its state).

    images_per_iteration: one number per loop. The curves are then drawn against the number of images
    the loop has taken: 4 per iteration for iEFC or EFC with two probes, 1 for a policy that reads one image per step.
    """
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(6, 4))
    for i, (state, label) in enumerate(zip(states, labels)):
        contrasts = [line['contrast'] for line in state.history]    # one value per iteration
        cost = 1 if images_per_iteration is None else images_per_iteration[i]    # images taken at each iteration
        axis.semilogy([cost * iteration for iteration in range(len(contrasts))], contrasts, 'o-', label=label)
    axis.set(xlabel='iteration' if images_per_iteration is None else 'images', ylabel='mean contrast in the dark hole')
    axis.grid(alpha=0.3)
    axis.legend()
    plt.show()


def raw(frame, title=''):
    """Shows a camera frame, in ADU (or a difference of frames), with the orientation of the old GUI."""
    import matplotlib.pyplot as plt

    figure, axis = plt.subplots(figsize=(5.5, 4.4))
    rendered = axis.imshow(frame, origin='lower')
    axis.set(title=title, xlabel='px of the camera window', ylabel='px of the camera window')
    figure.colorbar(rendered, ax=axis, label='ADU')
    plt.show()


def spots(bench_spots, twin_spots, fx, fy, zone_=None):
    """Shows the spots of a sine on the bench and in the twin, with crosses where they are expected: ±(fx, fy) λ/D.

    Both images are on the grid of the twin; each one has its own scale (ADU on the bench, contrast in the twin).
    """
    import matplotlib.pyplot as plt

    u, v = coronagraph.focal_coordinates()
    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, img, name in ((axes[0], bench_spots, 'bench'), (axes[1], twin_spots, 'twin')):
        bound = np.nanmax(img)
        axis.imshow(img, origin='lower', extent=[u.min(), u.max(), v.min(), v.max()], cmap='RdBu_r', vmin=-bound, vmax=bound)
        axis.plot([fx, -fx], [fy, -fy], 'k+', ms=14)                # where the two spots are expected
        if zone_ is not None:
            axis.contour(u, v, zone_.astype(float), levels=[0.5], colors='g', linewidths=0.8)
        axis.set(title=f'{name}: the spots of the sine ({fx}, {fy})', xlim=(-10, 10), ylim=(-10, 10),
                 xlabel='u (λ/D)', ylabel='v (λ/D)')
    plt.show()


def matrix_agreement(frequencies, ratio, correlation):
    """Shows, for each mode, how the bench agrees with the model: one dot per mode, placed at its frequency.

    frequencies: (n_modes, 2), the (fx, fy) of each mode in cycles per pupil (control.control_modes)
    ratio, correlation: what control.matrix_agreement returns
    """
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(10, 4))
    shown = axes[0].scatter(frequencies[:, 0], frequencies[:, 1], c=ratio, cmap='RdBu_r', vmin=0.0, vmax=2.0, s=60)
    axes[0].set(title='size of the response: bench / model (1: right)', xlabel='fx (cycles per pupil)', ylabel='fy (cycles per pupil)')
    figure.colorbar(shown, ax=axes[0])
    shown = axes[1].scatter(frequencies[:, 0], frequencies[:, 1], c=correlation, cmap='RdBu_r', vmin=-1.0, vmax=1.0, s=60)
    axes[1].set(title='shape of the response: correlation (1: the same)', xlabel='fx (cycles per pupil)', ylabel='fy (cycles per pupil)')
    figure.colorbar(shown, ax=axes[1])
    for axis in axes:
        axis.set_aspect('equal')
    plt.show()


def dark_hole_summary(image_before, image_after, command_added, zone_, history, parameters, path):
    """Before / after, the command added to the DM on its grid, the convergence; saved to `path`.

    The two images are those the loop took at its first and at its last iteration.
    """
    import matplotlib.pyplot as plt

    u, v = coronagraph.focal_coordinates()
    extent = [u.min(), u.max(), v.min(), v.max()]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for axis, img, title in ((axes[0], image_before, 'before'), (axes[1], image_after, 'after')):
        rendered = axis.imshow(np.log10(np.clip(img, 1e-12, None)), origin='lower', extent=extent,
                               vmin=-10, vmax=-3, cmap='inferno')
        axis.contour(u, v, zone_.astype(float), levels=[0.5], colors='c', linewidths=0.8)
        axis.set(xlim=(-12, 12), ylim=(-12, 12), xlabel='u (λ/D)', ylabel='v (λ/D)',
                 title=f"{title}: contrast {coronagraph.contrast(img, zone_):.2e}")
        figure.colorbar(rendered, ax=axis, label='log10 contrast')
    bound = np.nanmax(np.abs(command_added)) or 1.0
    rendered = axes[2].imshow(dm.on_grid(command_added), origin='lower', cmap='RdBu_r', vmin=-bound, vmax=bound)
    axes[2].set(title=f"command added to the DM: {np.std(command_added):.2f} nm rms", xlabel='gx', ylabel='gy')
    figure.colorbar(rendered, ax=axes[2], label='nm of OPD')
    axes[3].semilogy([line['iteration'] for line in history], [line['contrast'] for line in history], 'o-')
    axes[3].set(xlabel='iteration', ylabel='dark-hole contrast', title='convergence')
    axes[3].grid(alpha=0.3)
    figure.suptitle(parameters, fontsize=9)
    figure.tight_layout()
    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=110)
    plt.close(figure)
    return path
