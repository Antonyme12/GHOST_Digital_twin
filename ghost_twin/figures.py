# -*- coding: utf-8 -*-
"""
The figures of the loops: the summary of a dark hole (plot=True in control).

Nothing physical here: each function receives what the loop recorded and
draws it. matplotlib is only imported when plotting, so that the rest of the
twin does not depend on it.
"""
import numpy as np

from . import coronagraph, dm


def dark_hole_summary(bench, before, after, zone_, history, parameters, path):
    """Before / after, the DM command on its grid, the convergence; saved to `path`."""
    import matplotlib.pyplot as plt

    u, v = coronagraph.focal_coordinates()
    extent = [u.min(), u.max(), v.min(), v.max()]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for axis, state, title in ((axes[0], before, 'before'), (axes[1], after, 'after')):
        img = coronagraph.image(state.phase(bench), bench)
        rendered = axis.imshow(np.log10(np.clip(img, 1e-12, None)), origin='lower', extent=extent,
                               vmin=-10, vmax=-3, cmap='inferno')
        axis.contour(u, v, zone_.astype(float), levels=[0.5], colors='c', linewidths=0.8)
        axis.set(xlim=(-12, 12), ylim=(-12, 12), xlabel='u (λ/D)', ylabel='v (λ/D)',
                 title=f"{title}: contrast {coronagraph.contrast(img, zone_):.2e}")
        figure.colorbar(rendered, ax=axis, label='log10 contrast')
    delta = after.command - before.command
    bound = np.nanmax(np.abs(delta)) or 1.0
    rendered = axes[2].imshow(dm.on_grid(delta), origin='lower', cmap='RdBu_r', vmin=-bound, vmax=bound)
    axes[2].set(title=f"command added to the DM: {np.std(delta):.2f} nm rms", xlabel='gx', ylabel='gy')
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
