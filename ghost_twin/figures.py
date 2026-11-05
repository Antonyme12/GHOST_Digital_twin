# -*- coding: utf-8 -*-
"""
The figures of the loops: the summary of a dark hole (plot=True in controle).

Nothing physical here: each function receives what the loop recorded and
draws it. matplotlib is only imported when plotting, so that the rest of the
twin does not depend on it.
"""
import numpy as np

from . import coronographe, dm


def bilan_dark_hole(banc, avant, apres, zone_, journal, parametres, chemin):
    """Before / after, the DM command on its grid, the convergence; saved to `chemin`."""
    import matplotlib.pyplot as plt

    u, v = coronographe.coordonnees_foyer()
    etendue = [u.min(), u.max(), v.min(), v.max()]
    figure, axes = plt.subplots(1, 4, figsize=(20, 4.6))
    for axe, etat, titre in ((axes[0], avant, 'before'), (axes[1], apres, 'after')):
        img = coronographe.image(etat.phase(banc), banc)
        rendu = axe.imshow(np.log10(np.clip(img, 1e-12, None)), origin='lower', extent=etendue,
                           vmin=-10, vmax=-3, cmap='inferno')
        axe.contour(u, v, zone_.astype(float), levels=[0.5], colors='c', linewidths=0.8)
        axe.set(xlim=(-12, 12), ylim=(-12, 12), xlabel='u (λ/D)', ylabel='v (λ/D)',
                title=f"{titre}: contrast {coronographe.contraste(img, zone_):.2e}")
        figure.colorbar(rendu, ax=axe, label='log10 contrast')
    delta = apres.commande - avant.commande
    borne = np.nanmax(np.abs(delta)) or 1.0
    rendu = axes[2].imshow(dm.sur_la_grille(delta), origin='lower', cmap='RdBu_r', vmin=-borne, vmax=borne)
    axes[2].set(title=f"command added to the DM: {np.std(delta):.2f} nm rms", xlabel='gx', ylabel='gy')
    figure.colorbar(rendu, ax=axes[2], label='nm of OPD')
    axes[3].semilogy([l['tour'] for l in journal], [l['contraste'] for l in journal], 'o-')
    axes[3].set(xlabel='iteration', ylabel='dark-hole contrast', title='convergence')
    axes[3].grid(alpha=0.3)
    figure.suptitle(parametres, fontsize=9)
    figure.tight_layout()
    chemin.parent.mkdir(exist_ok=True)
    figure.savefig(chemin, dpi=110)
    plt.close(figure)
    return chemin
