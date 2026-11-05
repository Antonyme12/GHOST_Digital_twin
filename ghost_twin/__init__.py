# -*- coding: utf-8 -*-
"""
The digital twin of GHOST in its dark-hole configuration, new version.

Same architecture as Morisot (the MITHiC twin): independent functions that a
script chains together, and a frozen state passed from step to step, all in
numpy, without HCIPy. Everything is ideal by default: measured DM but no
misregistration, masks in place, no noise.

    config        the bench constants, Decalage, DecalageLyot, Misregistration, Banc
    optique       pupil, MFT, shifted mask, Zernike, phase screens (Morisot's optics)
    dm            the BMC 492: bench grid, measured or Gaussian IFs, bench units
    coronographe  GHOST's classical Lyot, the contrast image, the dark holes
    cameras       the science camera: bias, dark current, photons, read noise, 16 bits
    controle      the state, the bench modes and probes, EFC, iEFC, PWP
    figures       the dark-hole summary figure (plot=True)
"""
from . import config, optique, dm, coronographe, cameras, controle, figures  # noqa: F401
from .config import Banc, Decalage, DecalageLyot, Misregistration  # noqa: F401
from .controle import Etat  # noqa: F401
