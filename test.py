# Entraînement : control.coherent_light
# Lancer depuis le dossier du projet :  .venv/bin/python test.py
import matplotlib.pyplot as plt
import numpy as np

from ghost_twin import config, control, coronagraph,cameras,optics

bench=config.Bench()

state=control.initial_state()
phase=state.phase()
ideal=coronagraph.image(phase_nm=phase,bench=bench,logscale=False)
rng= np.random.default_rng(12)
img=cameras.science(ideal,n_average=100,rng=rng)
light=control.coherent_light(bench=bench,state=state,noise=True)
r=light.coherent
l=light.incoherent
print(r)
plt.imshow(l)

plt.show()