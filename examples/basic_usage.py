from mos2_montecarlo.model import MoS2MC
import numpy as np

cell = np.array(
    [
        [3.19315, 0.0, 0.0],
        [1.59658, 2.76535, 0.0],
    ]
)
MCmodel = MoS2MC(nx=6, ny=6, initial_vacancies=[(0, 0), (1, 0)], unit_vectors=cell)
n_skip = 100
for i in range(1000):
    MCmodel.mc_step()
    print("vacant sites:", MCmodel.vacancies)
    if i % n_skip:
        MCmodel.get_cartesian_atom_positions()

print("number of jumps", MCmodel.njumps)
