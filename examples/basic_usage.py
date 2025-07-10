import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_xyz

# setup the Monte-Carlo model
cell = np.array(  # 2d unit cell used to calculate cartesian positions of atoms
    [
        [3.19315, 0.0],
        [1.59658, 2.76535],
    ]
)
MCmodel = MoS2MC(
    nx=10,  # number of sites in x
    ny=10,  # number of sites in y
    initial_vacancies=[(4, y_ind) for y_ind in range(3, 7)],
    unit_vectors=cell,
    dissociation_probabilty=0.1,
)
print("initial vacancy positions:", MCmodel.vacancies)

# do the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 100
n_skip = 1
atom_positions_list = []
vacancy_positions_list = []
for i in range(n_steps):
    if i % n_skip == 0:
        atom_positions_list.append(MCmodel.get_cartesian_atom_positions())
        vacancy_positions_list.append(MCmodel.get_cartesian_vacancy_positions())
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)
print("final vacancy positions:", MCmodel.vacancies)

# save the resulting trajectory
print(f"writing atom and vacancy trajectores to XYZ files")
write_xyz(filename="atom_trajectory.xyz", positions_list=atom_positions_list)
write_xyz(filename="vacancy_trajectory.xyz", positions_list=vacancy_positions_list)
