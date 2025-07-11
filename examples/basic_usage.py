import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_frame_to_xyz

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
    dissociation_probabilty=0,
)
print("initial vacancy positions:", MCmodel.vacancies)

# define files to save the trajectory
atom_trajectory_file = "atom_trajectory.xyz"
vacancy_trajectory_file = "vacancy_trajectory.xyz"
# delete trajectory files if they already exist
for file in [atom_trajectory_file, vacancy_trajectory_file]:
    if os.path.isfile(file):
        os.remove(file)

# run the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 10000
n_skip = 10
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=atom_trajectory_file, frame=MCmodel.get_cartesian_atom_positions()
        )
        write_frame_to_xyz(
            filename=vacancy_trajectory_file,
            frame=MCmodel.get_cartesian_vacancy_positions(),
        )
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)
print("final vacancy positions:", MCmodel.vacancies)
