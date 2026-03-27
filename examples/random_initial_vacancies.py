"""
Example of how to perform MC simulations with random intial vacancy positions.
"""

import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import (
    write_frame_to_xyz,
    write_xyz,
    initialize_random_vacancies,
)

# setup the Monte-Carlo model
cell = np.array(  # 2d unit cell used to calculate cartesian positions of atoms
    [
        [1.59658, 2.76535],
        [3.19315, 0.0],
    ]
)
# setup indices for a straight line of vacancies
nx, ny = 40, 40
vacancy_density = 12  # in %
num_vacancies = int(nx * ny * vacancy_density / 100)
print(f"initializing {num_vacancies} vacancies on random sites")
initial_vacancies = initialize_random_vacancies(nx, ny, num_vacancies=num_vacancies)
# initialize the model
normilization_rate = 101.90  # rates in 1/ns
MCmodel = MoS2MC(
    nx=nx,  # number of sites in x
    ny=ny,  # number of sites in y
    initial_vacancies=initial_vacancies,
    unit_vectors=cell,
    default_rate=1.0953,  # rates in 1/ns
    association_rate=101.90,
    normilization_rate=normilization_rate,
)

# define file to save the trajectory to
trajectory_file = f"random_density_{int(vacancy_density)}.xyz"
trajectory_file_wrapped = f"random_density_{int(vacancy_density)}_wrapped.xyz"
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)
    os.remove(trajectory_file_wrapped)

# run the simulation for n_step steps and save the positions at every n_skip th step
t_max = 0.5  # in ns
# average time increment for each step
delta_t = 1 / num_vacancies / normilization_rate
n_steps = int(t_max / delta_t)
n_skip = 100  # every n_skip th step is saved in the xyz files
t = 0  # in ns
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=trajectory_file,
            atom_positions=MCmodel.get_cartesian_atom_positions(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
            comment_string=f"t = {t}\n",
        )
        write_frame_to_xyz(
            filename=trajectory_file_wrapped,
            atom_positions=MCmodel.get_cartesian_atom_positions_wrapped(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions_wrapped(),
            comment_string=f"t = {t}\n",
        )
    MCmodel.mc_step()
    t += delta_t
print(
    f"number of jumps after {n_steps} MC steps ({n_steps*delta_t} ns):", MCmodel.njumps
)

# save a xyz file with the Mo layer and the bottom S layer to overlay with the trajectory in vmd
additional_atoms, labels = MCmodel.get_additional_layers_positions(
    Mo_basis_vector=np.array([-1.59575, -0.92131, -1.55351]),
    bottom_S_basis_vector=np.array([1.87000e-03, 1.07000e-03, -3.10771]),
)
write_xyz("bottom_layers.xyz", [additional_atoms], labels)
