"""
Very similar to ./basic_usage.py. However, atomic structures are only written to files in the beginning and after a jump occured in a trajectory.
"""

import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_frame_to_xyz, write_xyz

# setup the Monte-Carlo model
cell = np.array(  # 2d unit cell used to calculate cartesian positions of atoms
    [
        [1.59658, 2.76535],
        [3.19315, 0.0],
    ]
)
# setup indices for a straight line of vacancies
num_vacancies = 4
initial_vacancies = np.zeros((num_vacancies, 2), dtype=np.int32)
initial_vacancies[:, 0] = 3
initial_vacancies[:, 1] = range(3, 3 + num_vacancies)
# initialize the model
normilization_rate = 101.90  # rates in 1/ns
MCmodel = MoS2MC(
    nx=10,  # number of sites in x
    ny=10,  # number of sites in y:
    initial_vacancies=initial_vacancies,
    unit_vectors=cell,
    default_rate=1.0953,  # rates in 1/ns
    association_rate=101.90,
    normilization_rate=normilization_rate,
)
print("initial vacancy positions:", MCmodel.vacancies)

# define file to save the trajectory to
trajectory_file = "basic_usage_jumps_only.xyz"
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)

# run the simulation for n_step iterations and save the positions at every n_skip th iteration
t_max = 5  # in ns
# average time increment for each step
delta_t = 1 / num_vacancies / normilization_rate
n_steps = int(t_max / delta_t)
n_skip = 1  # every n_skip th step is saved in the xyz files
t = 0  # store simulation time in ns
n_jumps = 0
for i in range(n_steps):
    if i % n_skip == 0:
        if i == 0 or n_jumps < MCmodel.njumps:
            write_frame_to_xyz(
                filename=trajectory_file,
                atom_positions=MCmodel.get_cartesian_atom_positions(),
                vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
                comment_string=f"t = {t}\n",
            )
    n_jumps = MCmodel.njumps
    MCmodel.mc_step()
    t += delta_t
print(
    f"number of jumps after {n_steps} MC steps ({n_steps*delta_t} ns):", MCmodel.njumps
)
print("final vacancy positions:", MCmodel.vacancies)

# save a xyz file with the Mo layer and the bottom S layer to overlay with the trajectory in vmd
additional_atoms, labels = MCmodel.get_additional_layers_positions(
    Mo_basis_vector=np.array([-1.59575, -0.92131, -1.55351]),
    bottom_S_basis_vector=np.array([1.87000e-03, 1.07000e-03, -3.10771]),
)
write_xyz("bottom_layers.xyz", [additional_atoms], labels)
