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
nvac = 4
initial_vacancies = np.zeros((nvac, 2), dtype=np.int32)
initial_vacancies[:, 0] = 3
initial_vacancies[:, 1] = range(3, 3 + nvac)
# initialize the model
MCmodel = MoS2MC(
    nx=10,  # number of sites in x
    ny=10,  # number of sites in y
    initial_vacancies=initial_vacancies,
    unit_vectors=cell,
    dissociation_probabilty=1,  # propability for a jump that dissociates a vacancy line
)
print("initial vacancy positions:", MCmodel.vacancies)

# define file to save the trajectory to
trajectory_file = "trajectory_basic_usage.xyz"
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)

# run the simulation for n_step iterations and save the positions at every n_skip th iteration
# using the number of sweeps as time unit
n_sweeps = 1000
n_steps = n_sweeps * nvac
n_skip = 10 * nvac
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=trajectory_file,
            atom_positions=MCmodel.get_cartesian_atom_positions(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
        )
    MCmodel.mc_step()
print(f"number of jumps after {n_sweeps} MC sweeps:", MCmodel.njumps)
print("final vacancy positions:", MCmodel.vacancies)

# save a xyz file with the Mo layer and the bottom S layer to overlay with the trajectory in vmd
additional_atoms, labels = MCmodel.get_additional_layers_positions(
    Mo_basis_vector=np.array([-1.59575, -0.92131, -1.55351]),
    bottom_S_basis_vector=np.array([1.87000e-03, 1.07000e-03, -3.10771]),
)
write_xyz("bottom_layers.xyz", [additional_atoms], labels)
