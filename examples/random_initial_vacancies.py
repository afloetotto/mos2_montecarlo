import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_frame_to_xyz, initialize_random_vacancies

# setup the Monte-Carlo model
cell = np.array(  # 2d unit cell used to calculate cartesian positions of atoms
    [
        [1.59658, 2.76535],
        [3.19315, 0.0],
    ]
)
# setup indices for a straight line of vacancies
nx, ny = 15, 15
vacancy_density = 20  # in %
num_vacancies = int(nx * ny * vacancy_density / 100)
print(f"initializing {num_vacancies} vacancies on random sites")
initial_vacancies = initialize_random_vacancies(nx, ny, num_vacancies=num_vacancies)
# initialize the model
MCmodel = MoS2MC(
    nx=nx,  # number of sites in x
    ny=ny,  # number of sites in y
    initial_vacancies=initial_vacancies,
    unit_vectors=cell,
    dissociation_probabilty=1,  # propability for a jump that dissociates a vacancy line
)

# define file to save the trajectory to
trajectory_file = f"random_density_{int(vacancy_density)}.xyz"
trajectory_file_wrapped = f"random_density_{int(vacancy_density)}_wrapped.xyz"
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)
    os.remove(trajectory_file_wrapped)

# run the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 50000
n_skip = 1
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=trajectory_file,
            atom_positions=MCmodel.get_cartesian_atom_positions(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
        )
        write_frame_to_xyz(
            filename=trajectory_file_wrapped,
            atom_positions=MCmodel.get_cartesian_atom_positions_wrapped(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions_wrapped(),
        )
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)
