import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_xyz

# setup the Monte-Carlo model
cell = np.array(
    [
        [3.19315, 0.0, 0.0],
        [1.59658, 2.76535, 0.0],
    ]
)
MCmodel = MoS2MC(
    nx=6,
    ny=6,
    initial_vacancies=[(3, 3), (4, 3)],
    unit_vectors=cell,
)

# do the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 1000
n_skip = 10
frames = []
for i in range(1000):
    MCmodel.mc_step()
    if i % n_skip:
        frames.append(MCmodel.get_cartesian_atom_positions())
print("number of jumps:", MCmodel.njumps)

# save the resulting trajectory
xyz_file = f"example_trajectory.xyz"
print(f"writing trajectory to {xyz_file}")
write_xyz(filename=xyz_file, positions_list=frames)
