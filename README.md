# mos2_montecarlo

This package includes tools to perform Monte-Carlo simulations on the lattice of one sulfur layer in MoS2 (or other 2d lattices).

## Installation

After installing git and python you can install this package by calling the following commands wherever you want to save the source code folder.

```bash
git clone https://gitlab.tu-ilmenau.de/aafl6143/mos2_montecarlo
cd mos2_montecarlo
pip install -e .
```

This package is still work in progress.
Using pip's editable installation, you can directly access new versions just by calling `git pull` in the source code directory.

## Basic Usage
The following script shows how to initialize the Monte-Carlo model defined in
this package and run a simulation with it.
The simulation runs on a lattice consisting of nx x ny sites.
The initial vacancies are specified using their indices on this lattice.
In this case there are 4 vacancies.
The initial x index is 4 for all of them while the initial y index varies from 3 to 6, forming a straight line of vacancies.
In the for loop 10,000 Monte-Carlo steps are performed, saving the cartesian positions of all atoms after every 10 steps.
After the simulation is finished, the trajectory is saved in the xyz file format for further analysis.

```python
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
)
print("initial vacancy positions:", MCmodel.vacancies)

# do the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 10000
n_skip = 10
frames = []
for i in range(n_steps):
    if i % n_skip == 0:
        frames.append(MCmodel.get_cartesian_atom_positions())
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)
print("final vacancy positions:", MCmodel.vacancies)

# save the resulting trajectory
xyz_file = "example_trajectory.xyz"
print(f"writing trajectory to {xyz_file}")
write_xyz(filename=xyz_file, positions_list=frames)
```
