# mos2_montecarlo

This package includes tools to perform Monte-Carlo simulations on the lattice of one sulfur layer in MoS2 (or other hexagonal lattices).

## Installation

After installing git and python you can install this package by calling the following commands wherever you want to save the source code folder.
I recommend to use a designated virtual environment/conda environment.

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
After the simulation, the trajectory is saved in a xyz file for further analysis.

```python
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
```
