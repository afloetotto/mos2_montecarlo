# mos2_montecarlo

This package includes tools to perform Monte-Carlo simulations on the lattice of one sulfur layer in MoS₂ (or other 2d lattices).

## Installation

After installing git and python you can install this package by calling the following commands wherever you want to save the source code folder.

```bash
git clone https://gitlab.tu-ilmenau.de/aafl6143/mos2_montecarlo
cd mos2_montecarlo
pip install -e .
```

This package is still work in progress.
Using pip's editable installation, you can directly access new versions just by calling `git pull` in the source code directory.
The main branch of this repository contains a cython implementation which runs considerably faster than python.
During the simulation the code will be compiled using a locally installed c compiler.
If you do not have a c compiler you can clone a python implementation from the branch "pure_python" and install that one.

## Basic Usage
The following script demonstrates how to initialize the Monte Carlo model provided by this package and run a simulation.

The simulation is performed on a lattice with dimensions nx × ny. Each site on the lattice is identified by a 2D index (`x_ind`, `y_ind`), where `x_ind` and `y_ind` are integer multiples of the 2D lattice’s primitive unit vectors.
To define the initial state, vacancies positions are specified as a list of these 2D indices.
The simulation advances by calling the `mc_step()` class method, which performs a single Monte Carlo step.

At every `n_skip` th step the current cartesian positions of atoms and vacancies are appended to a trajectory file in the XYZ format.
Atoms are annotated with "S" and vacancies with "V".
If the trajectory file already exists before the start of the simulation, the old trajectories are deleted by this script before writing the new trajectories to the files.
Remove that part of the script if you want to save consecutive simulations to the same file.

```python
import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_frame_to_xyz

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
    dissociation_probabilty=1,  # probility for a jump that dissociates a vacancy line
)
print("initial vacancy positions:", MCmodel.vacancies)

# define file to save the trajectory to
trajectory_file = "trajectory_basic_usage.xyz"
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)

# run the simulation for n_step steps and save the positions at every n_skip th step
n_steps = 10000
n_skip = 10
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=trajectory_file,
            atom_positions=MCmodel.get_cartesian_atom_positions(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
        )
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)
print("final vacancy positions:", MCmodel.vacancies)
```
