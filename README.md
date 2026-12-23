# mos2_montecarlo

This package includes tools to perform Monte-Carlo simulations on the lattice of one sulfur layer in MoS₂. The simulation method is described in detail in:

[Aaron Flötotto, Benjamin Spetzler, Martin Ziegler, Erich Runge, Christian Dreßler; Self-Organized Defect Clustering and Concentration-Dependent Vacancy Diffusion in MoS2. ACS Materials Lett. 2026](https://doi.org/10.1021/acsmaterialslett.6c00965)

## Installation

After installing git and python you can install this package by calling the following commands wherever you want to save the source code folder.

```bash
git clone https://github.com/afloetotto/mos2_montecarlo
cd mos2_montecarlo
pip install .
```

## Basic Usage
The following script demonstrates how to initialize the Monte Carlo model provided by this package and run a simulation.
Further examples are available in `./examples`.

The simulation is performed on a lattice with dimensions nx × ny. Each site on the lattice is identified by a 2D index (`x_ind`, `y_ind`), where `x_ind` and `y_ind` are integer multiples of the 2D lattice’s primitive unit vectors.
To define the initial state, vacancies positions are specified as a list of these 2D indices.
The simulation advances by calling the `mc_step()` class method, which performs a single Monte Carlo step.

The MC algorithm only performs cooperative (one-vacancy assisted) vacancy jumps. As described in our publication (INSERT CITATION) there are two different rates for jumps that do or do not associate two separate vacancy clusters.

At every `n_skip` th step the current cartesian positions of atoms and vacancies are appended to a trajectory file in the XYZ format.
Atoms are annotated with "S" and vacancies with "V".
If the trajectory file already exists before the start of the simulation, the old trajectories are deleted by this script before writing the new trajectories to the files.
Remove that part of the script if you want to save consecutive simulations to the same file.

```python
import os
import numpy as np
from mos2_montecarlo.model import MoS2MC
from mos2_montecarlo.tools import write_frame_to_xyz, write_xyz, initialize_random_vacancies

# define surface unit cell
cell = np.array(  # 2d unit cell used to calculate cartesian positions of atoms
    [
        [1.59658, 2.76535],
        [3.19315, 0.0],
    ]
)

# setup indices for a random distribution of vacancies
nx, ny = 15, 15
vacancy_density = 15  # in %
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
# delete trajectory file if they already exist
if os.path.isfile(trajectory_file):
    os.remove(trajectory_file)

# run the simulation for n_step steps and save the positions at every n_skip th step
n_sweeps = 1000
n_steps = n_sweeps * nvac
n_skip = 10
for i in range(n_steps):
    if i % n_skip == 0:
        write_frame_to_xyz(
            filename=trajectory_file,
            atom_positions=MCmodel.get_cartesian_atom_positions(),
            vacancy_positions=MCmodel.get_cartesian_vacancy_positions(),
            # atom_positions=MCmodel.get_cartesian_atom_positions_wrapped(),
            # vacancy_positions=MCmodel.get_cartesian_vacancy_positions_wrapped(),
        )
    MCmodel.mc_step()
print(f"number of jumps after {n_steps} MC steps:", MCmodel.njumps)

# save a xyz file with the Mo layer and the bottom S layer to overlay with the trajectory in vmd
additional_atoms, labels = MCmodel.get_additional_layers_positions(
    Mo_basis_vector=np.array([-1.59575, -0.92131, -1.55351]),
    bottom_S_basis_vector=np.array([1.87000e-03, 1.07000e-03, -3.10771]),
)
write_xyz("bottom_layers.xyz", [additional_atoms], labels)
```

The last few lines are very optional but can be useful.
They save a xyz file containing the positions of all Mo atoms and the S atoms in the "other" S layer of a MoS2 sheets.
These atoms are all stationary during the simulation because vacancies are assumed to only be located in one S layer.
In programs such as vmd, this xyz can be opened together with the actual simulation trajectory to view the whole MoS2 sheet and not only the S layer of interest.
The examples folder contains a vmd script (.tcl format) that can be used to load a trajectory and the xyz file with the additional layers in one command (e. g. `vmd -e load_multiple_xyz_files.tcl -args trajectory.xyz bottom_layers.xyz`)
