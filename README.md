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

```python
from mos2_montecarlo.model import MoS2MC

MCmodel = MoS2MC(nx=6, ny=6, initial_vacancies=[(0, 0), (1, 0)])
for i in range(1000):
    MCmodel.mc_step()
    print("vacant sites:", MCmodel.vacancies)

print("number of jumps", MCmodel.njumps)
```
