# mos2_montecarlo

This package includes tools to perform Monte-Carlo simulations on the lattice of one sulfur layer in MoS2 (or other hexagonal lattices).

## Installation

After installing git and python you can get this package by calling the following commands wherever you want to save the source code folder. I recommend to use a designated virtual environment/conda environment. This package is still work in progress. Using pip's editable installation you can access new version using `git pull`:

```bash
git clone https://gitlab.tu-ilmenau.de/aafl6143/mos2_montecarlo
cd mos2_montecarlo
pip install -e .
```

```
```

## Basic Usage

```python
from mos2_montecarlo.model import MoS2MC

MCModel = MoS2MC(NX=10, NY=10, nVac=3, mode="line")
n_inner = 100
n_iterations = int(n_inner * 10)
for i in range(n_iterations):
    # perform a Monte-Carlo step
    MCModel.MCstep()
    if i % n_inner == 0:
        # look at the data, store it ...
        print("vacant sites:", MCModel.vIdx)
```

```
