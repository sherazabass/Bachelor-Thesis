# PINNSim with a Higher-Dimensional Component

This repository contains my bachelor thesis. It builds on [PINNSim](https://arxiv.org/pdf/2303.10256.pdf) (Stiasny, Zhang, Chatzivasileiadis), a power-system simulator in which each dynamic component is represented by a trained physics-informed neural network (PINN).

The goal of the thesis was to add a higher-dimensional component to PINNSim. The original paper uses a simple generator model. This work replaces it with a detailed synchronous machine (SM9) with a voltage regulator and a governor, and tests it in the WSCC 9-bus system.

The same steps were also tried with a grid-forming converter (GFM). 

For the idea of the project, the steps to add a component, the main dataset problem and future work, see the [thesis README](jupyter_notebooks/Sheraz_BA/README.md).

## Installation

Create the Python environment from `environment.yml`:

```
conda env create -f environment.yml
conda activate pinnsim_pscc
```

Then install the `pinnsim` package from the folder that contains `pyproject.toml`:

```
python -m pip install -e .
```


## Getting started

The notebooks are in `jupyter_notebooks/Sheraz_BA`. Open them in the order of their numbers.

| Notebook | What it does |
|---|---|
| `sm9_network/01_dataset_creation` | Creates the training data |
| `sm9_network/02_training` | Trains the PINNs and loads the final ones |
| `sm9_network/03_component_validation` | Checks each PINN on its own |
| `sm9_network/04_system_simulation` | Runs the full network in PINNSim and compares it with the exact simulation |
| `sm9_network/05_comparison_conventional` | Compares PINNSim with a conventional solver |
| `sgs_network/01` to `04` | The same steps for the network with the GFM |


The notebooks of the original PINNSim paper are kept unchanged in `jupyter_notebooks/original`.


## Repository structure

- `src/pinnsim/power_system_models`: the component and network models.
- `src/pinnsim/dataset_functions`: dataset generation.
- `src/pinnsim/learning_functions`: PINN training.
- `src/pinnsim/numerics`: the simulators, including the PINNSim algorithm.
- `src/pinnsim/configurations`: settings for the components, networks and training.

## Reference

This work extends PINNSim. If you find it helpful, please cite the original paper:

```
@article{stiasny_pinnsim_2024,
    title = {{PINNSim}: {A} simulator for power system dynamics based on {Physics}-{Informed} {Neural} {Networks}},
    author = {Stiasny, Jochen and Zhang, Baosen and Chatzivasileiadis, Spyros},
    journal = {Electric Power Systems Research},
    volume = {235},
    pages = {110796},
    doi = {10.1016/j.epsr.2024.110796},
    month = oct,
    year = {2024},
}
```

