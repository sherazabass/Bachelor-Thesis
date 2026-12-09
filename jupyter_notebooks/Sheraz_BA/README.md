# Bachelor Thesis: A Higher-Dimensional Component in PINNSim

The goal of this thesis was to implement a higher-dimensional dynamic component in the PINNSim framework. The original PINNSim paper uses a simple classical generator model. This thesis replaces it with a detailed synchronous machine (SM9), which combines the machine itself with an automatic voltage regulator (AVR) and a turbine governor. A separate PINN was trained for each generator of the WSCC 9-bus system. The trained PINNs were then used inside PINNSim and compared with a numerical reference simulation of the full system.

The SM9 network is the work documented in the thesis. The notebooks are in [`sm9_network/`](sm9_network) and the results are in [`results_all_sm9/`](results_all_sm9).

After the SM9, the same procedure was applied to a grid-forming converter (GFM) with virtual impedance in a mixed SM9-GFM-SM9 network. The notebooks are in [`sgs_network/`](sgs_network) and the results are in [`results_sgs/`](results_sgs). The GFM work is a first attempt and is not part of the thesis.

The notebooks from the original PINNSim paper are in [`../original`](../original). The project code is in [`src/pinnsim`](../../src/pinnsim). For installation, see the [repository root README](../../README.md).

## 1. Adding a new component to the PINNSim framework

PINNSim is a power-system simulation framework in which each dynamic component, such as a generator, is represented by a trained PINN, while the electrical network is solved as a set of algebraic equations. At every time step, the PINNs predict the component states and PINNSim couples them with the network.

Adding a new component takes four steps:

1. **Define the model.** Write the differential equations of the component as a model class in `power_system_models/`, with its states, parameters, inputs and outputs. For the SM9, this is `sm9_model.py`.
2. **Generate the dataset.** Simulate the component from many initial states, bus voltages and control inputs, and store the results as training data. See [`sm9_network/01_dataset_creation.ipynb`](sm9_network/01_dataset_creation.ipynb).
3. **Train the PINN.** Train one PINN per component using both the training data and the differential equations of the model. See [`sm9_network/02_training.ipynb`](sm9_network/02_training.ipynb).
4. **Integrate it in the simulation.** Replace the component in PINNSim with the trained PINN and compare the result with a reference simulation of the full system. See [`sm9_network/03_component_validation.ipynb`](sm9_network/03_component_validation.ipynb) and [`sm9_network/04_system_simulation.ipynb`](sm9_network/04_system_simulation.ipynb).

## 2. Dataset generation for a higher-dimensional component

### Problem: non-physical input combinations

To predict the next state of a component, the PINN needs to know where the component starts and what happens at its terminal. Its inputs are therefore the initial states of the component, its control inputs, the bus-voltage trajectory over the time step and the elapsed time. For the simple generator of the original paper, these are only a few inputs. For the SM9, they are many more, because the machine, the voltage regulator and the governor all add their own states.

The original PINNSim approach creates the training data by sampling each of these inputs randomly and independently within a range. This works when there are only a few inputs, because random samples can cover the whole input space. With many inputs, the input space becomes so large that random samples can no longer cover it.

More importantly, the inputs are not independent in reality. The state of the generator decides how much current it injects into the network, and this current changes the bus voltage. The bus voltage in turn drives the generator. So in a real network, a given generator state only appears together with certain bus voltages. Random sampling ignores this connection. Most of the generated combinations are physically impossible, for example a rotor angle that does not match the bus voltage or an excitation voltage that does not fit the terminal conditions. Each value may look reasonable on its own, but the combination never occurs.

As a result, the PINN spends most of its training effort on situations that never happen and sees too few examples of the situations that do. It may look accurate on the random training data, but once it is used inside the network simulation, it is inaccurate exactly where it matters.

### Solution: sampling along real trajectories

Instead of guessing the input combinations, they are taken from the network itself. The complete network is first simulated with the exact model for a set of disturbances, such as a change in a generator setpoint or a change in a load. These simulations show which states and bus voltages actually occur together.

Along each simulated trajectory, a set of representative points, called anchor points, is selected. Each anchor point gives a generator state together with the bus voltage the generator sees at that moment, so the pair is physically consistent by construction.

The PINN also has to handle conditions slightly different from the simulated ones. Therefore, small variations of the states and of the bus-voltage trajectory are added around each anchor point, and the exact model is integrated from each of these starting points to produce the training samples. In this way, the data cover a neighbourhood around the conditions the generator really reaches, instead of a large space that is mostly irrelevant.

The figure below is only a simplified illustration to help imagine the situation. It does not show real data from the thesis. It compares the two approaches with the same number of samples. With random sampling, only a few samples land near the real trajectory. With trajectory-anchored sampling, all samples lie where the machine actually goes, and the voltage at each anchor stays matched to its state.

![Random sampling compared with trajectory-anchored sampling](sampling.png)

The full procedure is described step by step in [`sm9_network/01_dataset_creation.ipynb`](sm9_network/01_dataset_creation.ipynb).

## 3. Stored results

- [`results_all_sm9/`](results_all_sm9): results of the all-SM9 network. It contains the figures in the style of the original PINNSim paper.
- [`results_sgs/`](results_sgs): results of the network with the GFM.

## 4. Recommended future work

1. **Dataset generation independent of the target network.** In this work, physically consistent combinations of states and bus voltages were taken from simulations of the complete test network. This ties the dataset, and therefore the trained PINNs, to that specific network. Future work should find ways to generate physically meaningful combinations of component states and voltage trajectories without first simulating the target network, so that trained components can be reused in other networks.

2. **Network coupling and voltage representation.** The system-level validation showed that an accurate component PINN does not guarantee that the coupled simulation converges. Future work should improve the coupling between the PINNs and the network and the way the bus-voltage trajectory is represented, for example with adaptive time steps or more flexible voltage parametrisations. This becomes more important for components with faster dynamics, such as the grid-forming converter attempted in [`sgs_network/`](sgs_network).
