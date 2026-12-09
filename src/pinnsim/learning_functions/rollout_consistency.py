"""
Rollout loss for training on chained predictions.

Normally the PINN is trained from true initial states. In PINNSim, however,
each step starts from the PINN's own previous prediction, so errors can add
up. This loss chains several steps (hops) and penalises the error of every
hop, so the PINN also learns to handle its own prediction errors.

- build_rollout_chains(...) cuts exact reference trajectories into chains of
  hops, each with its own locally fitted voltage polynomial, as PINNSim
  does in every step. No new simulations are needed.

- rollout_consistency_loss(...) runs the chain, feeding each hop's predicted
  end state into the next hop (gradients flow through the chain), and
  compares every hop with the true trajectory.
"""

import torch

from pinnsim.dataset_functions.dataset_generation_gfm_scenario import (
    _fit_local_voltage_polynomial,
)


def build_rollout_chains(
    exact_trajectories,
    control_input_rows,
    hop_duration,
    n_hops,
    n_tau_per_hop,
    order=2,
):
    """
    exact_trajectories: list of (t_dense, state_dense, theta_dense, V_dense)
        numpy arrays, one per scenario, from an exact simulation
        (dataset_generation_gfm_scenario.extract_bus_trajectory). Must cover
        at least [0, hop_duration * n_hops].
    control_input_rows: list of (1, n_control_inputs) tensors, the constant
        control input of each scenario.
    hop_duration: seconds per hop; should match the PINNSim time step.
    n_hops: number of hops per chain.
    n_tau_per_hop: time samples per hop for the loss. The last one is always
        at hop_duration and is also used to start the next hop.

    Returns a list (one per scenario) of dicts:
        {
            "control_input": (1, n_control_inputs) tensor,
            "state_true_start": (1, n_states) tensor,
            "hops": [
                {
                    "voltage_parametrisation": (1, n_vp) tensor,
                    "tau": (n_tau_per_hop, 1) tensor, last entry == hop_duration,
                    "state_true_tau": (n_tau_per_hop, n_states) tensor,
                },
                ...  (n_hops entries)
            ],
        }
    """
    import numpy as np

    chains = []
    for (t_dense, state_dense, theta_dense, V_dense), control_input_row in zip(
        exact_trajectories, control_input_rows
    ):
        horizon_needed = hop_duration * n_hops
        assert t_dense[-1] >= horizon_needed - 1e-9, (
            f"exact trajectory only spans {t_dense[-1]:.3f}s, need "
            f"{horizon_needed:.3f}s ({n_hops} hops of {hop_duration}s)."
        )

        state_true_start = torch.tensor(
            np.array(
                [
                    np.interp(0.0, t_dense, state_dense[:, k])
                    for k in range(state_dense.shape[1])
                ]
            )
        ).reshape(1, -1)

        hops = []
        for k in range(n_hops):
            t_hop_start = k * hop_duration
            vp_row = _fit_local_voltage_polynomial(
                t_dense, theta_dense, V_dense, t_hop_start, hop_duration, order=order
            )
            voltage_parametrisation = torch.tensor(vp_row).reshape(1, -1)

            # n_tau_per_hop - 1 points inside the hop, plus hop_duration.
            n_interior = max(0, n_tau_per_hop - 1)
            if n_interior > 0:
                tau_interior = torch.linspace(0.0, hop_duration, n_interior + 2)[1:-1]
                tau = torch.cat([tau_interior, torch.tensor([hop_duration])]).reshape(
                    -1, 1
                )
            else:
                tau = torch.tensor([[hop_duration]])

            t_abs = t_hop_start + tau.numpy().flatten()
            state_true_tau = torch.tensor(
                np.stack(
                    [
                        np.interp(t_abs, t_dense, state_dense[:, s])
                        for s in range(state_dense.shape[1])
                    ],
                    axis=1,
                )
            )

            hops.append(
                dict(
                    voltage_parametrisation=voltage_parametrisation,
                    tau=tau,
                    state_true_tau=state_true_tau,
                )
            )

        chains.append(
            dict(
                control_input=control_input_row,
                state_true_start=state_true_start,
                hops=hops,
            )
        )
    return chains


def rollout_consistency_loss(nn_model, loss_function, rollout_chains, n_hops=None):
    """
    Run the chains, feeding each hop's predicted end state into the next
    hop (gradients flow through the whole chain), and return the mean loss
    over all hops.

    n_hops: number of hops to run (None: all).
    """
    per_hop_losses = []
    for chain in rollout_chains:
        state_initial = chain["state_true_start"]
        control_input = chain["control_input"]
        hops = chain["hops"] if n_hops is None else chain["hops"][:n_hops]
        for hop in hops:
            tau = hop["tau"]
            n_tau = tau.shape[0]
            state_prediction_tau = nn_model.forward(
                time=tau,
                state_initial=state_initial.repeat(n_tau, 1),
                control_input=control_input.repeat(n_tau, 1),
                voltage_parametrisation=hop["voltage_parametrisation"].repeat(n_tau, 1),
            )
            per_hop_losses.append(
                loss_function(
                    inputs=state_prediction_tau, targets=hop["state_true_tau"]
                )
            )
            # The prediction at tau = hop_duration starts the next hop.
            state_initial = state_prediction_tau[-1:, :]
    return torch.stack(per_hop_losses).mean()
