"""
Scenario-anchored training-data augmentation for the GFM component PINN.

The general GFM dataset (dataset_generation_gfm.py) samples around
independent equilibria. This module adds data along a real disturbance
trajectory from an exact network simulation: points on the trajectory are
used as anchors, perturbed in the same way as in the general recipe, and
integrated with the exact model. The perturbation makes the PINN learn a
neighbourhood of the trajectory, not just one path.
"""

import time as time_pkg

import numpy as np
import torch

from pinnsim.dataset_functions.dataset_generation_gfm import (
    _integrate_one_trajectory,
    _sample_time_mixture,
)
from pinnsim.power_system_models.voltage_profile_polynomial import (
    VoltageProfilePolynomial,
)


def _fit_local_voltage_polynomial(
    t_dense, theta_dense, V_dense, t_anchor, t_local_max, order=2
):
    """
    Least-squares fit of theta(t) and V(t) to a polynomial of degree
    `order` in local time tau = t - t_anchor, over
    [t_anchor, t_anchor + t_local_max]. Returns a (1, 2*(order+1)) row in
    the order [theta0, V0, theta1, V1, ...], as used for
    voltage_parametrisation.
    """
    mask = (t_dense >= t_anchor) & (t_dense <= t_anchor + t_local_max)
    tau = t_dense[mask] - t_anchor
    theta_window = theta_dense[mask]
    V_window = V_dense[mask]

    # Design matrix for [1, tau, tau^2, ...], as in VoltageProfilePolynomial.
    A = np.stack([tau**k for k in range(order + 1)], axis=1)
    theta_coeffs, *_ = np.linalg.lstsq(A, theta_window, rcond=None)
    V_coeffs, *_ = np.linalg.lstsq(A, V_window, rcond=None)

    row = np.zeros(2 * (order + 1))
    row[0::2] = theta_coeffs
    row[1::2] = V_coeffs
    return row


def extract_bus_trajectory(results_exact, bus_index):
    """
    Return the (time, state, theta, V) arrays of one component from an
    exact simulation result, as numpy arrays.
    """
    t = results_exact["time"].numpy().flatten()
    state = results_exact["component_states_list"][bus_index].numpy()
    theta = results_exact["theta"][:, bus_index].numpy()
    V = results_exact["V"][:, bus_index].numpy()
    return t, state, theta, V


def sample_scenario_anchored_dataset(
    component,
    control_input_row,
    t_dense,
    state_dense,
    theta_dense,
    V_dense,
    n_anchors,
    n_perturbations_per_anchor,
    perturbation_half_widths,
    voltage_trajectory_variation,
    n_time_samples_per_trajectory,
    t_local_max,
    time_mixture,
    seed,
    anchor_t_max=None,
    verbose=True,
):
    """
    Build a training-format flat dataset anchored on a real (state,
    voltage-trajectory) path instead of independently-sampled equilibria.

    component: the component model used for the exact trajectory.
    control_input_row: (1, n_control_inputs), constant over the scenario.
    t_dense, state_dense, theta_dense, V_dense: from extract_bus_trajectory.
    n_anchors: number of anchor points along the trajectory.
    n_perturbations_per_anchor: number of perturbed samples per anchor.
    perturbation_half_widths: (1, n_states) tensor of state perturbation
        half-widths.
    voltage_trajectory_variation: (lo, hi) pair of (1, 4) tensors for the
        voltage shape coefficients.
    t_local_max: length (s) of each local trajectory.
    anchor_t_max: latest anchor time (default: t_dense[-1] - t_local_max).
    """
    generator = torch.Generator().manual_seed(seed)
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)

    if anchor_t_max is None:
        anchor_t_max = t_dense[-1] - t_local_max
    anchor_times = np.linspace(0.0, anchor_t_max, n_anchors)

    time_rows, x0_rows, u_rows, vp_rows, xeq_rows, result_rows = [], [], [], [], [], []
    n_failed = 0
    start = time_pkg.time()

    for a_idx, t_anchor in enumerate(anchor_times):
        # interpolate every state column at t_anchor
        x_anchor = np.array(
            [
                np.interp(t_anchor, t_dense, state_dense[:, k])
                for k in range(state_dense.shape[1])
            ]
        )
        x_anchor_t = torch.tensor(x_anchor).reshape(1, -1)

        vp_anchor_row = _fit_local_voltage_polynomial(
            t_dense, theta_dense, V_dense, t_anchor, t_local_max, order=2
        )

        for p_idx in range(n_perturbations_per_anchor):
            delta_x = (
                torch.rand((1, component.n_states), generator=generator) * 2 - 1
            ) * perturbation_half_widths
            x0 = x_anchor_t + delta_x

            lo, hi = voltage_trajectory_variation
            variation = lo + torch.rand((1, 4), generator=generator) * (hi - lo)
            vp_row = torch.tensor(vp_anchor_row).reshape(1, -1).clone()
            # Perturb only the slope and curvature (indices 2:6); theta0 and
            # V0 stay at the fitted anchor value.
            vp_row[:, 2:6] = vp_row[:, 2:6] + variation

            t_samples = _sample_time_mixture(
                n_time_samples_per_trajectory,
                time_mixture["t_min"],
                t_local_max,
                time_mixture["early_fraction"],
                time_mixture["early_window_frac"],
                generator,
            )

            _t0 = time_pkg.time()
            traj_states = _integrate_one_trajectory(
                component,
                voltage_profile,
                x0[0],
                control_input_row[0],
                vp_row,
                t_samples,
                t_local_max,
            )
            if verbose:
                print(
                    f"    anchor {a_idx + 1}/{n_anchors} perturbation {p_idx + 1}/{n_perturbations_per_anchor} "
                    f"took {time_pkg.time() - _t0:.2f}s",
                    flush=True,
                )
            if traj_states is None or np.abs(traj_states).max() > 15.0:
                n_failed += 1
                continue

            n_t = len(t_samples)
            time_rows.append(torch.tensor(t_samples).reshape(-1, 1))
            x0_rows.append(x0.repeat((n_t, 1)))
            u_rows.append(control_input_row.repeat((n_t, 1)))
            vp_rows.append(vp_row.repeat((n_t, 1)))
            xeq_rows.append(
                x_anchor_t.repeat((n_t, 1))
            )  # the anchor state takes the place of the equilibrium
            result_rows.append(torch.tensor(traj_states))

        if verbose and (a_idx + 1) % 5 == 0:
            elapsed = time_pkg.time() - start
            print(f"  anchor {a_idx + 1}/{n_anchors} done ({elapsed:.1f}s elapsed)")

    if n_failed:
        print(
            f"  WARNING: {n_failed} scenario-anchored samples failed to integrate/blew up and were dropped."
        )

    dataset_flat = dict(
        {
            "generator_config": component.gfm_config,
            "component_type": "GFM",
            "dataset_config": {
                "name": "scenario_anchored",
                "n_anchors": n_anchors,
                "n_perturbations_per_anchor": n_perturbations_per_anchor,
            },
            "time": torch.vstack(time_rows),
            "state_initial": torch.vstack(x0_rows),
            "control_input": torch.vstack(u_rows),
            "voltage_parametrisation": torch.vstack(vp_rows),
            "state_equilibrium": torch.vstack(xeq_rows),
            "state_result": torch.vstack(result_rows),
        }
    )
    theta_result, V_result = voltage_profile.get_voltage(
        time=dataset_flat["time"],
        voltage_parametrisation=dataset_flat["voltage_parametrisation"],
    )
    dataset_flat.update({"theta_result": theta_result, "V_result": V_result})
    return dataset_flat


def merge_flat_datasets(*datasets_flat):
    """
    Join two or more datasets row by row. The generator_config and
    component_type must match; dataset_config becomes a list of the merged
    datasets' configs.
    """
    assert len(datasets_flat) >= 2
    first = datasets_flat[0]
    for other in datasets_flat[1:]:
        assert other["component_type"] == first["component_type"]
        assert other["generator_config"] == first["generator_config"]

    tensor_keys = [
        "time",
        "state_initial",
        "control_input",
        "voltage_parametrisation",
        "state_equilibrium",
        "state_result",
        "theta_result",
        "V_result",
    ]
    merged = dict(
        {
            "generator_config": first["generator_config"],
            "component_type": first["component_type"],
            "dataset_config": [d["dataset_config"] for d in datasets_flat],
        }
    )
    for key in tensor_keys:
        merged[key] = torch.vstack([d[key] for d in datasets_flat])
    return merged
