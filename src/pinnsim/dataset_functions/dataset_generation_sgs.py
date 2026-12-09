"""
Trajectory-anchored sampler for the SM9-GFM-SM9 network, for both component types (SM9 and
GFM_vi). Same recipe as for the all-SM9 network: anchor points on the component's trajectory
from a coupled simulation, perturbation of the state and of the voltage polynomial's slope and
curvature, and integration of the exact component model.

One difference: samples are discarded if a state exceeds 15, but the angle is checked relative
to the trajectory's starting angle, because the absolute angle keeps growing when the system
frequency is off nominal.
"""

import numpy as np
import torch

from pinnsim.dataset_functions.dataset_generation_gfm import (
    _integrate_one_trajectory,
    _sample_time_mixture,
)
from pinnsim.dataset_functions.dataset_generation_gfm_scenario import (
    _fit_local_voltage_polynomial,
)
from pinnsim.power_system_models.voltage_profile_polynomial import (
    VoltageProfilePolynomial,
)

BLOWUP = 15.0


def is_blowup(traj_states, x0_angle, angle_idx):
    rel = np.array(traj_states, copy=True)
    rel[:, angle_idx] -= x0_angle
    return (not np.isfinite(rel).all()) or np.abs(rel).max() > BLOWUP


def sample_anchored(
    component,
    component_type,
    generator_config,
    set_point,
    angle_idx,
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
):
    generator = torch.Generator().manual_seed(seed)
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
    anchor_times = np.linspace(0.0, t_dense[-1] - t_local_max, n_anchors)

    time_rows, x0_rows, u_rows, vp_rows, xeq_rows, result_rows = [], [], [], [], [], []
    n_failed = 0
    for t_anchor in anchor_times:
        x_anchor_t = torch.tensor(
            np.array(
                [
                    np.interp(t_anchor, t_dense, state_dense[:, k])
                    for k in range(state_dense.shape[1])
                ]
            )
        ).reshape(1, -1)
        vp_anchor_row = _fit_local_voltage_polynomial(
            t_dense, theta_dense, V_dense, t_anchor, t_local_max, order=2
        )
        for _ in range(n_perturbations_per_anchor):
            x0 = (
                x_anchor_t
                + (torch.rand((1, component.n_states), generator=generator) * 2 - 1)
                * perturbation_half_widths
            )
            lo, hi = voltage_trajectory_variation
            variation = lo + torch.rand((1, 4), generator=generator) * (hi - lo)
            vp_row = torch.tensor(vp_anchor_row).reshape(1, -1).clone()
            vp_row[:, 2:6] = (
                vp_row[:, 2:6] + variation
            )  # theta0/V0 stay at the anchor's own fit
            t_samples = _sample_time_mixture(
                n_time_samples_per_trajectory,
                time_mixture["t_min"],
                t_local_max,
                time_mixture["early_fraction"],
                time_mixture["early_window_frac"],
                generator,
            )
            if time_mixture.get("end_fraction", 0.0) > 0.0:
                # optional: put a share of the samples into the last 10% of the horizon, where PINNSim evaluates the PINN
                t_samples = np.array(t_samples, dtype=float)
                k = int(round(time_mixture["end_fraction"] * len(t_samples)))
                if k > 0:
                    t_samples[-k:] = t_local_max * (
                        1.0 - 0.1 * torch.rand(k, generator=generator).numpy()
                    )
            traj = _integrate_one_trajectory(
                component,
                voltage_profile,
                x0[0],
                control_input_row[0],
                vp_row,
                t_samples,
                t_local_max,
            )
            if traj is None or is_blowup(traj, x0[0, angle_idx].item(), angle_idx):
                n_failed += 1
                continue
            n_t = len(t_samples)
            time_rows.append(torch.tensor(t_samples).reshape(-1, 1))
            x0_rows.append(x0.repeat((n_t, 1)))
            u_rows.append(control_input_row.repeat((n_t, 1)))
            vp_rows.append(vp_row.repeat((n_t, 1)))
            xeq_rows.append(x_anchor_t.repeat((n_t, 1)))
            result_rows.append(torch.tensor(traj))

    flat = {
        "generator_config": generator_config,
        "component_type": component_type,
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
    if set_point is not None:
        flat["set_point"] = set_point
    theta_result, V_result = voltage_profile.get_voltage(
        time=flat["time"], voltage_parametrisation=flat["voltage_parametrisation"]
    )
    flat.update({"theta_result": theta_result, "V_result": V_result})
    return flat, n_failed


def merge_flat(*datasets):
    first = datasets[0]
    for other in datasets[1:]:
        assert other["component_type"] == first["component_type"]
        assert other["generator_config"] == first["generator_config"]
    merged = {
        "generator_config": first["generator_config"],
        "component_type": first["component_type"],
        "dataset_config": [d["dataset_config"] for d in datasets],
    }
    if "set_point" in first:
        merged["set_point"] = first["set_point"]
    for key in [
        "time",
        "state_initial",
        "control_input",
        "voltage_parametrisation",
        "state_equilibrium",
        "state_result",
        "theta_result",
        "V_result",
    ]:
        merged[key] = torch.vstack([d[key] for d in datasets])
    return merged
