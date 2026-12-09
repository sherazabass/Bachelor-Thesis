"""
Layered, trajectory-based dataset generation for the GFM component PINN.
"""

import time as time_pkg

import numpy as np
import torch
from scipy.integrate import solve_ivp

from pinnsim.configurations.load_gfm_data import get_gfm_data
from pinnsim.dataset_functions.dataset_handling import save_dataset_raw
from pinnsim.power_system_models.gfm_model import GFMModel
from pinnsim.power_system_models.voltage_profile_polynomial import (
    VoltageProfilePolynomial,
)


def _layer_labels(n_trajectories, layer_fractions, generator):
    counts = {
        "normal": round(n_trajectories * layer_fractions["normal"]),
        "boundary": round(n_trajectories * layer_fractions["boundary"]),
    }
    counts["disturbance"] = n_trajectories - counts["normal"] - counts["boundary"]
    labels = (
        ["normal"] * counts["normal"]
        + ["boundary"] * counts["boundary"]
        + ["disturbance"] * counts["disturbance"]
    )
    order = torch.randperm(n_trajectories, generator=generator).tolist()
    return [labels[i] for i in order]


def _sample_operating_points(n_trajectories, labels, config, generator):
    envelope = config["training_envelope"]
    observed_p = (envelope["P_min"], envelope["P_max"])
    observed_q = (envelope["Q_min"], envelope["Q_max"])
    observed_v = (envelope["V_min"], envelope["V_max"])
    theta_lo, theta_hi = config["theta_anchor_range"]

    # The "boundary" layer samples the outer bands of the range on purpose,
    # instead of reaching them only rarely by uniform sampling.
    P = torch.zeros((n_trajectories, 1))
    Q = torch.zeros((n_trajectories, 1))
    V = torch.zeros((n_trajectories, 1))
    for i, layer in enumerate(labels):
        u = torch.rand((3,), generator=generator)
        if layer == "boundary":
            # sample within the outer 20% band on whichever side a coin flip picks
            side = torch.rand((3,), generator=generator) < 0.5
            for arr, (lo, hi), s in zip(
                (P, Q, V), (observed_p, observed_q, observed_v), side
            ):
                span = hi - lo
                if s:
                    arr[i, 0] = (
                        lo + torch.rand((1,), generator=generator).item() * 0.2 * span
                    )
                else:
                    arr[i, 0] = (
                        hi - torch.rand((1,), generator=generator).item() * 0.2 * span
                    )
        else:
            P[i, 0] = observed_p[0] + u[0].item() * (observed_p[1] - observed_p[0])
            Q[i, 0] = observed_q[0] + u[1].item() * (observed_q[1] - observed_q[0])
            V[i, 0] = observed_v[0] + u[2].item() * (observed_v[1] - observed_v[0])

    theta = theta_lo + torch.rand((n_trajectories, 1), generator=generator) * (
        theta_hi - theta_lo
    )
    return P, Q, V, theta


def _sample_state_perturbation(labels, config, n_states, generator):
    half_widths = config["perturbation_half_widths"]
    delta_x = torch.zeros((len(labels), n_states))
    for i, layer in enumerate(labels):
        hw = half_widths[layer]
        delta_x[i : i + 1, :] = (
            torch.rand((1, n_states), generator=generator) * 2 - 1
        ) * hw
    return delta_x


def _sample_voltage_variation(labels, config, generator):
    variation_ranges = config["voltage_trajectory_variation"]
    variation = torch.zeros((len(labels), 4))
    for i, layer in enumerate(labels):
        lo, hi = variation_ranges[layer]
        variation[i : i + 1, :] = lo + torch.rand((1, 4), generator=generator) * (
            hi - lo
        )
    return variation


def _sample_time_mixture(
    n_points, t_min, t_max, early_fraction, early_window_frac, generator
):
    n_early = round(n_points * early_fraction)
    n_rest = n_points - n_early

    early_window_end = t_min + early_window_frac * (t_max - t_min)
    # log-biased within the early window -> disproportionate density right at t~0
    log_lo, log_hi = np.log(t_min), np.log(early_window_end)
    u_early = torch.rand((n_early,), generator=generator).numpy()
    t_early = np.exp(log_lo + u_early * (log_hi - log_lo))

    t_rest = t_min + torch.rand((n_rest,), generator=generator).numpy() * (
        t_max - t_min
    )

    times = np.sort(np.concatenate([t_early, t_rest]))
    return times


def check_equilibrium_stability(
    component, x_eq, u_eq, theta, V, max_real_eig_threshold=-0.02
):
    """
    Check whether an equilibrium is stable, using the eigenvalues of the
    Jacobian of compute_rhs. At extreme operating points the equilibrium
    can be unstable, and such points are skipped before integrating.
    """

    def f(x):
        return component.compute_rhs(
            None,
            x.reshape(1, -1),
            u_eq.reshape(1, -1),
            theta.reshape(1, 1),
            V.reshape(1, 1),
        ).flatten()

    jacobian = torch.autograd.functional.jacobian(f, x_eq)
    eigenvalues = torch.linalg.eigvals(jacobian)
    return eigenvalues.real.max().item() < max_real_eig_threshold


def _resample_operating_points_until_stable(
    component, n_trajectories, labels, config, generator, max_attempts=8
):
    P, Q, V, theta = _sample_operating_points(n_trajectories, labels, config, generator)
    set_points = torch.hstack([P, Q, theta, V])
    state_equilibrium, control_input = component.compute_equilibrium(set_points)

    n_resampled_total = 0
    for attempt in range(max_attempts):
        unstable = [
            i
            for i in range(n_trajectories)
            if not check_equilibrium_stability(
                component, state_equilibrium[i], control_input[i], theta[i], V[i]
            )
        ]
        if not unstable:
            break
        n_resampled_total += len(unstable)
        labels_unstable = [labels[i] for i in unstable]
        P_new, Q_new, V_new, theta_new = _sample_operating_points(
            len(unstable), labels_unstable, config, generator
        )
        set_points_new = torch.hstack([P_new, Q_new, theta_new, V_new])
        state_eq_new, control_new = component.compute_equilibrium(set_points_new)
        for j, i in enumerate(unstable):
            P[i], Q[i], V[i], theta[i] = P_new[j], Q_new[j], V_new[j], theta_new[j]
            state_equilibrium[i], control_input[i] = state_eq_new[j], control_new[j]
    else:
        still_unstable = [
            i
            for i in range(n_trajectories)
            if not check_equilibrium_stability(
                component, state_equilibrium[i], control_input[i], theta[i], V[i]
            )
        ]
        if still_unstable:
            print(
                f"  WARNING: {len(still_unstable)} operating points still unstable after "
                f"{max_attempts} resample attempts; keeping them (rare corner of the envelope)."
            )

    if n_resampled_total:
        print(
            f"  Rejected and resampled {n_resampled_total} dynamically-unstable "
            f"equilibria (no current-limiting modeled in this GFM -- expected at the "
            f"electrically extreme corners of the envelope)."
        )

    return P, Q, V, theta, state_equilibrium, control_input


def sample_dataset_gfm(dataset_config):
    generator = torch.Generator().manual_seed(dataset_config["sampling_seed"])

    gfm_config = get_gfm_data(seed=dataset_config["gfm_seed"])
    component = GFMModel(gfm_config=gfm_config)

    n_trajectories = dataset_config["n_trajectories"]
    labels = _layer_labels(n_trajectories, dataset_config["layer_fractions"], generator)

    P, Q, V, theta, state_equilibrium, control_input = (
        _resample_operating_points_until_stable(
            component, n_trajectories, labels, dataset_config, generator
        )
    )

    delta_x = _sample_state_perturbation(
        labels, dataset_config, component.n_states, generator
    )
    state_initial = state_equilibrium + delta_x

    voltage_variation = _sample_voltage_variation(labels, dataset_config, generator)
    # voltage_parametrisation = [theta0, V0, theta1, V1, theta2, V2]; theta0,V0
    # must match the (theta, V) actually used to solve the equilibrium above,
    # so state and voltage stay consistent at t=0.
    voltage_parametrisation = torch.hstack(
        [
            theta,
            V,
            voltage_variation[:, 0:1],
            voltage_variation[:, 1:2],
            voltage_variation[:, 2:3],
            voltage_variation[:, 3:4],
        ]
    )

    t_min, t_max = (
        dataset_config["time_horizon"]["t_min"],
        dataset_config["time_horizon"]["t_max"],
    )
    n_t = dataset_config["n_time_samples_per_trajectory"]
    early_fraction = dataset_config["time_mixture"]["early_fraction"]
    early_window_frac = dataset_config["time_mixture"]["early_window_frac"]
    time_samples_per_trajectory = [
        _sample_time_mixture(
            n_t, t_min, t_max, early_fraction, early_window_frac, generator
        )
        for _ in range(n_trajectories)
    ]

    dataset = dict(
        {
            "gfm_config": gfm_config,
            "dataset_config": dataset_config,
            "layer_labels": labels,
            "P": P,
            "Q": Q,
            "V": V,
            "theta": theta,
            "state_equilibrium_trajectory": state_equilibrium,
            "control_input_trajectory": control_input,
            "state_initial_trajectory": state_initial,
            "voltage_parametrisation_trajectory": voltage_parametrisation,
            "time_samples_per_trajectory": time_samples_per_trajectory,
        }
    )
    return dataset


def _integrate_one_trajectory(
    component, voltage_profile, x0, u, voltage_parametrisation_row, t_samples, t_max
):
    u_np = u.numpy()
    vp_row = voltage_parametrisation_row.reshape(1, -1)

    def rhs(t, x):
        x_t = torch.from_numpy(x).reshape(1, -1)
        theta, V = voltage_profile.get_voltage(
            time=torch.tensor([[t]]), voltage_parametrisation=vp_row
        )
        dx = component.update_function(
            time=torch.tensor([[t]]),
            state=x_t,
            control_input=torch.from_numpy(u_np).reshape(1, -1),
            theta=theta,
            V=V,
        )
        return dx.numpy().flatten()

    t_eval = np.unique(np.concatenate([[0.0], t_samples, [t_max]]))
    sol = solve_ivp(
        rhs, [0.0, t_max], x0.numpy(), method="BDF", t_eval=t_eval, rtol=1e-7, atol=1e-9
    )
    if not sol.success:
        return None
    # look up exactly the requested t_samples (t_eval is a superset, sorted)
    idx = np.searchsorted(t_eval, t_samples)
    return sol.y[:, idx].T  # (n_t_samples, n_states)


def simulate_dataset_gfm(dataset, verbose=True):
    gfm_config = dataset["gfm_config"]
    component = GFMModel(gfm_config=gfm_config)
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
    t_max = dataset["dataset_config"]["time_horizon"]["t_max"]

    n_trajectories = dataset["state_initial_trajectory"].shape[0]
    time_rows, x0_rows, u_rows, vp_rows, xeq_rows, result_rows = [], [], [], [], [], []

    n_failed = 0
    start = time_pkg.time()
    for i in range(n_trajectories):
        x0 = dataset["state_initial_trajectory"][i]
        u = dataset["control_input_trajectory"][i]
        vp_row = dataset["voltage_parametrisation_trajectory"][i : i + 1, :]
        t_samples = dataset["time_samples_per_trajectory"][i]

        traj_states = _integrate_one_trajectory(
            component, voltage_profile, x0, u, vp_row, t_samples, t_max
        )
        # A large voltage change can still make a stable point diverge, so
        # diverging trajectories are dropped.
        if traj_states is None or np.abs(traj_states).max() > 15.0:
            n_failed += 1
            continue

        n_t = len(t_samples)
        time_rows.append(torch.tensor(t_samples).reshape(-1, 1))
        x0_rows.append(x0.reshape(1, -1).repeat((n_t, 1)))
        u_rows.append(u.reshape(1, -1).repeat((n_t, 1)))
        vp_rows.append(vp_row.repeat((n_t, 1)))
        xeq_rows.append(
            dataset["state_equilibrium_trajectory"][i : i + 1, :].repeat((n_t, 1))
        )
        result_rows.append(torch.tensor(traj_states))

        if verbose and (i + 1) % 25 == 0:
            elapsed = time_pkg.time() - start
            print(
                f"  simulated {i + 1}/{n_trajectories} trajectories ({elapsed:.1f}s elapsed)"
            )

    if n_failed:
        print(
            f"  WARNING: {n_failed}/{n_trajectories} trajectories failed to integrate and were dropped."
        )

    dataset_flat = dict(
        {
            "generator_config": gfm_config,  # key name kept for cross-compatibility, see dataset_object.py
            "component_type": "GFM",
            "dataset_config": dataset["dataset_config"],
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


def flatten_collocation_dataset(dataset):
    """Collocation points: only the inputs (t, x0, u, Xi), no ODE solve."""
    gfm_config = dataset["gfm_config"]
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)

    n_trajectories = dataset["state_initial_trajectory"].shape[0]
    time_rows, x0_rows, u_rows, vp_rows, xeq_rows = [], [], [], [], []
    for i in range(n_trajectories):
        t_samples = dataset["time_samples_per_trajectory"][i]
        n_t = len(t_samples)
        time_rows.append(torch.tensor(t_samples).reshape(-1, 1))
        x0_rows.append(
            dataset["state_initial_trajectory"][i : i + 1, :].repeat((n_t, 1))
        )
        u_rows.append(
            dataset["control_input_trajectory"][i : i + 1, :].repeat((n_t, 1))
        )
        vp_rows.append(
            dataset["voltage_parametrisation_trajectory"][i : i + 1, :].repeat((n_t, 1))
        )
        xeq_rows.append(
            dataset["state_equilibrium_trajectory"][i : i + 1, :].repeat((n_t, 1))
        )

    dataset_flat = dict(
        {
            "generator_config": gfm_config,
            "component_type": "GFM",
            "dataset_config": dataset["dataset_config"],
            "time": torch.vstack(time_rows),
            "state_initial": torch.vstack(x0_rows),
            "control_input": torch.vstack(u_rows),
            "voltage_parametrisation": torch.vstack(vp_rows),
            "state_equilibrium": torch.vstack(xeq_rows),
        }
    )
    dataset_flat["state_result"] = torch.zeros(dataset_flat["state_initial"].shape)
    theta_result, V_result = voltage_profile.get_voltage(
        time=dataset_flat["time"],
        voltage_parametrisation=dataset_flat["voltage_parametrisation"],
    )
    dataset_flat.update({"theta_result": theta_result, "V_result": V_result})
    return dataset_flat


def generate_dataset_gfm(dataset_config, data_path):
    start = time_pkg.time()
    dataset = sample_dataset_gfm(dataset_config)
    if dataset_config["simulate_dataset"]:
        dataset_flat = simulate_dataset_gfm(dataset)
    else:
        dataset_flat = flatten_collocation_dataset(dataset)

    save_dataset_raw(
        dataset_raw=dataset_flat,
        dataset_name=dataset_config["name"],
        data_path=data_path,
    )
    end = time_pkg.time()
    print(
        f"Created and saved dataset {dataset_config['name']} in {end - start:.2f}s "
        f"({dataset_flat['time'].shape[0]} rows)."
    )
    return dataset_flat


def compute_state_scaling_from_dataset(dataset_flat, percentile_based=True):
    """
    Typical size of each state in a generated dataset, for GFMModel's
    norm_to_scale_states. Uses the deviation from each row's own
    equilibrium, because the dataset covers many operating points.
    """
    deviation = dataset_flat["state_result"] - dataset_flat["state_equilibrium"]
    if percentile_based:
        # robust to a handful of extreme rows; ~2 std-equivalent width
        scale = torch.quantile(deviation.abs(), 0.95, dim=0)
    else:
        scale = deviation.std(dim=0)
    scale = torch.clamp(
        scale, min=1e-3
    )  # avoid near-zero scale for barely-moving states
    return scale


def compute_residual_scaling_from_dataset(
    dataset_flat, component, percentile_based=True
):
    """
    Typical size of dx/dt for each equation, for the physics-residual loss.

    A separate scale is needed because the fast filter and current
    equations have small time constants, so their derivatives are much
    larger than their state changes. With the state scale they would
    dominate the physics loss.

    Uses the true dx/dt from component.update_function on the training
    data, so it does not depend on a trained model.
    """
    f_state = component.update_function(
        time=dataset_flat["time"],
        state=dataset_flat["state_result"],
        control_input=dataset_flat["control_input"],
        theta=dataset_flat["theta_result"],
        V=dataset_flat["V_result"],
    )
    if percentile_based:
        scale = torch.quantile(f_state.abs(), 0.95, dim=0)
    else:
        scale = f_state.std(dim=0)
    scale = torch.clamp(scale, min=1e-3)
    return scale
