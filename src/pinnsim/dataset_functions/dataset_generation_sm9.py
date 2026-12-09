import time as time_pkg

import torch

from pinnsim.configurations.load_network_data import load_network_data
from pinnsim.configurations.load_sm9_data import get_sm9_data
from pinnsim.dataset_functions.dataset_handling import save_dataset_raw
from pinnsim.learning_functions.equilibrium_consistency import (
    sample_equilibrium_anchor_set_points,
)
from pinnsim.numerics.predictors.predictor_ode import PredictorODE
from pinnsim.power_system_models.sm9_model import SM9Model
from pinnsim.power_system_models.voltage_profile_polynomial import (
    VoltageProfilePolynomial,
)


def simulate_dataset(dataset):
    component = SM9Model(sm9_config=dataset["generator_config"])
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
    simulator = PredictorODE(component=component, voltage_profile=voltage_profile)
    time_extended = torch.hstack([dataset["time"] * 0.0, dataset["time"]])

    with torch.no_grad():
        state_results = torch.vstack(
            [
                simulator.predict_state(
                    time=time_extended[ii : ii + 1, :].reshape((-1, 1)),
                    state=dataset["state_initial"][ii : ii + 1, :],
                    control_input=dataset["control_input"][ii : ii + 1, :],
                    voltage_parametrisation=dataset["voltage_parametrisation"][
                        ii : ii + 1, :
                    ],
                )[1:, :]
                for ii in range(dataset["time"].shape[0])
            ]
        )

    theta, V = voltage_profile.get_voltage(
        time=dataset["time"], voltage_parametrisation=dataset["voltage_parametrisation"]
    )
    assert state_results.shape == dataset["state_initial"].shape
    dataset.update(
        {"state_result": state_results, "theta_result": theta, "V_result": V}
    )
    return dataset


def sample_time_values(n_points, time_sampling, time_min, time_max):
    if time_sampling == "linear":
        return time_min + torch.rand((n_points, 1)) * (time_max - time_min)
    elif time_sampling == "log":
        log_lo, log_hi = (
            torch.log(torch.tensor(time_min)),
            torch.log(torch.tensor(time_max)),
        )
        return torch.exp(log_lo + torch.rand((n_points, 1)) * (log_hi - log_lo))
    raise NotImplementedError


def sample_state_perturbation(n_points, half_widths):
    return (torch.rand((n_points, half_widths.shape[1])) * 2 - 1) * half_widths


def sample_voltage_variation(n_points, low, high):
    assert low.shape[1] == high.shape[1]
    return low + torch.rand((n_points, low.shape[1])) * (high - low)


def sample_log_uniform_scale(n_points, low, high):
    log_lo, log_hi = (
        torch.log(torch.tensor(float(low))),
        torch.log(torch.tensor(float(high))),
    )
    return torch.exp(log_lo + torch.rand((n_points, 1)) * (log_hi - log_lo))


# Steady-state set points [P, Q, theta, V] of each generator in the IEEE
# 9-bus network. They are stored here instead of running a power flow, which
# avoids importing the Assimulo solver. The values match the MATPOWER case9
# data.
_BASE_CASE_SET_POINTS = {
    "ieee9_1": torch.tensor(
        [
            [
                0.9031123656464616,
                0.2508338341120354,
                3.3997839730139295e-10,
                1.0400000004043246,
            ]
        ]
    ),
    "ieee9_2": torch.tensor([[1.3428, 0.024455, 0.099207, 1.025]]),
}
# Names of earlier single-generator experiments (see load_sm9_data.py).
_BASE_CASE_SET_POINTS["ieee9_1_boxonly"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_selfdist_only"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_task7b_only"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_task7b_diverse"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_selfdist_diverse"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_boxtraj"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_boxtraj5k"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_boxtrajnarrow"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_thevenin_mixed"] = _BASE_CASE_SET_POINTS["ieee9_1"]
_BASE_CASE_SET_POINTS["ieee9_1_coupled_diverse"] = _BASE_CASE_SET_POINTS["ieee9_1"]
# Parameter variants from load_sm9_data.py, same operating point.
for _slot in ["ieee9_1", "ieee9_2"]:
    _BASE_CASE_SET_POINTS[f"{_slot}_dpu"] = _BASE_CASE_SET_POINTS[_slot]
    _BASE_CASE_SET_POINTS[f"{_slot}_dpu_avrtuned"] = _BASE_CASE_SET_POINTS[_slot]
# All-SM9 network: power-flow set points of all three generators, from
# load_equilibrium_case(case="ieee9", sm9_replacing=[...sm9net],
# load_model="constant_impedance").
_BASE_CASE_SET_POINTS["ieee9_1_sm9net"] = torch.tensor(
    [[0.9031123714286704, 0.2508338406235578, 0.0, 1.04]]
)
_BASE_CASE_SET_POINTS["ieee9_2_sm9net"] = torch.tensor(
    [[1.3428000148163926, 0.024454805789748804, 0.09920712633543248, 1.025]]
)
_BASE_CASE_SET_POINTS["ieee9_3_sm9net"] = torch.tensor(
    [[0.9422702497767684, -0.11519391721368447, 0.06440152870955826, 1.025]]
)
# Mixed network (SM9 at Gen1, classical Gen2 and Gen3): Gen1 operating point.
_BASE_CASE_SET_POINTS["ieee9_1_mixnet"] = _BASE_CASE_SET_POINTS["ieee9_1_sm9net"]
# SM9-GFM-SM9 network: same power flow, Gen1 and Gen3.
_BASE_CASE_SET_POINTS["ieee9_1_sgs"] = _BASE_CASE_SET_POINTS["ieee9_1_sm9net"]
_BASE_CASE_SET_POINTS["ieee9_3_sgs"] = _BASE_CASE_SET_POINTS["ieee9_3_sm9net"]


def sample_near_equilibrium_tier(component, dataset_config, n_near, seed):
    """
    Sample n_near rows with small disturbances around many different nearby
    operating points.

    This adds training data close to equilibrium, where the base recipe has
    few samples, and gives the control inputs (Vref, Pc) a real spread, so
    their normalisation is well defined.

    The size of each disturbance is drawn log-uniformly between
    dataset_config["near_equilibrium_scale_min"] and ["..._max"], as a
    fraction of the normal ranges.
    """
    generator_id = dataset_config["generator_id"]
    base_set_point = _BASE_CASE_SET_POINTS[generator_id]

    state_equilibrium_near, control_input_near, theta_list, V_list = (
        sample_equilibrium_anchor_set_points(
            component=component,
            base_set_point=base_set_point,
            half_widths=dataset_config["near_equilibrium_set_point_half_widths"],
            n_points=n_near,
            seed=seed,
        )
    )
    n_valid = state_equilibrium_near.shape[0]
    if n_valid < n_near:
        print(
            f"  near-equilibrium tier: {n_valid}/{n_near} set points converged "
            f"(non-convergent points dropped, not resampled -- same convention "
            f"as the equilibrium-consistency anchor batch).",
            flush=True,
        )

    small_scale = sample_log_uniform_scale(
        n_valid,
        low=dataset_config["near_equilibrium_scale_min"],
        high=dataset_config["near_equilibrium_scale_max"],
    )
    state_perturbation_near = (
        sample_state_perturbation(
            n_points=n_valid, half_widths=dataset_config["perturbation_half_widths"]
        )
        * small_scale
    )
    time_values_near = sample_time_values(
        n_points=n_valid,
        time_sampling=dataset_config["time_sampling"],
        time_min=dataset_config["time_min"],
        time_max=dataset_config["time_max"],
    )
    # Only the shape coefficients of the voltage profile (columns 2-5) are
    # scaled down. Columns 0-1 (theta, V) already come from each row's own
    # operating point.
    voltage_shape_low = dataset_config["voltage_parametrisation_low"][:, 2:6]
    voltage_shape_high = dataset_config["voltage_parametrisation_high"][:, 2:6]
    voltage_shape_near = (
        sample_voltage_variation(
            n_points=n_valid, low=voltage_shape_low, high=voltage_shape_high
        )
        * small_scale
    )
    theta_v_near = torch.tensor(list(zip(theta_list, V_list))).reshape((n_valid, 2))
    voltage_parametrisation_near = torch.hstack([theta_v_near, voltage_shape_near])

    # The bus angle theta_i is added to delta, as in the normal tier below.
    initial_conditions_theta_near = (
        voltage_parametrisation_near[:, 0:1] @ component.state_to_delta.T
    )
    state_initial_near = (
        state_equilibrium_near + state_perturbation_near + initial_conditions_theta_near
    )

    return dict(
        state_initial=state_initial_near,
        control_input=control_input_near,
        state_equilibrium=state_equilibrium_near,
        voltage_parametrisation=voltage_parametrisation_near,
        time=time_values_near,
    )


def sample_dataset(dataset_config):
    n_points = dataset_config["n_operating_points"]
    set_point = _BASE_CASE_SET_POINTS[dataset_config["generator_id"]]
    near_equilibrium_fraction = dataset_config.get("near_equilibrium_fraction", 0.0)
    n_near = round(n_points * near_equilibrium_fraction)
    n_normal = n_points - n_near

    sm9_config = get_sm9_data(seed=dataset_config["generator_id"])
    component = SM9Model(sm9_config=sm9_config)
    state_equilibrium, equilibrium_control_input = component.compute_equilibrium(
        set_point=set_point
    )
    torch.random.manual_seed(seed=dataset_config["sampling_seed"])

    state_perturbation = sample_state_perturbation(
        n_points=n_normal, half_widths=dataset_config["perturbation_half_widths"]
    )

    time_values = sample_time_values(
        n_points=n_normal,
        time_sampling=dataset_config["time_sampling"],
        time_min=dataset_config["time_min"],
        time_max=dataset_config["time_max"],
    )
    assert dataset_config["voltage_parametrisation_low"].shape[1] == 6
    voltage_parametrisation_variation = sample_voltage_variation(
        n_points=n_normal,
        low=dataset_config["voltage_parametrisation_low"],
        high=dataset_config["voltage_parametrisation_high"],
    )
    voltage_parametrisation = voltage_parametrisation_variation + set_point[
        :, 3:4
    ] @ torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    # The theta0 variation is added to delta, because delta is measured
    # relative to the bus angle.
    initial_conditions_theta = (
        voltage_parametrisation_variation[:, 0:1] @ component.state_to_delta.T
    )

    initial_conditions = (
        state_equilibrium + state_perturbation + initial_conditions_theta
    )

    state_initial_all = initial_conditions
    control_input_all = equilibrium_control_input.repeat((n_normal, 1))
    state_equilibrium_all = state_equilibrium.repeat((n_normal, 1))
    voltage_parametrisation_all = voltage_parametrisation
    time_values_all = time_values

    if n_near > 0:
        near_tier = sample_near_equilibrium_tier(
            component=component,
            dataset_config=dataset_config,
            n_near=n_near,
            # Separate seed so this tier's random numbers differ from the
            # main sampling.
            seed=dataset_config["sampling_seed"] + 100000,
        )
        state_initial_all = torch.vstack(
            [state_initial_all, near_tier["state_initial"]]
        )
        control_input_all = torch.vstack(
            [control_input_all, near_tier["control_input"]]
        )
        state_equilibrium_all = torch.vstack(
            [state_equilibrium_all, near_tier["state_equilibrium"]]
        )
        voltage_parametrisation_all = torch.vstack(
            [voltage_parametrisation_all, near_tier["voltage_parametrisation"]]
        )
        time_values_all = torch.vstack([time_values_all, near_tier["time"]])

    dataset = dict(
        {
            "generator_config": component.sm9_config,
            "component_type": "SM9",
            "set_point": set_point,
            "dataset_config": dataset_config,
            "time": time_values_all,
            "state_initial": state_initial_all,
            "control_input": control_input_all,
            "state_equilibrium": state_equilibrium_all,
            "voltage_parametrisation": voltage_parametrisation_all,
        }
    )
    return dataset


def sample_trajectory_dataset(dataset_config):
    """
    Trajectory-based version of sample_dataset.

    sample_dataset solves the ODE once for every single row. Here each
    operating point is solved once over the whole horizon and read at
    n_time_samples times, so one solve gives many rows. The operating points
    are sampled in the same way as in sample_dataset.

    Rows get a "trajectory_id" column. Rows with the same id come from the
    same solve, so a train/validation split must be done by trajectory, not
    by row.
    """
    n_trajectories = dataset_config["n_trajectories"]
    n_time_samples = dataset_config["n_time_samples"]
    set_point = _BASE_CASE_SET_POINTS[dataset_config["generator_id"]]

    sm9_config = get_sm9_data(seed=dataset_config["generator_id"])
    component = SM9Model(sm9_config=sm9_config)
    state_equilibrium, equilibrium_control_input = component.compute_equilibrium(
        set_point=set_point
    )
    torch.random.manual_seed(seed=dataset_config["sampling_seed"])

    state_perturbation = sample_state_perturbation(
        n_points=n_trajectories, half_widths=dataset_config["perturbation_half_widths"]
    )
    voltage_parametrisation_variation = sample_voltage_variation(
        n_points=n_trajectories,
        low=dataset_config["voltage_parametrisation_low"],
        high=dataset_config["voltage_parametrisation_high"],
    )
    voltage_parametrisation = voltage_parametrisation_variation + set_point[
        :, 3:4
    ] @ torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    initial_conditions_theta = (
        voltage_parametrisation_variation[:, 0:1] @ component.state_to_delta.T
    )
    state_initial = state_equilibrium + state_perturbation + initial_conditions_theta

    # Uniform sample times per trajectory, sorted because the integrator
    # needs increasing times.
    time_min, time_max = dataset_config["time_min"], dataset_config["time_max"]
    time_samples = time_min + torch.rand((n_trajectories, n_time_samples)) * (
        time_max - time_min
    )
    time_samples, _ = torch.sort(time_samples, dim=1)

    return dict(
        {
            "generator_config": component.sm9_config,
            "component_type": "SM9",
            "set_point": set_point,
            "dataset_config": dataset_config,
            "state_initial_trajectory": state_initial,
            "control_input_trajectory": equilibrium_control_input.repeat(
                (n_trajectories, 1)
            ),
            "state_equilibrium_trajectory": state_equilibrium.repeat(
                (n_trajectories, 1)
            ),
            "voltage_parametrisation_trajectory": voltage_parametrisation,
            "time_samples_trajectory": time_samples,
        }
    )


def simulate_trajectory_dataset(dataset, verbose=True):
    """
    Integrate each trajectory once and return the states at its sample
    times, in the same row format as the other SM9 datasets. Same solver
    and tolerances as simulate_dataset.
    """
    component = SM9Model(sm9_config=dataset["generator_config"])
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
    simulator = PredictorODE(component=component, voltage_profile=voltage_profile)

    time_samples = dataset["time_samples_trajectory"]
    n_trajectories, n_time_samples = time_samples.shape

    time_rows, x0_rows, u_rows, vp_rows, xeq_rows, result_rows, id_rows = (
        [],
        [],
        [],
        [],
        [],
        [],
        [],
    )
    start = time_pkg.time()
    with torch.no_grad():
        for ii in range(n_trajectories):
            time_vector = torch.hstack([torch.zeros(1), time_samples[ii, :]]).reshape(
                (-1, 1)
            )
            states = simulator.predict_state(
                time=time_vector,
                state=dataset["state_initial_trajectory"][ii : ii + 1, :],
                control_input=dataset["control_input_trajectory"][ii : ii + 1, :],
                voltage_parametrisation=dataset["voltage_parametrisation_trajectory"][
                    ii : ii + 1, :
                ],
            )[1:, :]

            time_rows.append(time_samples[ii, :].reshape((-1, 1)))
            x0_rows.append(
                dataset["state_initial_trajectory"][ii : ii + 1, :].repeat(
                    (n_time_samples, 1)
                )
            )
            u_rows.append(
                dataset["control_input_trajectory"][ii : ii + 1, :].repeat(
                    (n_time_samples, 1)
                )
            )
            vp_rows.append(
                dataset["voltage_parametrisation_trajectory"][ii : ii + 1, :].repeat(
                    (n_time_samples, 1)
                )
            )
            xeq_rows.append(
                dataset["state_equilibrium_trajectory"][ii : ii + 1, :].repeat(
                    (n_time_samples, 1)
                )
            )
            result_rows.append(states)
            id_rows.append(torch.full((n_time_samples, 1), float(ii)))

            if verbose and (ii + 1) % 100 == 0:
                elapsed = time_pkg.time() - start
                rate = (ii + 1) / elapsed
                remaining = (n_trajectories - ii - 1) / rate
                print(
                    f"  {ii + 1}/{n_trajectories} trajectories "
                    f"({elapsed / 60:.1f} min elapsed, ~{remaining / 60:.1f} min left)",
                    flush=True,
                )

    dataset_flat = dict(
        {
            "generator_config": dataset["generator_config"],
            "component_type": dataset["component_type"],
            "set_point": dataset["set_point"],
            "dataset_config": dataset["dataset_config"],
            "time": torch.vstack(time_rows),
            "state_initial": torch.vstack(x0_rows),
            "control_input": torch.vstack(u_rows),
            "voltage_parametrisation": torch.vstack(vp_rows),
            "state_equilibrium": torch.vstack(xeq_rows),
            "state_result": torch.vstack(result_rows),
            "trajectory_id": torch.vstack(id_rows),
        }
    )
    theta, V = voltage_profile.get_voltage(
        time=dataset_flat["time"],
        voltage_parametrisation=dataset_flat["voltage_parametrisation"],
    )
    dataset_flat.update({"theta_result": theta, "V_result": V})
    return dataset_flat


def flatten_trajectory_dataset_unsimulated(dataset):
    """
    Collocation version of simulate_trajectory_dataset: same rows without
    integration, because the physics loss only needs the inputs.
    state_result is filled with zeros.
    """
    voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
    time_samples = dataset["time_samples_trajectory"]
    n_trajectories, n_time_samples = time_samples.shape

    def repeat_rows(key):
        return torch.vstack(
            [
                dataset[key][ii : ii + 1, :].repeat((n_time_samples, 1))
                for ii in range(n_trajectories)
            ]
        )

    dataset_flat = dict(
        {
            "generator_config": dataset["generator_config"],
            "component_type": dataset["component_type"],
            "set_point": dataset["set_point"],
            "dataset_config": dataset["dataset_config"],
            "time": time_samples.reshape((-1, 1)),
            "state_initial": repeat_rows("state_initial_trajectory"),
            "control_input": repeat_rows("control_input_trajectory"),
            "voltage_parametrisation": repeat_rows(
                "voltage_parametrisation_trajectory"
            ),
            "state_equilibrium": repeat_rows("state_equilibrium_trajectory"),
            "trajectory_id": torch.vstack(
                [
                    torch.full((n_time_samples, 1), float(ii))
                    for ii in range(n_trajectories)
                ]
            ),
        }
    )
    dataset_flat["state_result"] = torch.zeros(dataset_flat["state_initial"].shape)
    theta, V = voltage_profile.get_voltage(
        time=dataset_flat["time"],
        voltage_parametrisation=dataset_flat["voltage_parametrisation"],
    )
    dataset_flat.update({"theta_result": theta, "V_result": V})
    return dataset_flat


def generate_trajectory_dataset(dataset_config, data_path):
    start = time_pkg.time()
    dataset = sample_trajectory_dataset(dataset_config=dataset_config)
    if dataset_config["simulate_dataset"]:
        dataset = simulate_trajectory_dataset(dataset=dataset)
    else:
        dataset = flatten_trajectory_dataset_unsimulated(dataset=dataset)

    save_dataset_raw(
        dataset_raw=dataset, dataset_name=dataset_config["name"], data_path=data_path
    )
    end = time_pkg.time()
    print(
        f"Created and saved dataset {dataset_config['name']} in {end - start:.2f} s "
        f"({dataset['time'].shape[0]} rows from "
        f"{dataset_config['n_trajectories']} trajectories).",
        flush=True,
    )


# --- Thevenin-based pairing of state and bus voltage (an earlier experiment).
# Sampling the state and the bus voltage independently can give combinations
# that never occur in the network. This variant derives the starting bus
# voltage from the state, using a linear Thevenin equivalent of the rest of
# the network. Only the starting point is made consistent; the shape of the
# voltage profile is still sampled independently.


def compute_z_thevenin(bus_index, power_system_name="ieee9"):
    """
    Thevenin impedance of the network seen from `bus_index`: the diagonal
    entry of Z_bus = Y_bus^-1, using the line admittances only.
    """
    Y_bus = load_network_data(power_system_name)["Y_bus_pu"]
    Z_bus = torch.linalg.inv(Y_bus)
    return Z_bus[bus_index, bus_index]


def compute_thevenin_pair(
    component, state_equilibrium, set_point, state_perturbation, z_thevenin
):
    """
    Derive the starting bus voltage that matches a sampled state
    perturbation:

    1. Compute the current the perturbed state injects at the equilibrium
       bus voltage.
    2. Take its change from the equilibrium current.
    3. Multiply by z_thevenin to get the change of the bus voltage.
    4. Add the resulting bus-angle change to delta.

    This linear approximation is only valid for small perturbations, so it
    is only used for the near-equilibrium tier of
    sample_trajectory_dataset_thevenin_mixed.
    """
    theta0, V0 = set_point[:, 2:3], set_point[:, 3:4]
    state_provisional = state_equilibrium + state_perturbation

    I_D0, I_Q0 = component.compute_current_D_Q(state_equilibrium, theta=theta0, V=V0)
    I_D_prov, I_Q_prov = component.compute_current_D_Q(
        state_provisional, theta=theta0, V=V0
    )

    delta_I = torch.complex(I_D_prov - I_D0, I_Q_prov - I_Q0)
    V0_complex = V0 * torch.exp(1j * theta0)
    V_new_complex = V0_complex + z_thevenin * delta_I
    theta_new = torch.angle(V_new_complex)
    V_new = torch.abs(V_new_complex)

    theta_shift = theta_new - theta0
    state_initial = state_provisional + theta_shift @ component.state_to_delta.T

    return state_initial, theta_new, V_new


def sample_trajectory_dataset_thevenin_mixed(dataset_config):
    """
    Combine two groups of trajectories in one dataset:

    - A fraction `near_equilibrium_fraction` with small state perturbations
      and a matching starting voltage from compute_thevenin_pair.
    - The rest with the normal independent sampling, as in
      sample_trajectory_dataset, because the Thevenin step only works for
      small perturbations.
    """
    n_trajectories = dataset_config["n_trajectories"]
    n_time_samples = dataset_config["n_time_samples"]
    near_fraction = dataset_config["near_equilibrium_fraction"]
    n_near = round(n_trajectories * near_fraction)
    n_far = n_trajectories - n_near

    set_point = _BASE_CASE_SET_POINTS[dataset_config["generator_id"]]
    sm9_config = get_sm9_data(seed=dataset_config["generator_id"])
    component = SM9Model(sm9_config=sm9_config)
    state_equilibrium, equilibrium_control_input = component.compute_equilibrium(
        set_point=set_point
    )
    z_th = compute_z_thevenin(bus_index=dataset_config["thevenin_bus_index"])

    torch.random.manual_seed(seed=dataset_config["sampling_seed"])

    # --- Small perturbations with matching voltage ---
    small_scale = sample_log_uniform_scale(
        n_near,
        low=dataset_config["thevenin_scale_min"],
        high=dataset_config["thevenin_scale_max"],
    )
    state_perturbation_near = (
        sample_state_perturbation(
            n_points=n_near, half_widths=dataset_config["perturbation_half_widths"]
        )
        * small_scale
    )
    state_initial_near, theta_near, V_near = compute_thevenin_pair(
        component=component,
        state_equilibrium=state_equilibrium,
        set_point=set_point,
        state_perturbation=state_perturbation_near,
        z_thevenin=z_th,
    )
    voltage_shape_low = dataset_config["voltage_parametrisation_low"][:, 2:6]
    voltage_shape_high = dataset_config["voltage_parametrisation_high"][:, 2:6]
    voltage_shape_near = sample_voltage_variation(
        n_points=n_near, low=voltage_shape_low, high=voltage_shape_high
    )
    voltage_parametrisation_near = torch.hstack(
        [theta_near, V_near, voltage_shape_near]
    )

    # --- Normal independent sampling ---
    state_perturbation_far = sample_state_perturbation(
        n_points=n_far, half_widths=dataset_config["perturbation_half_widths"]
    )
    voltage_parametrisation_variation_far = sample_voltage_variation(
        n_points=n_far,
        low=dataset_config["voltage_parametrisation_low"],
        high=dataset_config["voltage_parametrisation_high"],
    )
    voltage_parametrisation_far = voltage_parametrisation_variation_far + set_point[
        :, 3:4
    ] @ torch.tensor([[0.0, 1.0, 0.0, 0.0, 0.0, 0.0]])
    initial_conditions_theta_far = (
        voltage_parametrisation_variation_far[:, 0:1] @ component.state_to_delta.T
    )
    state_initial_far = (
        state_equilibrium + state_perturbation_far + initial_conditions_theta_far
    )

    state_initial = torch.vstack([state_initial_near, state_initial_far])
    voltage_parametrisation = torch.vstack(
        [voltage_parametrisation_near, voltage_parametrisation_far]
    )

    time_min, time_max = dataset_config["time_min"], dataset_config["time_max"]
    time_samples = time_min + torch.rand((n_trajectories, n_time_samples)) * (
        time_max - time_min
    )
    time_samples, _ = torch.sort(time_samples, dim=1)

    return dict(
        {
            "generator_config": component.sm9_config,
            "component_type": "SM9",
            "set_point": set_point,
            "dataset_config": dataset_config,
            "state_initial_trajectory": state_initial,
            "control_input_trajectory": equilibrium_control_input.repeat(
                (n_trajectories, 1)
            ),
            "state_equilibrium_trajectory": state_equilibrium.repeat(
                (n_trajectories, 1)
            ),
            "voltage_parametrisation_trajectory": voltage_parametrisation,
            "time_samples_trajectory": time_samples,
        }
    )


def generate_trajectory_dataset_thevenin_mixed(dataset_config, data_path):
    start = time_pkg.time()
    dataset = sample_trajectory_dataset_thevenin_mixed(dataset_config=dataset_config)
    if dataset_config["simulate_dataset"]:
        dataset = simulate_trajectory_dataset(dataset=dataset)
    else:
        dataset = flatten_trajectory_dataset_unsimulated(dataset=dataset)

    save_dataset_raw(
        dataset_raw=dataset, dataset_name=dataset_config["name"], data_path=data_path
    )
    end = time_pkg.time()
    print(
        f"Created and saved dataset {dataset_config['name']} in {end - start:.2f} s "
        f"({dataset['time'].shape[0]} rows from "
        f"{dataset_config['n_trajectories']} trajectories).",
        flush=True,
    )


def generate_dataset(dataset_config, data_path):
    start = time_pkg.time()
    dataset = sample_dataset(dataset_config=dataset_config)
    if dataset_config["simulate_dataset"]:
        dataset = simulate_dataset(dataset=dataset)
    else:
        voltage_profile = VoltageProfilePolynomial(order_polynomial=2)
        theta, V = voltage_profile.get_voltage(
            dataset["time"], dataset["voltage_parametrisation"]
        )
        dataset.update(
            {
                "state_result": torch.zeros(dataset["state_initial"].shape),
                "theta_result": theta,
                "V_result": V,
            }
        )

    save_dataset_raw(
        dataset_raw=dataset, dataset_name=dataset_config["name"], data_path=data_path
    )
    end = time_pkg.time()
    print(
        f"Created and saved dataset {dataset_config['name']} in {end - start:.2f} s "
        f"({dataset['time'].shape[0]} rows).",
        flush=True,
    )
