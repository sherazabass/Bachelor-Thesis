"""
Training data for the all-SM9 WSCC 9-bus network (every generator an SM9 with its own "_sm9net" parameters).

Recipe: real coupled simulation of 30 disturbance scenarios (8 s, exact DAE solver) -> anchor points along each
SM9's own trajectory (early and late tier) -> perturb each anchor -> re-integrate the true SM9 ODE -> train, test and
collocation datasets, one set per generator slot: `train_/test_/collocation_sm9_ieee9_{1,2,3}_sm9net.pkl`.

  * governor setpoint Pc of Gen1/2/3:  x0.70 0.80 0.90 1.10 1.20 1.30
  * load (P and Q) at bus 5/7/9:       x0.80 0.90 1.10 1.20
  * held out (never generated, used for testing): Pc x0.85 0.75 1.15 1.25, load x0.85 1.15

Needs Assimulo (conda environment `pinnsim_pscc`).
"""
import time as time_pkg

import torch
from pinnsim import LEARNING_DATA_PATH
from pinnsim.configurations.dataset_config_sm9 import (
    VOLTAGE_PARAMETRISATION_HIGH,
    VOLTAGE_PARAMETRISATION_LOW,
    define_sm9_dataset_config,
)
from pinnsim.configurations.load_dynamic_case import load_equilibrium_case
from pinnsim.dataset_functions.dataset_generation_sm9 import (
    _BASE_CASE_SET_POINTS,
    generate_dataset,
)
from pinnsim.dataset_functions.dataset_generation_sm9_scenario import (
    extract_bus_trajectory,
    merge_flat_datasets_sm9,
    sample_scenario_anchored_dataset_sm9,
)
from pinnsim.dataset_functions.dataset_handling import save_dataset_raw
from pinnsim.numerics import SimulatorAssimulo
from pinnsim.power_system_models import SM9Model

SM9_IDS = ["ieee9_1_sm9net", "ieee9_2_sm9net", "ieee9_3_sm9net"]
LOAD_BUSES = [4, 6, 8]  # 0-indexed buses 5, 7, 9
DT = 0.001
TIME_END = 8.0
# Anchor points come from two time windows: an early one for the transient
# and a late one for the settling response, so the new steady state after a
# disturbance is also covered.
EARLY_END = 2.5
N_ANCHORS_TRAIN_LATE = 12
N_ANCHORS_TEST_LATE = 3

PC_MULTIPLIERS = [0.70, 0.80, 0.90, 1.10, 1.20, 1.30]
LOAD_MULTIPLIERS = [0.80, 0.90, 1.10, 1.20]
HELD_OUT = dict(pc=[0.85, 0.75, 1.15, 1.25], load=[0.85, 1.15])  # never generated here

N_ANCHORS_TRAIN = 20
N_ANCHORS_TEST = 5
N_PERTURBATIONS_PER_ANCHOR = 5
T_LOCAL_MAX = 1.0
N_TIME_SAMPLES_PER_TRAJECTORY = 40
TIME_MIXTURE = dict(t_min=0.0001, early_fraction=0.3, early_window_frac=0.2)
BASE_SEED = 91000

# Perturbation half-widths around each anchor per generator, state order
# [delta, omega, Eq', Ed', Efd, Rf, VR, PM, PSV]: 1.5 times the largest
# change of each state over the training scenarios.
# delta and omega are measured relative to the bus voltage angle, because
# the common rotation of the system is already contained in the anchor.
_MEASURED_EXCURSION = torch.tensor([
    # delta-th  w-dth/dt   Eq'     Ed'     Efd     Rf      VR      PM      PSV
    [0.0856, 0.1105, 0.0232, 0.0674, 0.1197, 0.0199, 0.1614, 0.2183, 0.2634],  # Gen1
    [0.1293, 0.0924, 0.0646, 0.0703, 0.1478, 0.0248, 0.2251, 0.3141, 0.3499],  # Gen2
    [0.1654, 0.0954, 0.0895, 0.0861, 0.1582, 0.0253, 0.2431, 0.2335, 0.2526],  # Gen3
])
PERTURBATION_HALF_WIDTHS_SM9NET = [(1.5 * _MEASURED_EXCURSION[k]).reshape(1, -1) for k in range(3)]

# Variation of the voltage polynomial's shape coefficients around each
# anchor's own fit, per generator, order [theta slope, V slope, theta
# curvature, V curvature] (voltage_parametrisation[:, 2:6]): 1.5 times the
# largest spread along the real trajectories. The theta terms are relative
# to the rotor motion.
_MEASURED_VOLTAGE_COEF_SPREAD = torch.tensor([
    # theta1-w   V1      theta2-dw/2  V2
    [0.1737, 0.0235, 0.4858, 0.0191],  # Gen1
    [0.1862, 0.0089, 0.5663, 0.0053],  # Gen2
    [0.1737, 0.0108, 1.0035, 0.0061],  # Gen3
])
VOLTAGE_VARIATION_SM9NET = [(-1.5 * _MEASURED_VOLTAGE_COEF_SPREAD[k].reshape(1, -1),
                             1.5 * _MEASURED_VOLTAGE_COEF_SPREAD[k].reshape(1, -1)) for k in range(3)]


def all_scenarios():
    scenarios = [("pc", gen, m) for gen in range(3) for m in PC_MULTIPLIERS]
    scenarios += [("load", bus, m) for bus in LOAD_BUSES for m in LOAD_MULTIPLIERS]
    return scenarios


def build_grid():
    grid_model, eq_states, eq_controls, theta0, V0 = load_equilibrium_case(
        case="ieee9", sm9_replacing=SM9_IDS, load_model="constant_impedance"
    )
    for k in range(3):
        assert isinstance(grid_model.components[k], SM9Model)
        # The registered set point must be the grid's own operating point.
        sp = _BASE_CASE_SET_POINTS[SM9_IDS[k]]
        assert abs(sp[0, 2] - theta0[0, k]) < 1e-9 and abs(sp[0, 3] - V0[0, k]) < 1e-9
    return grid_model, eq_states, eq_controls, theta0, V0


def simulate_scenario(grid, scenario):
    grid_model, eq_states, eq_controls, theta0, V0 = grid
    kind, where, mult = scenario
    controls = [c.clone() for c in eq_controls]
    if kind == "pc":
        controls[where][:, 1] *= mult           # SM9 control input 1 = governor setpoint Pc
    else:
        li = grid_model.component_bus_indices.index(where)
        controls[li][:, 0:2] *= mult            # constant-impedance load: scale P0 and Q0
    results = SimulatorAssimulo(grid_model=grid_model, output_timestep_size=DT).simulate_trajectory(
        time_end=TIME_END, component_state_list_initial=[s.clone() for s in eq_states],
        control_input_list=controls, theta_initial=theta0, V_initial=V0,
    )
    return results, controls


def build_tier(grid_model, gen, results, controls, n_anchors, seed, voltage_trajectory_variation, window):
    t_dense, state_dense, theta_dense, V_dense = extract_bus_trajectory(results, gen)
    # window = (t_start, t_stop): anchors are spread over [t_start, t_stop - T_LOCAL_MAX]
    # of the real trajectory (the sampler anchors from its own t=0, so shift).
    keep = (t_dense >= window[0] - 1e-9) & (t_dense <= window[1] + 1e-9)
    t_dense, state_dense, theta_dense, V_dense = t_dense[keep] - window[0], state_dense[keep], theta_dense[keep], V_dense[keep]
    component = grid_model.components[gen]
    return sample_scenario_anchored_dataset_sm9(
        component=component,
        sm9_config=component.sm9_config,
        set_point=_BASE_CASE_SET_POINTS[SM9_IDS[gen]],
        control_input_row=controls[gen].clone(),
        t_dense=t_dense, state_dense=state_dense, theta_dense=theta_dense, V_dense=V_dense,
        n_anchors=n_anchors,
        n_perturbations_per_anchor=N_PERTURBATIONS_PER_ANCHOR,
        perturbation_half_widths=PERTURBATION_HALF_WIDTHS_SM9NET[gen],
        voltage_trajectory_variation=voltage_trajectory_variation,
        n_time_samples_per_trajectory=N_TIME_SAMPLES_PER_TRAJECTORY,
        t_local_max=T_LOCAL_MAX,
        time_mixture=TIME_MIXTURE,
        seed=seed,
        verbose=False,
    )


def generate_sm9net_dataset(gen_number, smoke=False):
    """Write train_/test_/collocation_sm9_ieee9_{gen_number}_sm9net.pkl; smoke=True is a one-scenario pipeline check."""
    gen = gen_number - 1
    sm9_id = SM9_IDS[gen]
    voltage_trajectory_variation = VOLTAGE_VARIATION_SM9NET[gen]

    scenarios = all_scenarios()
    for kind, _, m in scenarios:
        assert m not in HELD_OUT[kind], "held-out magnitude in the training scenarios"
    if smoke:
        scenarios = [("pc", gen, 0.90)]
        n_anchors_train, n_anchors_test, suffix = 3, 2, "_smoke"
    else:
        n_anchors_train, n_anchors_test, suffix = N_ANCHORS_TRAIN, N_ANCHORS_TEST, ""

    print(f"=== {sm9_id}: {len(scenarios)} scenarios ===", flush=True)
    grid = build_grid()
    grid_model = grid[0]
    time_start = time_pkg.time()
    train_tiers, test_tiers = [], []
    for s_idx, scenario in enumerate(scenarios):
        t0 = time_pkg.time()
        results, controls = simulate_scenario(grid, scenario)
        early = (0.0, EARLY_END + T_LOCAL_MAX)
        late = (EARLY_END, TIME_END)
        seed = BASE_SEED + 1000 * gen + 2 * s_idx
        train_tier = build_tier(grid_model, gen, results, controls, n_anchors_train, seed, voltage_trajectory_variation, early)
        test_tier = build_tier(grid_model, gen, results, controls, n_anchors_test, seed + 1, voltage_trajectory_variation, early)
        train_tiers.append(train_tier)
        test_tiers.append(test_tier)
        if not smoke:
            train_late = build_tier(grid_model, gen, results, controls, N_ANCHORS_TRAIN_LATE, seed + 500, voltage_trajectory_variation, late)
            test_late = build_tier(grid_model, gen, results, controls, N_ANCHORS_TEST_LATE, seed + 501, voltage_trajectory_variation, late)
            train_tiers.append(train_late)
            test_tiers.append(test_late)
        n_new = 2 if not smoke else 1
        print(f"--- [{s_idx+1}/{len(scenarios)}] {scenario}: train rows={sum(t['time'].shape[0] for t in train_tiers[-n_new:])} "
              f"test rows={sum(t['time'].shape[0] for t in test_tiers[-n_new:])} ({time_pkg.time()-t0:.0f}s)", flush=True)

    merged = {}
    for name, tiers in (("train", train_tiers), ("test", test_tiers)):
        m = merge_flat_datasets_sm9(*tiers) if len(tiers) > 1 else tiers[0]
        # Bare-id generator_name, matching the collocation file generated below
        # (setup_dataset asserts identical generator_config across the splits).
        m["generator_config"] = dict(m["generator_config"], generator_name=sm9_id, parameter_set_name=f"SM9 ({sm9_id})")
        # One id per (x0, u, Xi) trajectory, so training splits train/validation by
        # trajectory instead of by row (setup_dataset -> split_dataset_by_trajectory).
        _, inverse = torch.unique(torch.hstack([m["state_initial"], m["control_input"], m["voltage_parametrisation"]]),
                                  dim=0, return_inverse=True)
        m["trajectory_id"] = inverse.reshape(-1, 1).to(torch.get_default_dtype())
        assert not torch.isnan(m["state_result"]).any(), f"NaN in {name}"
        assert m["state_result"].abs().max().item() < 15.0, f"{name} exceeds blow-up threshold"
        merged[name] = m
        save_dataset_raw(dataset_raw=m, dataset_name=f"{name}_sm9_{sm9_id}{suffix}", data_path=LEARNING_DATA_PATH)
        print(f"  saved {name}_sm9_{sm9_id}{suffix}.pkl ({m['time'].shape[0]} rows, "
              f"{int(m['trajectory_id'].max().item()) + 1} trajectories)", flush=True)

    coll_config = define_sm9_dataset_config(dataset_type="collocation", generator_id=sm9_id, seed=BASE_SEED + 1000 * gen + 999)
    coll_config["name"] = f"collocation_sm9_{sm9_id}{suffix}"
    if smoke:
        coll_config["n_operating_points"] = 50
    generate_dataset(dataset_config=coll_config, data_path=LEARNING_DATA_PATH)

    print(f"ALL DONE ({(time_pkg.time()-time_start)/60:.1f} min total)", flush=True)
