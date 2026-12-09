"""
The mixed SM9 - GFM - SM9 ("SGS") WSCC 9-bus network: Gen1 = SM9, Gen2 = grid-forming converter with virtual impedance
(Rv = 0.02), Gen3 = SM9, constant-impedance loads.

  * exact reference grid and the 30 training scenarios (same recipe as the all-SM9 network), with a cache of the dense
    exact trajectories (8 s, 1 ms output) in `data/sgs_scenarios`, so every scenario is simulated only once
  * training data for one slot of the network: anchors along the component's own cached trajectory -> perturbations ->
    re-integration of the true component ODE -> `train_/test_/collocation_<name>.pkl`

The perturbation half-widths are 1.5 x the largest excursions measured on these scenarios (`MEASURED` below).
Needs Assimulo to simulate scenarios (conda environment `pinnsim_pscc`); the cached scenarios are enough to generate data.
"""
import time as time_pkg

import numpy as np
import torch

from pinnsim import DATA_PATH, LEARNING_DATA_PATH
from pinnsim.configurations.load_dynamic_case import load_equilibrium_case
from pinnsim.configurations.load_gfm_data import get_gfm_data
from pinnsim.power_system_models.gfm_model_virtual_impedance import GFMModelVirtualImpedance
from pinnsim.power_system_models.power_grid import PowerGrid

SGS_SM9_IDS = ["ieee9_1_sgs", "ieee9_2_sm9net", "ieee9_3_sgs"]  # slot 2 is swapped for the GFM below
GFM_SLOT = 1  # 0-indexed (Gen2, bus 2, PV)
GFM_NAME = "gfm_ieee9_2_sgs_vi"
VIRTUAL_RESISTANCE = 0.02


def build_grid(gfm_config_override=None, sm9_ids=None):
    """-> (grid_model, eq_states, eq_controls, theta0, V0) of the SGS network; equilibria are
    recomputed with the virtual-impedance GFM in place (Rv shifts the GFM equilibrium)."""
    # sm9_ids: optional, e.g. the all-SM9 network's "_sm9net" names (same SM9 physics), so that the all-SM9
    # PINNs can be used in this grid (their generator_name must match).
    g0, _, _, theta0, V0 = load_equilibrium_case(
        case="ieee9", sm9_replacing=sm9_ids or SGS_SM9_IDS, load_model="constant_impedance"
    )
    comps = list(g0.components)
    cfg = dict(get_gfm_data(seed=GFM_NAME))
    if gfm_config_override:
        cfg.update(gfm_config_override)
    comps[GFM_SLOT] = GFMModelVirtualImpedance.from_values(cfg, virtual_resistance=VIRTUAL_RESISTANCE)
    grid = PowerGrid(network=g0.network, components=comps, component_bus_indices=g0.component_bus_indices)
    P, Q = g0.network.compute_power(torch.hstack([theta0, V0]))
    sp = [torch.stack([P[:, b], Q[:, b], theta0[:, b], V0[:, b]]).reshape((1, -1))
          for b in grid.component_bus_indices]
    st, ctrl = grid.compute_equilibrium_values(set_points=sp)
    return grid, st, ctrl, theta0, V0


LOAD_BUSES = [4, 6, 8]  # 0-indexed buses 5, 7, 9
PC_MULTIPLIERS = [0.70, 0.80, 0.90, 1.10, 1.20, 1.30]
LOAD_MULTIPLIERS = [0.80, 0.90, 1.10, 1.20]
HELD_OUT = dict(pc=[0.85, 0.75, 1.15, 1.25], load=[0.85, 1.15])
DT = 0.001
TIME_END = 8.0
CACHE_DIR = DATA_PATH / "sgs_scenarios"
SLOT_KIND = {0: "SM9", 1: "GFM", 2: "SM9"}


def all_scenarios():
    scenarios = [("pc", gen, m) for gen in range(3) for m in PC_MULTIPLIERS]
    scenarios += [("load", bus, m) for bus in LOAD_BUSES for m in LOAD_MULTIPLIERS]
    for kind, _, m in scenarios:
        assert m not in HELD_OUT[kind], "held-out magnitude in the training scenarios"
    return scenarios


def scenario_controls(grid, eq_controls, scenario):
    kind, where, mult = scenario
    controls = [c.clone() for c in eq_controls]
    if kind == "pc":
        controls[where][:, 0 if where == GFM_SLOT else 1] *= mult   # GFM [p_ref, q_ref]; SM9 [Vref, Pc]
    else:
        controls[grid.component_bus_indices.index(where)][:, 0:2] *= mult  # load P0, Q0
    return controls


def scenario_file(s_idx):
    return CACHE_DIR / f"scenario_{s_idx:02d}.pt"


def simulate_scenario(grid_tuple, scenario, time_end=TIME_END):
    from pinnsim.numerics import SimulatorAssimulo
    grid, eq_states, eq_controls, theta0, V0 = grid_tuple
    controls = scenario_controls(grid, eq_controls, scenario)
    results = SimulatorAssimulo(grid_model=grid, output_timestep_size=DT).simulate_trajectory(
        time_end=time_end, component_state_list_initial=[s.clone() for s in eq_states],
        control_input_list=controls, theta_initial=theta0, V_initial=V0,
    )
    return results, controls


def load_cached(s_idx):
    return torch.load(scenario_file(s_idx), weights_only=False)


def simulate_all_scenarios(part=0, of=1):
    """Simulate the scenarios (every `of`-th one, starting at `part`) and cache them; existing cache files are kept."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    grid_tuple = build_grid()
    scenarios = all_scenarios()
    for s_idx, scenario in enumerate(scenarios):
        if s_idx % of != part or scenario_file(s_idx).exists():
            continue
        t0 = time_pkg.time()
        results, controls = simulate_scenario(grid_tuple, scenario)
        torch.save(dict(scenario=scenario, results=results, controls=controls), scenario_file(s_idx))
        print(f"[{s_idx+1}/{len(scenarios)}] {scenario} done ({time_pkg.time()-t0:.0f}s)", flush=True)
    print("DONE", flush=True)


from pinnsim.dataset_functions.dataset_generation_gfm import (
    _sample_time_mixture,
    compute_residual_scaling_from_dataset,
    compute_state_scaling_from_dataset,
)
from pinnsim.dataset_functions.dataset_generation_gfm_scenario import extract_bus_trajectory
from pinnsim.dataset_functions.dataset_generation_sgs import merge_flat, sample_anchored
from pinnsim.dataset_functions.dataset_generation_sm9 import _BASE_CASE_SET_POINTS
from pinnsim.dataset_functions.dataset_handling import save_dataset_raw
from pinnsim.power_system_models.voltage_profile_polynomial import VoltageProfilePolynomial

EARLY_END = 2.5
N_ANCHORS = dict(train_early=20, test_early=5, train_late=12, test_late=3)
N_PERTURBATIONS_PER_ANCHOR = 5
T_LOCAL_MAX = 1.0
N_TIME_SAMPLES_PER_TRAJECTORY = 40
# SM9 exactly as the all-SM9 network; the GFM's fast converter transient gets a heavier, tighter early share.
TIME_MIXTURE = {
    "SM9": dict(t_min=0.0001, early_fraction=0.3, early_window_frac=0.2),
    "GFM": dict(t_min=0.0001, early_fraction=0.5, early_window_frac=0.1),
}
BASE_SEED = 97000
ANGLE_IDX = {0: 0, 1: 11, 2: 0}  # SM9 delta, GFM delta_gfm
SM9_ID = {0: "ieee9_1_sgs", 2: "ieee9_3_sgs"}
N_COLLOCATION = 10000


# Largest excursion of each state and largest spread of the voltage-polynomial coefficients over the 30 scenarios,
# per slot (0-indexed), for all scenarios and for the in-scope ones only (without the GFM's own setpoint steps).
MEASURED = {
    0: dict(
        kind='SM9',
        excursion=[0.13435492981131747, 0.8158886274748843, 0.027414855257130277, 0.10530902814609658, 0.18861586992609758, 0.030405219395358063, 0.3019113272916838, 0.21522151917571442, 0.263392954449271],
        voltage_coef_spread=[0.37525462499281004, 0.062153722552733326, 0.30143683380590247, 0.06360695827601827],
        excursion_inscope=[0.058332988399448504, 0.20598577570949206, 0.01718809269968591, 0.04585879112746016, 0.08510239277206844, 0.014327999898084531, 0.11322734259062717, 0.21522151917571442, 0.263392954449271],
        voltage_coef_spread_inscope=[0.08706462154005098, 0.015616874651415202, 0.07049873547533475, 0.014364572664662472],
        max_abs_state=14.68220458443342,
    ),
    1: dict(
        kind='GFM',
        excursion=[0.0029803325837741263, 0.00035323168436204617, 0.02741655591212, 0.0032714550440514716, 0.3997366456691467, 0.04933058968299995, 0.39979700177838917, 0.04833401859078112, 0.0014504686414386798, 0.00015947466557976743, 0.01937814608289467, 0.023804178185030708],
        voltage_coef_spread=[0.006354226521563422, 0.03745974376078775, 0.004438714526266485, 0.042967924114321106],
        excursion_inscope=[0.0004891230132783803, 0.00017045782750704062, 0.010690870779349826, 0.0032714550440514716, 0.08234850874781752, 0.04773678498275753, 0.08234312471939309, 0.047411765729752274, 0.00034183718925797496, 7.950968155944811e-05, 0.00940838745614496, 0.023804178185030708],
        voltage_coef_spread_inscope=[0.006354226521563422, 0.010575578519306248, 0.004438714526266485, 0.0077970610514967245],
        max_abs_state=14.62852411753024,
    ),
    2: dict(
        kind='SM9',
        excursion=[0.16559896752473746, 1.3168978540745198, 0.09135446459633656, 0.08578591088821219, 0.2656047361999956, 0.04745913943786745, 0.38729972898592346, 0.23196411053853527, 0.2516491641239711],
        voltage_coef_spread=[0.14221238354842636, 0.037821333565218516, 0.08853985899012962, 0.04258756220169818],
        excursion_inscope=[0.16559896752473746, 0.30163338343570933, 0.09135446459633656, 0.08578591088821219, 0.2656047361999956, 0.04745913943786745, 0.38729972898592346, 0.23196411053853527, 0.2516491641239711],
        voltage_coef_spread_inscope=[0.08844308645254012, 0.006613345863756435, 0.029129128817995065, 0.004269554383536396],
        max_abs_state=15.345541207436458,
    ),
}


def generate_sgs_dataset(slot_number, smoke=False, time_samples=N_TIME_SAMPLES_PER_TRAJECTORY, anchors_override=None,
                         widths="all", t_local_max=T_LOCAL_MAX, end_fraction=0.0, tag=""):
    """Write train_/test_/collocation_<name><suffix>.pkl for one slot (1, 2 or 3) of the SGS network.

    time_samples        time samples per trajectory (recipe: 40)
    anchors_override    (train_early, test_early, train_late, test_late), recipe: (20, 5, 12, 3)
    widths              "all": perturbation widths from all 30 scenarios (recipe) or "inscope": only the in-scope ones
                        (excluding the GFM's own setpoint steps, which are outside the case-study scope)
    t_local_max         horizon of each anchored trajectory and window of the local voltage-polynomial fit (recipe 1.0 s; PINNSim step 0.25 s)
    end_fraction        fraction of the time samples placed in the last 10 % of the horizon (the time PINNSim evaluates)
    tag                 suffix for the dataset file names (generator_name inside the files is unchanged)
    smoke               one scenario, tiny anchors: pipeline check, files get a _smoke suffix
    """
    slot = slot_number - 1
    n_time_samples = time_samples
    anchors = dict(N_ANCHORS)
    if anchors_override:
        anchors = dict(zip(("train_early", "test_early", "train_late", "test_late"), anchors_override))
    kind = SLOT_KIND[slot]
    time_mixture = dict(TIME_MIXTURE[kind], end_fraction=end_fraction)
    measured = MEASURED[slot]
    _sfx = "_inscope" if widths == "inscope" else ""
    half_x = (1.5 * torch.tensor(measured["excursion" + _sfx])).reshape(1, -1)
    half_v = 1.5 * torch.tensor(measured["voltage_coef_spread" + _sfx]).reshape(1, -1)
    voltage_variation = (-half_v, half_v)

    grid, _, _, _, _ = build_grid()
    component = grid.components[slot]
    if kind == "SM9":
        sm9_id = SM9_ID[slot]
        name = f"sm9_{sm9_id}"
        generator_config = dict(component.sm9_config, generator_name=sm9_id, parameter_set_name=f"SM9 ({sm9_id})")
        set_point, component_type = _BASE_CASE_SET_POINTS[sm9_id], "SM9"
    else:
        name = GFM_NAME
        generator_config = dict(component.gfm_config)  # includes virtual_resistance; norm scales added below
        set_point, component_type = None, "GFM_vi"
    angle_idx = ANGLE_IDX[slot]

    n_scen = len(all_scenarios())
    scen_ids = [0] if smoke else list(range(n_scen))
    suffix = ("_smoke" if smoke else "") + tag
    n_anch = dict(train_early=3, test_early=2) if smoke else anchors
    print(f"=== slot {slot_number} ({kind}, {name}): {len(scen_ids)} scenarios; half-widths {half_x.numpy().round(4)[0].tolist()} ===", flush=True)

    train_tiers, test_tiers, n_dropped = [], [], 0
    t_start = time_pkg.time()
    for k, s_idx in enumerate(scen_ids):
        t0 = time_pkg.time()
        d = load_cached(s_idx)
        t_d, x_d, th_d, V_d = extract_bus_trajectory(d["results"], slot)
        ctrl = d["controls"][slot].clone()

        def tier(n_anchors, seed, window):
            keep = (t_d >= window[0] - 1e-9) & (t_d <= window[1] + 1e-9)
            return sample_anchored(
                component=component, component_type=component_type, generator_config=generator_config,
                set_point=set_point, angle_idx=angle_idx, control_input_row=ctrl,
                t_dense=t_d[keep] - window[0], state_dense=x_d[keep], theta_dense=th_d[keep], V_dense=V_d[keep],
                n_anchors=n_anchors, n_perturbations_per_anchor=N_PERTURBATIONS_PER_ANCHOR,
                perturbation_half_widths=half_x, voltage_trajectory_variation=voltage_variation,
                n_time_samples_per_trajectory=n_time_samples, t_local_max=t_local_max,
                time_mixture=time_mixture, seed=seed,
            )

        seed = BASE_SEED + 1000 * slot + 2 * s_idx
        early, late = (0.0, EARLY_END + t_local_max), (EARLY_END, TIME_END)
        plan = [("train", n_anch["train_early"], seed, early), ("test", n_anch["test_early"], seed + 1, early)]
        if not smoke:
            plan += [("train", anchors["train_late"], seed + 500, late), ("test", anchors["test_late"], seed + 501, late)]
        for split, n_a, sd, win in plan:
            flat, nf = tier(n_a, sd, win)
            n_dropped += nf
            (train_tiers if split == "train" else test_tiers).append(flat)
        n_tr = sum(t["time"].shape[0] for t in train_tiers)
        print(f"--- [{k+1}/{len(scen_ids)}] {d['scenario']}: train rows so far={n_tr}, dropped so far={n_dropped} "
              f"({time_pkg.time()-t0:.0f}s, {(time_pkg.time()-t_start)/60:.1f} min total)", flush=True)

    merged = {}
    for split, tiers in (("train", train_tiers), ("test", test_tiers)):
        m = merge_flat(*tiers) if len(tiers) > 1 else tiers[0]
        _, inverse = torch.unique(torch.hstack([m["state_initial"], m["control_input"], m["voltage_parametrisation"]]),
                                  dim=0, return_inverse=True)
        m["trajectory_id"] = inverse.reshape(-1, 1).to(torch.get_default_dtype())
        assert not torch.isnan(m["state_result"]).any(), f"NaN in {split}"
        merged[split] = m

    if kind == "GFM":
        # Data-derived loss normalisation, same convention as load_gfm_data.py (95th percentile of
        # |x - x_anchor| and of the true |dx/dt| on the training rows).
        comp = GFMModelVirtualImpedance.from_values(dict(get_gfm_data(seed=GFM_NAME)), virtual_resistance=VIRTUAL_RESISTANCE)
        tr = merged["train"]
        scale_states = compute_state_scaling_from_dataset(tr).tolist()
        scale_resid = compute_residual_scaling_from_dataset(tr, comp).tolist()
        generator_config = dict(generator_config, norm_to_scale_states=scale_states, norm_to_scale_residual=scale_resid)
        print("GFM norm_to_scale_states  :", np.round(scale_states, 4).tolist())
        print("GFM norm_to_scale_residual:", np.round(scale_resid, 4).tolist(), flush=True)
        for m in merged.values():
            m["generator_config"] = generator_config

    for split, m in merged.items():
        save_dataset_raw(dataset_raw=m, dataset_name=f"{split}_{name}{suffix}", data_path=LEARNING_DATA_PATH)
        print(f"  saved {split}_{name}{suffix}.pkl ({m['time'].shape[0]} rows, "
              f"{int(m['trajectory_id'].max().item()) + 1} trajectories, max|state_result| {m['state_result'].abs().max():.2f})", flush=True)

    # ---- collocation: train-row bootstrap + half-width jitter, fresh early-weighted times, no simulation
    tr = merged["train"]
    gen = torch.Generator().manual_seed(BASE_SEED + 1000 * slot + 999)
    n_pts = 200 if smoke else N_COLLOCATION
    idx = torch.randint(0, tr["time"].shape[0], (n_pts,), generator=gen)
    x0, vp = tr["state_initial"][idx].clone(), tr["voltage_parametrisation"][idx].clone()
    x0 = x0 + (torch.rand(x0.shape, generator=gen) * 2 - 1) * 0.5 * half_x
    vp[:, 2:6] = vp[:, 2:6] + (torch.rand((n_pts, 4), generator=gen) * 2 - 1) * 0.5 * half_v
    tm = time_mixture
    times = torch.tensor(_sample_time_mixture(n_pts, tm["t_min"], t_local_max, tm["early_fraction"], tm["early_window_frac"], gen)).reshape(-1, 1)
    times = times[torch.randperm(n_pts, generator=gen)]
    theta_r, V_r = VoltageProfilePolynomial(order_polynomial=2).get_voltage(time=times, voltage_parametrisation=vp)
    coll = {k: v for k, v in tr.items() if k != "trajectory_id"}
    coll.update({"dataset_config": {"name": f"collocation_{name}{suffix}", "sampling": "train-domain bootstrap + jitter", "n_operating_points": n_pts},
                 "time": times, "state_initial": x0, "control_input": tr["control_input"][idx].clone(),
                 "state_equilibrium": tr["state_equilibrium"][idx].clone(), "voltage_parametrisation": vp,
                 "state_result": torch.zeros((n_pts, x0.shape[1])), "theta_result": theta_r, "V_result": V_r})
    save_dataset_raw(dataset_raw=coll, dataset_name=f"collocation_{name}{suffix}", data_path=LEARNING_DATA_PATH)
    print(f"  saved collocation_{name}{suffix}.pkl ({n_pts} rows)")
    print(f"ALL DONE ({(time_pkg.time()-t_start)/60:.1f} min total, {n_dropped} anchored draws dropped)", flush=True)
