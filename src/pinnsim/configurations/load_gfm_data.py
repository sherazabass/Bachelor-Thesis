def define_gfm_physical_parameters():
    parameter_dict = dict(
        {
            "rf": 0.06875,
            "lf": 0.05,
            "cf": 0.04569,
            "rt": 0.005,
            "lt": 0.02,
            "kp_v": 0.4,
            "ki_v": 0.2,
            "kp_c": 3.3,
            "ki_c": 16.5,
            "kFFi": 1.0,
            "kFFv": 1.0,
            "s_pf": 0.05,
            "s_qv": 0.5,
            "wq": 5.0,
            "v_ref": 1.0,
        }
    )
    return parameter_dict


# State scales computed from the training data with
# dataset_generation_gfm.compute_state_scaling_from_dataset(): the 95th
# percentile of |deviation from equilibrium| per state, at least 1e-3.
# Order matches GFMModel.state_names:
# ["xi_d","xi_q","v_fd","v_fq","i_fd","i_fq","i_td","i_tq","sigma_d","sigma_q","gamma_q","delta_gfm"]
_NORM_TO_SCALE_STATES = [
    0.064421,
    0.059314,
    0.201389,
    0.308239,
    2.917773,
    4.676187,
    2.923422,
    4.679238,
    0.018814,
    0.022287,
    0.240933,
    0.585073,
]

# Physics-residual scales from the same data with
# compute_residual_scaling_from_dataset(): the 95th percentile of |dx/dt|
# per equation, at least 1e-3. A separate scale is needed because the fast
# filter equations have much larger derivatives than their state changes;
# with the state scale they would dominate the physics loss.
# Same order as _NORM_TO_SCALE_STATES.
_NORM_TO_SCALE_RESIDUAL = [
    0.259273880159351,
    0.3421336429510454,
    133.6734817405287,
    168.93318117668377,
    903.269673740067,
    1369.018935995206,
    961.5452575626067,
    1298.6261012649707,
    0.10673301995372618,
    0.14854405267513296,
    13.67187747031818,
    41.30120412799941,
]


def get_gfm_data(seed=None, bus_id=None):
    """
    Return the config dict for GFMModel, like
    load_generator_data.get_machine_data().

    seed: an identifier string, e.g. "gfm_ieee9_3" (replacing IEEE-9 Gen 3).
    """
    assert seed is not None
    name = f"GFM ({seed})"

    gfm_config = dict({"generator_name": seed, "parameter_set_name": name})
    gfm_config.update(define_gfm_physical_parameters())
    gfm_config.update(
        {
            "norm_to_scale_delta": 1.0,
            "norm_to_scale_states": _NORM_TO_SCALE_STATES,
            "norm_to_scale_residual": _NORM_TO_SCALE_RESIDUAL,
        }
    )

    return gfm_config
