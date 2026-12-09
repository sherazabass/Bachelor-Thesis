import torch


def voltage_parametrisation_sampling():
    parameter_dict = dict(
        {
            "voltage_parametrisation_low": torch.tensor(
                [[-torch.pi, -0.1, -0.3, -0.4, -0.8, -0.5]]
            ),
            "voltage_parametrisation_high": torch.tensor(
                [[torch.pi, 0.35, 0.3, 0.4, 0.8, 0.5]]
            ),
        }
    )

    return parameter_dict


def define_time_sampling(time_sampling="linear"):
    if time_sampling == "linear":
        parameter_dict = dict(
            {
                "time_min": 0.0,
                "time_sampling": "linear",
            }
        )
    elif time_sampling == "log":
        parameter_dict = dict(
            {
                "time_min": 0.0001,
                "time_sampling": "log",
            }
        )
    else:
        raise Exception

    parameter_dict.update(time_max=0.5)

    return parameter_dict


def define_initial_state_sampling(state_sampling="annular"):
    assert state_sampling in ["radial", "annular", "square"]
    parameter_dict = dict({"radius": 0.25, "state_sampling": state_sampling})

    return parameter_dict


def control_input_multiplier_sampling():
    """
    Only used for "ctrl" generator names (see
    load_generator_data.get_machine_data). Range of the per-sample
    multiplier applied to [P_M, E_fd] at equilibrium. The P_M range covers
    the tested disturbances with a margin. E_fd varies only slightly, so
    that it is not a constant network input.
    """
    parameter_dict = dict(
        {
            "control_input_multiplier_low": torch.tensor([[0.4, 0.9]]),
            "control_input_multiplier_high": torch.tensor([[1.3, 1.1]]),
        }
    )

    return parameter_dict


def define_dataset_config(dataset_type, generator_id, seed):
    if dataset_type == "train":
        n_points = 2500
        simulate_dataset = True
    elif dataset_type == "test":
        n_points = 4000
        simulate_dataset = True
    elif dataset_type == "collocation":
        n_points = 10000
        simulate_dataset = False
    else:
        raise Exception

    parameters_dict = dict(
        {
            "n_operating_points": n_points,
            "simulate_dataset": simulate_dataset,
            "name": f"{dataset_type}_{generator_id}",
            # "name": f"{dataset_type}_log_{generator_id}",
            # "name": f"{dataset_type}_linear_{generator_id}",
            "sampling_seed": seed,
            "generator_id": generator_id,
        }
    )
    parameters_dict.update(voltage_parametrisation_sampling())
    parameters_dict.update(define_time_sampling(time_sampling="linear"))
    # parameters_dict.update(define_time_sampling(time_sampling="log"))
    parameters_dict.update(define_initial_state_sampling(state_sampling="annular"))
    if generator_id.endswith("ctrl"):
        parameters_dict.update(control_input_multiplier_sampling())

    return parameters_dict
