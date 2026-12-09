from types import SimpleNamespace

from pinnsim import wandb_entity, wandb_project


def default_dataset_parameters():
    parameters_dict = {
        "dataset_size": {"value": 200},
        "dataset_split_seed": {"value": None},
        "dataset_collocation_size": {"value": 500},
        "dataset_collocation_split_seed": {"value": None},
        "generator_name": {"value": "ieee9_1"},
    }

    return parameters_dict


def default_core_network_parameters():
    parameters_dict = {
        "hidden_layer_size": {"value": 32},
        "n_hidden_layers": {"value": 2},
        "nn_model_init_seed": {"value": None},
    }

    return parameters_dict


def default_optimiser_parameters():
    parameters_dict = {
        # Stage 1: Adam for the first adam_epochs, to get into a good region
        # quickly. With 0 (default), only L-BFGS is used.
        "adam_epochs": {"value": 0},
        "adam_learning_rate": {"value": 1.0e-3},
        "adam_beta1": {"value": 0.9},
        "adam_beta2": {"value": 0.999},
        # Stage 2: L-BFGS refinement.
        "learning_rate": {"value": 1.0},
        "tolerance_change": {"value": 1e-9},
        "tolerance_grad": {"value": 1e-9},
        "history_size": {"value": 120},
        "line_search": {"value": False},
        "max_iterations": {"value": 25},
    }
    return parameters_dict


def default_scheduler_parameters():
    parameters_dict = {
        "physics_regulariser_max": {"value": 0.1},
        "physics_regulariser_epochs_to_tenfold": {"value": 10},
        "physics_regulariser_initial": {"value": 1.0e-6},
    }
    return parameters_dict


def default_workflow_parameters():
    parameters_dict = {
        "epochs": {"value": 50},
        "threads": {"value": 12},
        "run_counter": {"value": 0},
    }
    return parameters_dict


def default_hyperparameter_setup():
    parameters_dict = {}
    parameters_dict.update(default_dataset_parameters())
    parameters_dict.update(default_core_network_parameters())
    parameters_dict.update(default_optimiser_parameters())
    parameters_dict.update(default_scheduler_parameters())
    parameters_dict.update(default_workflow_parameters())

    sweep_config = {
        "program": "training_workflow.py",
        "method": "grid",
        "name": "default",
        "parameters": parameters_dict,
        "metric": {"name": "loss_validation_best", "goal": "minimize"},
    }

    return sweep_config


def convert_sweep_config_to_run_config(sweep_config):
    run_config_dict = dict(
        zip(
            list(sweep_config["parameters"].keys()),
            [subdict["value"] for subdict in sweep_config["parameters"].values()],
        )
    )
    run_config_dict.update({"project": wandb_project, "entity": wandb_entity})
    run_config = SimpleNamespace(**run_config_dict)
    return run_config


def ieee9_machines():
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 2000},
        dataset_size={"value": 2500},
        dataset_collocation_size={"value": 5000},
        generator_name={"values": ["ieee9_1", "ieee9_2", "ieee9_3"]},
    )
    sweep_config.update(name="pinnsim_ieee9_machines")
    return sweep_config


def ieee9_machine_ctrl(generator_name):
    """
    Config for a classical generator PINN that also takes the control input
    as a network input (the "ctrl" variant, see
    load_generator_data.get_machine_data). Same settings as ieee9_machines().
    """
    assert generator_name in ("ieee9_1ctrl", "ieee9_2ctrl", "ieee9_3ctrl")
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 2000},
        dataset_size={"value": 2500},
        dataset_collocation_size={"value": 5000},
        generator_name={"value": generator_name},
    )
    sweep_config.update(name=f"pinnsim_{generator_name}")
    return sweep_config


def gfm_ieee9():
    """
    Sweep config for the 12-state GFM PINN at Gen3 of the IEEE 9-bus network.

    dataset_size must stay slightly below the number of rows actually
    generated, because some trajectories can fail to integrate. Check the
    printed row counts after regenerating the dataset and adjust it.
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 6000},
        adam_epochs={"value": 500},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-10},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 3},
        dataset_size={"value": 110000},
        dataset_collocation_size={"value": 8000},
        generator_name={"value": "gfm_ieee9_3"},
        component_type={"value": "GFM"},
    )
    sweep_config.update(name="pinnsim_gfm_ieee9")
    return sweep_config


def gfm_ieee9_screening(
    physics_regulariser_max, epochs=800, adam_epochs=200, dataset_size=15000
):
    """
    Shorter, cheaper version of gfm_ieee9() for quick sweeps, for example
    of physics_regulariser_max. Everything else matches gfm_ieee9().
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": epochs},
        adam_epochs={"value": adam_epochs},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": physics_regulariser_max},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 3},
        dataset_size={"value": dataset_size},
        dataset_collocation_size={"value": 8000},
        generator_name={"value": "gfm_ieee9_3"},
        component_type={"value": "GFM"},
    )
    sweep_config.update(name="pinnsim_gfm_ieee9_screening")
    return sweep_config


def gfm_ieee9_cluster_sweep(
    physics_regulariser_max,
    gfm_state_loss_weight_override=None,
    epochs=6000,
    adam_epochs=500,
    dataset_size=62500,
    hidden_layer_size=64,
    n_hidden_layers=3,
    generator_name="gfm_ieee9_3",
    component_type="GFM",
    dataset_collocation_size=8000,
):
    """
    Full-size GFM sweep config for a grid search on a computing cluster.
    Same as gfm_ieee9() at its defaults; physics weight and per-state loss
    weights can be varied.

    generator_name: which GFM dataset and checkpoint name to train against
    (default "gfm_ieee9_3").
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": epochs},
        adam_epochs={"value": adam_epochs},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": physics_regulariser_max},
        hidden_layer_size={"value": hidden_layer_size},
        n_hidden_layers={"value": n_hidden_layers},
        dataset_size={"value": dataset_size},
        dataset_collocation_size={"value": dataset_collocation_size},
        generator_name={"value": generator_name},
        component_type={"value": component_type},
    )
    if gfm_state_loss_weight_override:
        sweep_config["parameters"].update(
            gfm_state_loss_weight_override={"value": gfm_state_loss_weight_override},
        )
    sweep_config.update(name="pinnsim_gfm_ieee9_cluster_sweep")
    return sweep_config


def sm9_ieee9():
    """
    Sweep config for a single SM9 PINN replacing Gen1 of the IEEE 9-bus
    network. Network size 64x4, as in the toolbox paper.
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 16360},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9")
    return sweep_config


def sm9_ieee9_boxonly():
    """
    Experiment: SM9 Gen1 trained only on independently sampled ("box")
    data, as in the original paper. Same settings as sm9_ieee9().
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 2500},
        dataset_collocation_size={"value": 5000},
        generator_name={"value": "sm9_ieee9_1_boxonly"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_boxonly")
    return sweep_config


def sm9_ieee9_selfdist_only():
    """
    Experiment: SM9 Gen1 trained only on data anchored on its own setpoint
    disturbance. Same settings as sm9_ieee9().
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 7960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_selfdist_only"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_selfdist_only")
    return sweep_config


def sm9_ieee9_task7b_only():
    """
    Experiment: SM9 Gen1 trained only on data anchored on a Gen2
    disturbance. Same settings as sm9_ieee9().
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 7960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_task7b_only"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_task7b_only")
    return sweep_config


def sm9_ieee9_task7b_diverse():
    """
    Experiment: like sm9_ieee9_task7b_only(), with disturbances of several
    sizes.
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 31960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_task7b_diverse"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_task7b_diverse")
    return sweep_config


def sm9_ieee9_selfdist_diverse():
    """
    Experiment: like sm9_ieee9_selfdist_only(), with disturbances of several
    sizes.
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 55960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_selfdist_diverse"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_selfdist_diverse")
    return sweep_config


def sm9_ieee9_boxtraj():
    """
    Experiment: box-sampled data, with each sampled point integrated as a
    whole trajectory (sample_trajectory_dataset) instead of one row per
    solve.
    """
    sweep_config = default_hyperparameter_setup()

    # Based on ieee9_machines(), with a larger network (128x4) for the nine
    # SM9 states and a short Adam warm-up, because pure L-BFGS could
    # diverge in the first epochs.
    sweep_config["parameters"].update(
        epochs={"value": 2000},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 0.1},
        hidden_layer_size={"value": 128},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 159960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_boxtraj"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_boxtraj")
    return sweep_config


def sm9_ieee9_boxtraj5k():
    """
    Experiment: sm9_ieee9_boxtraj() with more training trajectories.
    """
    sweep_config = sm9_ieee9_boxtraj()
    sweep_config["parameters"].update(
        physics_regulariser_max={"value": 1.0e-3},
        dataset_size={"value": 199960},
        generator_name={"value": "sm9_ieee9_1_boxtraj5k"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_boxtraj5k")
    return sweep_config


def sm9_ieee9_thevenin_mixed():
    """
    Experiment: trained on the Thevenin-paired dataset
    (sample_trajectory_dataset_thevenin_mixed). Same settings and dataset
    size as sm9_ieee9_boxtraj().
    """
    sweep_config = sm9_ieee9_boxtraj()
    sweep_config["parameters"].update(
        generator_name={"value": "sm9_ieee9_1_thevenin_mixed"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_thevenin_mixed")
    return sweep_config


def sm9_ieee9_dpu_avrtuned():
    """
    Experiment: like sm9_ieee9_boxtraj(), with the "_dpu_avrtuned" machine
    parameters (see load_sm9_data.py).
    """
    sweep_config = sm9_ieee9_boxtraj()
    sweep_config["parameters"].update(
        generator_name={"value": "sm9_ieee9_1_dpu_avrtuned"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_dpu_avrtuned")
    return sweep_config


def sm9_ieee9_coupled_diverse():
    """
    Experiment: trained on data from coupled network simulations with random
    disturbances.
    """
    sweep_config = default_hyperparameter_setup()

    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 95960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": "sm9_ieee9_1_coupled_diverse"},
        component_type={"value": "SM9"},
    )
    sweep_config.update(name="pinnsim_sm9_ieee9_coupled_diverse")
    return sweep_config


def sm9net(slot):
    """
    Config for the PINN of one generator (slot 1, 2 or 3) of the all-SM9
    network used in the thesis.

    The data come from coupled network simulations
    (dataset_generation_sm9net.py). Rows carry a trajectory_id, so the
    train/validation split is done by trajectory. dataset_size is slightly
    below the generated row count.

    L-BFGS uses learning_rate=0.1 without line search; a step size of 1.0 made
    training unstable for the SM9. Train with reject_bad_steps_multiplier=10
    as a safety net.
    """
    assert slot in (1, 2, 3)
    sweep_config = default_hyperparameter_setup()
    sweep_config["parameters"].update(
        epochs={"value": 1500},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        # 30 disturbances x 32 anchor points x 5 variations x 40 time samples
        # = 192000 rows, minus a small margin.
        dataset_size={"value": 191960},
        dataset_collocation_size={"value": 2500},
        generator_name={"value": f"sm9_ieee9_{slot}_sm9net"},
        component_type={"value": "SM9"},
        learning_rate={"value": 0.1},
        line_search={"value": False},
    )
    sweep_config.update(name=f"pinnsim_sm9net_gen{slot}")
    return sweep_config


def sm9_mixnet():
    """
    Config for the SM9 at Gen1 of the mixed network (classical generators
    at Gen2 and Gen3). Same settings as sm9net(1).
    """
    sweep_config = sm9net(1)
    sweep_config["parameters"].update(generator_name={"value": "sm9_ieee9_1_mixnet"})
    sweep_config.update(name="pinnsim_sm9_mixnet")
    return sweep_config


def sgs(slot):
    """
    Config for one PINN of the SM9-GFM-SM9 network: slots 1 and 3 are SM9,
    slot 2 is the GFM with virtual impedance. Same recipe as sm9net().
    """
    assert slot in (1, 2, 3)
    sweep_config = default_hyperparameter_setup()
    is_gfm = slot == 2
    sweep_config["parameters"].update(
        epochs={"value": 3700},
        adam_epochs={"value": 200},
        adam_learning_rate={"value": 1.0e-3},
        physics_regulariser_max={"value": 1.0e-3},
        hidden_layer_size={"value": 64},
        n_hidden_layers={"value": 4},
        dataset_size={"value": 191960},
        dataset_collocation_size={"value": 2500},
        generator_name={
            "value": "gfm_ieee9_2_sgs_vi" if is_gfm else f"sm9_ieee9_{slot}_sgs"
        },
        component_type={"value": "GFM_vi" if is_gfm else "SM9"},
        learning_rate={"value": 0.1},
        line_search={"value": False},
    )
    sweep_config.update(name=f"pinnsim_sgs_slot{slot}")
    return sweep_config


def sm9net_gen1():
    return sm9net(1)


def sm9net_gen2():
    return sm9net(2)


def sm9net_gen3():
    return sm9net(3)
