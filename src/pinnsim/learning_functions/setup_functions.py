import torch
import torch.utils.data

from pinnsim.dataset_functions.dataset_object import TrajectoryDataset
from pinnsim.learning_functions.dynamical_system_NN import DynamicalSystemResidualNN
from pinnsim.learning_functions.loss_weight_scheduler import LossWeightScheduler
from pinnsim.power_system_models.voltage_profile_polynomial import (
    VoltageProfilePolynomial,
)


def default_nn_io_selection(component):
    """
    Which states/control inputs feed the NN input.

    By default every state and control input is used, so a new component
    type works without changing this function. A component can exclude
    some by defining `nn_state_mask` or `nn_control_input_mask`. Example:
    GeneratorModel excludes E_q_prime and E_d_prime, which are constant in
    the classical model, and its control input unless
    `include_control_input` is set.
    """
    use_states = getattr(component, "nn_state_mask", None)
    if use_states is None:
        use_states = [True] * component.n_states
    use_control_inputs = getattr(component, "nn_control_input_mask", None)
    if use_control_inputs is None:
        use_control_inputs = [True] * component.n_control_inputs
    return dict(use_states=use_states, use_control_inputs=use_control_inputs)


def setup_nn_model(config, power_system_model, training_dataset=None):
    io_selection = default_nn_io_selection(power_system_model)
    nn_model = DynamicalSystemResidualNN(
        hidden_layer_size=config.hidden_layer_size,
        n_hidden_layers=config.n_hidden_layers,
        pytorch_init_seed=config.nn_model_init_seed,
        voltage_profile=VoltageProfilePolynomial(order_polynomial=2),
        component=power_system_model,
        use_states=io_selection["use_states"],
        use_control_inputs=io_selection["use_control_inputs"],
        use_voltage_parametrisation=[True] * 6,
    )

    if training_dataset is not None:
        nn_model.adjust_to_dataset(dataset=training_dataset.dataset)

    return nn_model


def setup_optimiser(nn_model, config):
    """
    Return both optimisers as {"adam": ..., "lbfgs": ...}: Adam first to
    get into a good region, then L-BFGS for refinement. workflow.py switches
    at config.adam_epochs; with adam_epochs=0 only L-BFGS is used.
    """
    optimiser_adam = torch.optim.Adam(
        params=list(nn_model.parameters()),
        lr=config.adam_learning_rate,
        betas=(config.adam_beta1, config.adam_beta2),
    )
    optimiser_lbfgs = torch.optim.LBFGS(
        params=list(nn_model.parameters()),
        lr=config.learning_rate,
        tolerance_change=config.tolerance_change,
        tolerance_grad=config.tolerance_grad,
        line_search_fn="strong_wolfe" if config.line_search else None,
        history_size=config.history_size,
        max_iter=config.max_iterations,
    )
    return dict(adam=optimiser_adam, lbfgs=optimiser_lbfgs)


def setup_schedulers(nn_model, optimiser, config):
    # Only L-BFGS gets a learning-rate schedule (gamma=1.0, no decay); Adam
    # uses a constant adam_learning_rate.
    learning_rate_scheduler = torch.optim.lr_scheduler.ExponentialLR(
        optimizer=optimiser, gamma=1.0
    )

    loss_weight_scheduler = LossWeightScheduler(
        nn_model=nn_model,
        max_value=config.physics_regulariser_max,
        epochs_to_tenfold=config.physics_regulariser_epochs_to_tenfold,
        initial_value=config.physics_regulariser_initial,
    )

    return learning_rate_scheduler, loss_weight_scheduler


def setup_dataset(config, data_path):
    # Optional suffix for the dataset file names only, so a new dataset can sit next to
    # the original while generator_name stays the same.
    _suffix = getattr(config, "dataset_name_suffix", "") or ""
    dataset_name_training = f"train_{config.generator_name}{_suffix}"
    dataset_name_testing = f"test_{config.generator_name}{_suffix}"
    dataset_name_collocation = f"collocation_{config.generator_name}{_suffix}"
    # Optional: use a differently named collocation file, e.g. one drawn from the
    # training-data domain.
    collocation_name_override = getattr(config, "dataset_collocation_name", None)
    if collocation_name_override:
        dataset_name_collocation = collocation_name_override
        print(
            f"Using collocation dataset '{dataset_name_collocation}' (override).",
            flush=True,
        )
    dataset_full = TrajectoryDataset.from_dataset_name(
        dataset_name_training, data_path=data_path
    )

    # Datasets with a trajectory_id are split by trajectory, because rows of
    # one trajectory are strongly correlated. Other datasets are split by row.
    if dataset_full.trajectory_id is not None:
        dataset_training, dataset_validation = dataset_full.split_dataset_by_trajectory(
            dataset_size=config.dataset_size, seed=config.dataset_split_seed
        )
    else:
        dataset_training, dataset_validation = dataset_full.split_dataset_80_20(
            dataset_size=config.dataset_size, seed=config.dataset_split_seed
        )
    dataset_testing = TrajectoryDataset.from_dataset_name(
        dataset_name_testing, data_path=data_path
    )
    dataset_collocation_full = TrajectoryDataset.from_dataset_name(
        dataset_name_collocation, data_path=data_path
    )

    dataset_collocation = dataset_collocation_full.sample_dataset_size(
        dataset_size=config.dataset_collocation_size,
        seed=config.dataset_collocation_split_seed,
    )

    assert (
        dataset_full.component_model.generator_config
        == dataset_testing.component_model.generator_config
        == dataset_collocation.dataset.component_model.generator_config
    )

    component = dataset_full.component_model

    return (
        dataset_training,
        dataset_validation,
        dataset_testing,
        dataset_collocation,
        component,
    )
