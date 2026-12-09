import torch
import wandb

from .equilibrium_consistency import equilibrium_consistency_loss


def test_model(
    dataset,
    nn_model,
    loss_function,
    loss_function_physics=None,
    equilibrium_anchor_batch=None,
    loss_function_equilibrium=None,
):
    if loss_function_physics is None:
        loss_function_physics = loss_function
    # Same optional parameters as training_functions.train_epoch.
    if loss_function_equilibrium is None:
        loss_function_equilibrium = loss_function_physics
    nn_model.eval()

    with torch.no_grad():
        (
            time,
            state_initial,
            control_input,
            voltage_parametrisation,
            state_result,
        ) = dataset

        (
            state_prediction,
            d_dt_state_prediction,
            f_state_prediction,
        ) = nn_model.forward_lhs_rhs(
            time=time,
            state_initial=state_initial,
            control_input=control_input,
            voltage_parametrisation=voltage_parametrisation,
        )

        loss_testing_equilibrium = None
        if equilibrium_anchor_batch is not None:
            loss_testing_equilibrium = equilibrium_consistency_loss(
                nn_model=nn_model,
                loss_function=loss_function_equilibrium,
                anchor_batch=equilibrium_anchor_batch,
            )

    loss_testing = loss_function(inputs=state_prediction, targets=state_result)
    loss_testing_physics = loss_function_physics(
        inputs=d_dt_state_prediction, targets=f_state_prediction
    )

    # Metrics per state and per equation, because the total loss can hide a
    # poorly learned state.
    error_dict = log_state_metrics(
        prediction=state_prediction,
        target=state_result,
        state_names=nn_model.component.state_names,
    )
    error_dict.update(
        log_state_metrics(
            prediction=d_dt_state_prediction,
            target=f_state_prediction,
            state_names=nn_model.component.state_names,
            error_prefix="physics_residual_",
        )
    )
    error_dict["loss_testing"] = loss_testing
    error_dict["loss_testing_physics"] = loss_testing_physics
    if loss_testing_equilibrium is not None:
        error_dict["loss_testing_equilibrium_consistency"] = loss_testing_equilibrium
    wandb.log(error_dict, commit=True)
    pass


def log_state_metrics(prediction, target, state_names, error_prefix=""):
    """
    Mean and maximum absolute error and RMSE per state (or per equation for
    a physics residual), in each state's own physical units.
    """
    absolute_errors_mean, absolute_errors_max = compute_absolute_error_metrics(
        prediction, target
    )
    rmse_per_state = compute_rmse_per_state(prediction, target)
    error_dict = dict()
    for state_name, ae_mean, ae_max, rmse in zip(
        state_names, absolute_errors_mean, absolute_errors_max, rmse_per_state
    ):
        error_dict[f"mean_ae_{error_prefix}{state_name}"] = ae_mean
        error_dict[f"max_ae_{error_prefix}{state_name}"] = ae_max
        error_dict[f"rmse_{error_prefix}{state_name}"] = rmse

    return error_dict


# Old name of log_state_metrics, kept as an alias.
log_absolute_error_metrics = log_state_metrics


def compute_absolute_error_metrics(prediction, target):
    absolute_errors = torch.abs(target - prediction)
    absolute_errors_mean = torch.mean(absolute_errors, dim=0)
    absolute_errors_max = torch.amax(absolute_errors, dim=0)
    return absolute_errors_mean, absolute_errors_max


def compute_rmse_per_state(prediction, target):
    squared_errors = torch.square(target - prediction)
    return torch.sqrt(torch.mean(squared_errors, dim=0))
