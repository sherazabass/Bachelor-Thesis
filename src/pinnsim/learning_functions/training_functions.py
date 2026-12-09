import torch
import wandb

from .equilibrium_consistency import equilibrium_consistency_loss
from .rollout_consistency import rollout_consistency_loss
from .testing_functions import log_state_metrics


def train_epoch(
    dataset,
    dataset_collocation,
    nn_model,
    loss_function,
    optimiser,
    loss_function_physics=None,
    equilibrium_anchor_batch=None,
    loss_function_equilibrium=None,
    rollout_chains=None,
    loss_function_rollout=None,
    rollout_n_hops=None,
    row_weight=None,
    grad_clip_norm=None,
):
    # loss_function_physics: loss for the physics term with its own residual
    # scale. Defaults to loss_function.
    if loss_function_physics is None:
        loss_function_physics = loss_function
    # equilibrium_anchor_batch/loss_function_equilibrium: optional penalty
    # that keeps the derivatives at zero at equilibrium points (see
    # equilibrium_consistency.py). None by default.
    if loss_function_equilibrium is None:
        loss_function_equilibrium = loss_function_physics
    # rollout_chains/loss_function_rollout: optional penalty on chained
    # predictions over several steps (see rollout_consistency.py). None by
    # default. rollout_n_hops limits the number of chained steps (None: all).
    # It compares state values, so it uses the state-scaled loss_function.
    if loss_function_rollout is None:
        loss_function_rollout = loss_function
    # row_weight: optional (N, 1) weight per row, for the data loss only.
    nn_model.train()
    time, state_initial, control_input, voltage_parametrisation, state_result = dataset
    (
        time_c,
        state_initial_c,
        control_input_c,
        voltage_parametrisation_c,
        _,
    ) = dataset_collocation
    loss_multiplier = torch.tensor(nn_model.epochs_total + 1, device=time.device)

    def closure():
        optimiser.zero_grad()

        state_prediction = nn_model.forward(
            time=time,
            state_initial=state_initial,
            control_input=control_input,
            voltage_parametrisation=voltage_parametrisation,
        )

        loss_prediction = loss_function(
            inputs=state_prediction, targets=state_result, row_weight=row_weight
        )

        if nn_model.physics_regulariser > 0.0:
            _, d_dt_state_prediction_c, f_state_prediction_c = nn_model.forward_lhs_rhs(
                time=time_c,
                state_initial=state_initial_c,
                control_input=control_input_c,
                voltage_parametrisation=voltage_parametrisation_c,
            )

            loss_physics = loss_function_physics(
                inputs=d_dt_state_prediction_c, targets=f_state_prediction_c
            )
        else:
            loss_physics = torch.tensor(0.0, device=loss_prediction.device)

        loss = loss_prediction + nn_model.physics_regulariser * loss_physics

        if (
            equilibrium_anchor_batch is not None
            and nn_model.equilibrium_regulariser > 0.0
        ):
            loss_equilibrium = equilibrium_consistency_loss(
                nn_model=nn_model,
                loss_function=loss_function_equilibrium,
                anchor_batch=equilibrium_anchor_batch,
            )
            loss = loss + nn_model.equilibrium_regulariser * loss_equilibrium

        if rollout_chains is not None and nn_model.rollout_regulariser > 0.0:
            loss_rollout = rollout_consistency_loss(
                nn_model=nn_model,
                loss_function=loss_function_rollout,
                rollout_chains=rollout_chains,
                n_hops=rollout_n_hops,
            )
            loss = loss + nn_model.rollout_regulariser * loss_rollout

        loss = loss * loss_multiplier
        loss.backward()

        # grad_clip_norm (optional): limits the gradient norm. It only acts
        # on unusually large gradients; normal steps are unchanged.
        if grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(
                nn_model.parameters(), max_norm=grad_clip_norm
            )

        return loss

    optimiser.step(closure)
    state_prediction = nn_model.forward(
        time=time,
        state_initial=state_initial,
        control_input=control_input,
        voltage_parametrisation=voltage_parametrisation,
    )
    loss_prediction = loss_function(
        inputs=state_prediction, targets=state_result, row_weight=row_weight
    )
    loss = closure()
    wandb.log(
        {
            "loss_prediction": loss_prediction,
            "loss_total": loss / loss_multiplier,
            "epoch": nn_model.epochs_total,
        },
        commit=False,
    )

    return loss / loss_multiplier, loss_prediction


def evaluate_model(
    dataset,
    nn_model,
    loss_function,
    loss_function_physics=None,
    equilibrium_anchor_batch=None,
    loss_function_equilibrium=None,
    row_weight=None,
):
    if loss_function_physics is None:
        loss_function_physics = loss_function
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

        loss_equilibrium = None
        if equilibrium_anchor_batch is not None:
            loss_equilibrium = equilibrium_consistency_loss(
                nn_model=nn_model,
                loss_function=loss_function_equilibrium,
                anchor_batch=equilibrium_anchor_batch,
            )

    loss_prediction = loss_function(
        inputs=state_prediction, targets=state_result, row_weight=row_weight
    )
    loss_physics = loss_function_physics(
        inputs=d_dt_state_prediction, targets=f_state_prediction
    )

    log_dict = {
        "epoch": nn_model.epochs_total,
        "loss_validation": loss_prediction,
        "loss_validation_physics": loss_physics,
    }
    if loss_equilibrium is not None:
        log_dict["loss_validation_equilibrium_consistency"] = loss_equilibrium
    # Per-state validation RMSE and per-equation physics residual RMSE each
    # epoch, so poorly learned states are visible during training.
    log_dict.update(
        log_state_metrics(
            prediction=state_prediction,
            target=state_result,
            state_names=nn_model.component.state_names,
            error_prefix="val_",
        )
    )
    log_dict.update(
        log_state_metrics(
            prediction=d_dt_state_prediction,
            target=f_state_prediction,
            state_names=nn_model.component.state_names,
            error_prefix="val_physics_residual_",
        )
    )
    wandb.log(log_dict, commit=False)

    return loss_prediction
