import math
import os
import pathlib
import pickle
import shutil
import time as time_pkg
from types import SimpleNamespace

import torch

import wandb
from pinnsim import (
    LEARNING_DATA_PATH,
    NN_MODEL_DATA_PATH,
    learning_functions,
    wandb_entity,
    wandb_project,
)

# Default per-state loss weights for the GFM PINN. The integrator states are
# learned easily, while the electrical states, especially the terminal
# currents i_td and i_tq used by the network coupling, are harder. These
# weights give the harder states more emphasis. 1.0 means no extra weight.
_GFM_STATE_LOSS_WEIGHT = {
    "xi_d": 1.0,
    "xi_q": 1.0,
    "sigma_d": 1.0,
    "sigma_q": 1.0,
    "v_fd": 3.0,
    "v_fq": 3.0,
    "i_fd": 3.0,
    "i_fq": 3.0,
    "i_td": 4.0,
    "i_tq": 4.0,
    "gamma_q": 2.0,
    "delta_gfm": 3.0,
}


def _build_state_loss_weight(
    component_model, overrides=None, sm9_weights=None, explicit_weights=None
):
    """
    Return the per-state loss weights for the component, or None for no
    weighting.

    overrides: optional dict {state_name: weight} that replaces single
    entries of _GFM_STATE_LOSS_WEIGHT.
    """
    if getattr(component_model, "component_type", None) == "SM9" and sm9_weights:
        # Optional SM9 weights, e.g. {"delta": 5, "omega": 5}; other states keep
        # weight 1. The final PINNs weight delta and omega more, because small
        # errors in these states add up in the network simulation.
        unknown = [n for n in sm9_weights if n not in component_model.state_names]
        if unknown:
            raise ValueError(
                f"sm9_state_loss_weight has unknown state name(s) {unknown}."
            )
        return torch.tensor(
            [[float(sm9_weights.get(n, 1.0)) for n in component_model.state_names]],
            dtype=torch.get_default_dtype(),
        )
    if explicit_weights and getattr(component_model, "component_type", None) in (
        "GFM",
        "GFM_vi",
    ):
        # Optional explicit GFM weights, as for the SM9 above: other states keep
        # weight 1 (not the _GFM_STATE_LOSS_WEIGHT table).
        unknown = [n for n in explicit_weights if n not in component_model.state_names]
        if unknown:
            raise ValueError(
                f"gfm_state_loss_weight_explicit has unknown state name(s) {unknown}."
            )
        return torch.tensor(
            [
                [
                    float(explicit_weights.get(n, 1.0))
                    for n in component_model.state_names
                ]
            ],
            dtype=torch.get_default_dtype(),
        )
    if getattr(component_model, "component_type", None) != "GFM":
        return None
    missing = [
        n for n in component_model.state_names if n not in _GFM_STATE_LOSS_WEIGHT
    ]
    if missing:
        raise ValueError(
            f"_GFM_STATE_LOSS_WEIGHT is missing an entry for state(s) {missing} -- "
            f"update it to match GFMModel.state_names."
        )
    weights = dict(_GFM_STATE_LOSS_WEIGHT)
    if overrides:
        unknown = [n for n in overrides if n not in weights]
        if unknown:
            raise ValueError(
                f"gfm_state_loss_weight_override has unknown state name(s) {unknown} -- "
                f"must be a subset of {sorted(weights)}."
            )
        weights.update(overrides)
    return torch.tensor(
        [[weights[name] for name in component_model.state_names]],
        dtype=torch.get_default_dtype(),
    )


def _state_dict_cpu(nn_model):
    """
    Return a copy of the model weights on the CPU.

    Saving CPU tensors means a checkpoint can be loaded on any machine,
    even one without a GPU. The weights are cloned, because on the CPU
    .cpu() returns the same tensors, and later training would otherwise
    change the saved snapshot.
    """
    return {k: v.detach().clone().cpu() for k, v in nn_model.state_dict().items()}


def train(config=None):
    # Offline mode logs to local files only, so a lost internet connection
    # cannot stop the training. Upload the run later with
    # `wandb sync <run dir>`; the path is printed at the end.
    IS_OFFLINE = True
    # project and entity are set explicitly, so train() also works when it
    # is called directly instead of from a wandb sweep.
    wandb_init_kwargs = {
        "config": config,
        "project": wandb_project,
        "entity": wandb_entity,
    }
    if IS_OFFLINE:
        wandb_init_kwargs["mode"] = "offline"

    with wandb.init(**wandb_init_kwargs) as run:
        config = wandb.config

        torch.set_num_threads(config.threads)

        model_artifact = wandb.Artifact(f"model_{run.id}", type="model")
        model_save_path = str(pathlib.Path(run.dir) / "model.pth")

        # loss_validation_best/loss_training_best are set further down, once
        # `device` is known.
        best_epoch = 0
        training_time = 0.0

        (
            dataset_training,
            dataset_validation,
            dataset_testing,
            dataset_collocation,
            component_model,
        ) = learning_functions.setup_dataset(
            config=config, data_path=LEARNING_DATA_PATH
        )

        nn_model = learning_functions.setup_nn_model(
            config=config,
            power_system_model=component_model,
            training_dataset=dataset_training,
        )

        # Optional warm start: copy the weights from an earlier run, but keep
        # the normalisation of the new dataset. By default training starts
        # from scratch.
        warm_start_run_id = getattr(config, "warm_start_run_id", None)
        if warm_start_run_id:
            from pinnsim.post_processing.rebuild_nn_model import apply_warm_start

            n_warm_started = apply_warm_start(nn_model, warm_start_run_id)
            print(
                f"Warm-started {n_warm_started} weight tensors from run "
                f"'{warm_start_run_id}'.",
                flush=True,
            )

        # Optional GPU training (config.use_gpu, off by default). The model is
        # moved after it is built and before the optimiser is created, so the
        # optimiser works on the moved parameters.
        device = torch.device(
            "cuda"
            if getattr(config, "use_gpu", False) and torch.cuda.is_available()
            else "cpu"
        )
        print(f"Training device: {device}", flush=True)
        # Start at infinity so that a checkpoint is always saved. Created on
        # `device`, because they are compared with losses computed there.
        loss_validation_best = torch.tensor(float("inf"), device=device)
        loss_training_best = torch.tensor(float("inf"), device=device)
        # First epoch at which the physics weight has reached its maximum
        # (same ramp as LossWeightScheduler). Used for checkpoint selection
        # below.
        ramp_complete_epoch = int(
            math.ceil(
                config.physics_regulariser_epochs_to_tenfold
                * math.log10(
                    config.physics_regulariser_max / config.physics_regulariser_initial
                )
            )
        )
        print(
            f"Checkpoint selection starts at epoch {ramp_complete_epoch} "
            f"(physics regulariser reaches its maximum "
            f"{config.physics_regulariser_max:g} there).",
            flush=True,
        )
        nn_model = nn_model.to(device)
        # Training and validation share one underlying dataset, so moving it
        # once covers both. The test and collocation datasets are moved
        # separately.
        dataset_training.dataset.to(device)
        dataset_testing.to(device)
        dataset_collocation.dataset.to(device)

        optimisers = learning_functions.setup_optimiser(
            nn_model=nn_model, config=config
        )

        (
            learning_rate_scheduler,
            loss_weight_scheduler,
        ) = learning_functions.setup_schedulers(
            nn_model=nn_model, optimiser=optimisers["lbfgs"], config=config
        )

        state_loss_weight = _build_state_loss_weight(
            component_model,
            overrides=getattr(config, "gfm_state_loss_weight_override", None),
            sm9_weights=getattr(config, "sm9_state_loss_weight", None),
            explicit_weights=getattr(config, "gfm_state_loss_weight_explicit", None),
        )
        loss_function = learning_functions.LossNormedState(
            component_model=component_model,
            state_weight=state_loss_weight,
        ).to(device)
        # Physics loss with its own residual scale, if the component has one;
        # otherwise the data loss function is reused. It uses the same
        # per-state weights as the data loss.
        loss_function_physics = learning_functions.LossNormedState(
            scale_to_norm=getattr(
                component_model, "scale_to_norm_residual", component_model.scale_to_norm
            ),
            state_weight=state_loss_weight,
        ).to(device)

        # Print progress regularly, so it is visible that training is still
        # running.
        print(
            f"Starting training: {config.epochs} epochs total "
            f"({config.adam_epochs} Adam warmup + "
            f"{config.epochs - config.adam_epochs} L-BFGS refinement).",
            flush=True,
        )
        progress_print_every = max(1, config.epochs // 100)
        time_run_start = time_pkg.time()

        # Optional rejection of bad L-BFGS steps (reject_bad_steps_multiplier).
        # L-BFGS occasionally takes a step that ruins the model even though
        # the gradient looks normal. If the loss becomes non-finite or grows
        # by more than this factor in one step, the parameters are restored
        # and L-BFGS is restarted with an empty history.
        reject_multiplier = getattr(config, "reject_bad_steps_multiplier", None)
        loss_training_prev = None
        n_rejected_steps = 0

        while nn_model.epochs_total < config.epochs:
            # Adam for the first adam_epochs, then L-BFGS for refinement.
            # With adam_epochs=0 only L-BFGS is used.
            in_adam_stage = nn_model.epochs_total < config.adam_epochs
            optimiser = optimisers["adam"] if in_adam_stage else optimisers["lbfgs"]

            if reject_multiplier is not None:
                params_before_step = [p.detach().clone() for p in nn_model.parameters()]

            time_epoch_train_start = time_pkg.time()
            loss, loss_training = learning_functions.train_epoch(
                dataset=dataset_training[:],
                dataset_collocation=dataset_collocation[:],
                nn_model=nn_model,
                loss_function=loss_function,
                loss_function_physics=loss_function_physics,
                optimiser=optimiser,
                grad_clip_norm=getattr(config, "grad_clip_norm", None),
            )
            training_time += time_pkg.time() - time_epoch_train_start

            if reject_multiplier is not None:
                is_bad_step = not torch.isfinite(loss_training) or (
                    loss_training_prev is not None
                    and loss_training > reject_multiplier * loss_training_prev
                )
                if is_bad_step:
                    n_rejected_steps += 1
                    with torch.no_grad():
                        for p, p_before in zip(
                            nn_model.parameters(), params_before_step
                        ):
                            p.copy_(p_before)
                    if not in_adam_stage:
                        optimisers["lbfgs"] = learning_functions.setup_optimiser(
                            nn_model=nn_model, config=config
                        )["lbfgs"]
                        learning_rate_scheduler, _ = (
                            learning_functions.setup_schedulers(
                                nn_model=nn_model,
                                optimiser=optimisers["lbfgs"],
                                config=config,
                            )
                        )
                    print(
                        f"  epoch {nn_model.epochs_total}: REJECTED bad step "
                        f"(loss_training={loss_training.item():.4g}, "
                        f"prev={loss_training_prev.item() if loss_training_prev is not None else float('nan'):.4g}) "
                        f"-- rolled back, optimiser reset. Total rejections so far: {n_rejected_steps}",
                        flush=True,
                    )
                    nn_model.epochs_total += 1
                    continue
                loss_training_prev = loss_training.detach()

            loss_validation = learning_functions.evaluate_model(
                dataset=dataset_validation[:],
                nn_model=nn_model,
                loss_function=loss_function,
                loss_function_physics=loss_function_physics,
            )

            # Only epochs after the physics weight has reached its maximum
            # can be selected as the best checkpoint. Earlier epochs solve an
            # easier problem with little physics weight, so their data loss
            # looks better without the model being better. Without a ramp,
            # every epoch can be selected.
            if nn_model.epochs_total >= ramp_complete_epoch and (
                loss_validation < loss_validation_best
            ):
                best_epoch = nn_model.epochs_total
                loss_validation_best = loss_validation.detach()
                loss_training_best = loss_training.detach()
                torch.save(_state_dict_cpu(nn_model), model_save_path)

            # The learning-rate schedule only applies to the L-BFGS stage.
            if not in_adam_stage:
                learning_rate_scheduler.step()
            loss_weight_scheduler()

            wandb.log(
                {
                    "epoch": nn_model.epochs_total,
                    "physics_regulariser": nn_model.physics_regulariser.detach(),
                    "optimiser_is_lbfgs": 0 if in_adam_stage else 1,
                },
                commit=True,
            )
            nn_model.epochs_total += 1

            if (
                nn_model.epochs_total % progress_print_every == 0
                or nn_model.epochs_total == config.epochs
            ):
                elapsed = time_pkg.time() - time_run_start
                stage = "adam" if in_adam_stage else "lbfgs"
                print(
                    f"  epoch {nn_model.epochs_total}/{config.epochs} "
                    f"[{stage}]  loss_train={loss_training.item():.4g}  "
                    f"loss_val={loss_validation.item():.4g}  "
                    f"best_val={loss_validation_best.item():.4g}@{best_epoch}  "
                    f"elapsed={elapsed:.0f}s",
                    flush=True,
                )

        nn_model.load_state_dict(torch.load(model_save_path))
        wandb.log(
            {
                "best_epoch": best_epoch,
                "loss_validation_best": loss_validation_best,
                "loss_training_best": loss_training_best,
                "training_time": training_time,
            },
            commit=True,
        )
        nn_model.eval()
        learning_functions.test_model(
            dataset=dataset_testing[:],
            nn_model=nn_model,
            loss_function=loss_function,
            loss_function_physics=loss_function_physics,
        )

        torch.save(_state_dict_cpu(nn_model), model_save_path)
        model_artifact.add_file(model_save_path)
        run.log_artifact(model_artifact)

        if IS_OFFLINE:
            # Save config_<run_id>.pkl and nn_state_dict_<run_id>.pkl locally,
            # so load_model_from_local_files(run_id) works right away, without
            # downloading the run from wandb.
            NN_MODEL_DATA_PATH.mkdir(parents=True, exist_ok=True)
            config_namespace = SimpleNamespace(**dict(config))
            with open(NN_MODEL_DATA_PATH / f"config_{run.id}.pkl", "wb") as f:
                pickle.dump(config_namespace, f)
            torch.save(
                _state_dict_cpu(nn_model),
                NN_MODEL_DATA_PATH / f"nn_state_dict_{run.id}.pkl",
            )
            print(f"Run id for PINNSim / load_model_from_local_files: {run.id}")

        run.finish()

        # clean the directory
    logs_directory = pathlib.Path(run.dir).parent
    if IS_OFFLINE:
        # An offline run exists only in this local folder until it is
        # uploaded with `wandb sync`, so the folder is kept.
        print(
            "Offline run finished. To upload it to wandb once you have a "
            f"stable connection, run:\n    wandb sync {logs_directory}\n"
            "(Do not delete this directory until that sync succeeds.)"
        )
    else:
        shutil.rmtree(logs_directory / "files")
        shutil.rmtree(logs_directory / "tmp")
        os.unlink(logs_directory / f"run-{run.id}.wandb")
        os.unlink(logs_directory / "logs" / "debug.log")
        os.unlink(logs_directory / "logs" / "debug-internal.log")
    return run
