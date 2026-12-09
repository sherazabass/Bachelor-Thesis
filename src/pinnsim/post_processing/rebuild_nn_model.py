import pathlib
import pickle
from types import SimpleNamespace

import torch
from pinnsim import DATA_PATH, NN_MODEL_DATA_PATH, wandb_entity, wandb_project
from pinnsim.configurations.component_registry import build_component_model
from pinnsim.learning_functions.setup_functions import setup_nn_model

import wandb


def _build_component(config):
    # "component_type" defaults to "Generator" for backward compatibility with
    # configs logged before GFM support was added (they don't carry this field).
    component_type = getattr(config, "component_type", "Generator")
    component_model, _ = build_component_model(
        component_type=component_type, seed=config.generator_name
    )
    return component_model


def rebuild_trained_nn_model(run_id):
    api = wandb.Api()
    run = api.run(f"{wandb_entity}/{wandb_project}/{run_id}")
    config_dict = run.config

    config = SimpleNamespace(**config_dict)

    artifact = api.artifact(f"{wandb_entity}/{wandb_project}/model_{run_id}:latest")
    try:
        artifact.manifest.entries["model.pth"]
    except KeyError:
        artifact.manifest.entries["model.pth"] = artifact.manifest.entries.pop(
            "files\\model.pth"
        )
        artifact.manifest.entries["model.pth"].path = "model.pth"

    artifact_dir = pathlib.Path(artifact.download(root=DATA_PATH / "wandb_artifacts"))

    component_model = _build_component(config)
    nn_model = setup_nn_model(config=config, power_system_model=component_model)

    nn_model.load_state_dict(torch.load(artifact_dir / "model.pth"))
    nn_model.eval()

    return nn_model, config


def save_model_and_config_locally(run_id):
    model, config = rebuild_trained_nn_model(run_id=run_id)

    config_file_path = NN_MODEL_DATA_PATH / f"config_{run_id}.pkl"
    with open(config_file_path, "wb") as file_path:
        pickle.dump(config, file_path)

    nn_state_dict_path = NN_MODEL_DATA_PATH / f"nn_state_dict_{run_id}.pkl"
    torch.save(model.state_dict(), nn_state_dict_path)

    print(f"Saved config and nn_state_dict for run {run_id}!")
    pass


_WARM_START_KEY_PREFIXES = (
    "NN.dense_layers.dense_",
    "NN.dense_layers.output_layer.",
)


def apply_warm_start(nn_model, run_id):
    """
    Copies only the actual learned weight/bias tensors (the dense hidden
    layers + output layer) from a previously-trained checkpoint into a
    freshly-constructed nn_model, leaving everything else (state_mean/std,
    input_standardisation, output_scaling, and the component's physical
    parameters) exactly as `nn_model` already has it.

    This split matters: state_mean/std and the input/output standardisation
    layers are DATA-DERIVED (computed from whichever dataset nn_model.
    adjust_to_dataset() was called on) -- copying the old run's versions of
    those over would silently reintroduce the old, narrower dataset's
    normalisation, undermining the point of retraining on new data. Call
    this AFTER setup_nn_model()/adjust_to_dataset() has already set up
    nn_model's own (new-dataset) normalisation, and before nn_model.to(device)
    if training on GPU.

    Requires the source run's architecture (hidden_layer_size, n_hidden_layers,
    and the NN's input/output width -- i.e. which states/control inputs/
    voltage parameters feed it) to match nn_model's exactly; raises a plain
    KeyError/RuntimeError from load_state_dict if the shapes don't line up,
    rather than silently reshaping or skipping mismatched tensors.

    Returns the number of tensors copied (for a sanity-check print at the
    call site).
    """
    source_model, _ = load_model_from_local_files(run_id=run_id)
    source_state_dict = source_model.state_dict()

    weight_keys = {
        k: v
        for k, v in source_state_dict.items()
        if k.startswith(_WARM_START_KEY_PREFIXES)
    }
    if not weight_keys:
        raise ValueError(
            f"No warm-startable weight keys found in run '{run_id}' -- "
            f"expected keys starting with {_WARM_START_KEY_PREFIXES}, got "
            f"{sorted(source_state_dict.keys())}."
        )

    missing, unexpected = nn_model.load_state_dict(weight_keys, strict=False)
    unexpected_real = [k for k in unexpected if k in weight_keys]
    if unexpected_real:
        raise RuntimeError(
            f"Warm-start from '{run_id}' had unexpected keys nn_model doesn't "
            f"have: {unexpected_real} -- architecture mismatch (hidden_layer_size "
            f"/ n_hidden_layers / NN input-output width)."
        )
    still_missing_weights = [
        k for k in missing if k.startswith(_WARM_START_KEY_PREFIXES)
    ]
    if still_missing_weights:
        raise RuntimeError(
            f"Warm-start from '{run_id}' didn't cover nn_model's own weight "
            f"keys {still_missing_weights} -- architecture mismatch."
        )
    return len(weight_keys)


def load_model_from_local_files(run_id):
    config_file_path = NN_MODEL_DATA_PATH / f"config_{run_id}.pkl"

    try:
        with open(config_file_path, "rb") as file_path:
            config = pickle.load(file_path)
    except FileNotFoundError:
        save_model_and_config_locally(run_id=run_id)
        with open(config_file_path, "rb") as file_path:
            config = pickle.load(file_path)

    nn_state_dict_path = NN_MODEL_DATA_PATH / f"nn_state_dict_{run_id}.pkl"
    component_model = _build_component(config)

    nn_model = setup_nn_model(config=config, power_system_model=component_model)

    nn_model.load_state_dict(torch.load(nn_state_dict_path))
    nn_model.eval()

    return nn_model, config
