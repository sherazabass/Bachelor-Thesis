"""
Builds component models by type, so new component types work in dataset
generation, dataset loading and model rebuilding.

build_component_model starts from a name and creates the config;
build_component_model_from_config uses an existing config, for example
from a saved dataset or a trained model.
"""

from pinnsim.configurations.load_generator_data import get_machine_data
from pinnsim.configurations.load_gfm_data import get_gfm_data
from pinnsim.configurations.load_sm9_data import get_sm9_data
from pinnsim.power_system_models.generator_model import GeneratorModel
from pinnsim.power_system_models.gfm_model import GFMModel
from pinnsim.power_system_models.gfm_model_reduced import GFMModelReduced
from pinnsim.power_system_models.gfm_model_virtual_impedance import (
    GFMModelVirtualImpedance,
)
from pinnsim.power_system_models.sm9_model import SM9Model

# "GFM_reduced": 4-state reduced GFM (gfm_model_reduced.py), same parameters
# as GFM.
# "GFM_vi": GFM with virtual-impedance current limiting
# (gfm_model_virtual_impedance.py), which makes the converter stable for
# realistic disturbances. Same 12 states and parameters as GFM.
_CONFIG_LOADERS = {
    "Generator": get_machine_data,
    "GFM": get_gfm_data,
    "GFM_reduced": get_gfm_data,
    "GFM_vi": get_gfm_data,
    "SM9": get_sm9_data,
}

_MODEL_CLASSES = {
    "Generator": GeneratorModel,
    "GFM": GFMModel,
    "GFM_reduced": GFMModelReduced,
    "GFM_vi": GFMModelVirtualImpedance,
    "SM9": SM9Model,
}

_CONFIG_KWARG_NAME = {
    "Generator": "generator_config",
    "GFM": "gfm_config",
    "GFM_reduced": "gfm_config",
    "GFM_vi": "gfm_config",
    "SM9": "sm9_config",
}


def build_component_model(component_type, seed):
    if component_type not in _MODEL_CLASSES:
        raise Exception(
            f"Unknown component_type '{component_type}'. "
            f"Available: {list(_MODEL_CLASSES.keys())}"
        )
    config = _CONFIG_LOADERS[component_type](seed=seed)
    model = build_component_model_from_config(component_type, config)
    return model, config


def build_component_model_from_config(component_type, config):
    if component_type not in _MODEL_CLASSES:
        raise Exception(
            f"Unknown component_type '{component_type}'. "
            f"Available: {list(_MODEL_CLASSES.keys())}"
        )
    model_class = _MODEL_CLASSES[component_type]
    kwarg_name = _CONFIG_KWARG_NAME[component_type]
    model = model_class(**{kwarg_name: config})
    return model
