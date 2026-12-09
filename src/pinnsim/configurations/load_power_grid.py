from pinnsim.configurations.component_registry import build_component_model
from pinnsim.configurations.load_component_parameters import load_component_parameters
from pinnsim.configurations.load_network_data import load_network_data
from pinnsim.power_system_models.load_model_static import (
    LoadModelConstantImpedance,
    LoadModelStatic,
)
from pinnsim.power_system_models.network_model import NetworkModel
from pinnsim.power_system_models.power_grid import PowerGrid


def load_grid_model(
    case,
    gfm_replacing=None,
    sm9_replacing=None,
    generator_ctrl_ids=None,
    load_model="static",
):
    """
    gfm_replacing: optional generator name (e.g. "ieee9_3") to build as a
    GFMModel instead of a GeneratorModel -- see load_component_parameters.
    sm9_replacing: same idea, for an SM9Model instead.
    generator_ctrl_ids: optional iterable of generator names (e.g.
    ["ieee9_2", "ieee9_3"]) to build as their "ctrl" variant instead -- see
    load_component_parameters's docstring.
    load_model: "static" (default, LoadModelStatic) or "constant_impedance"
    (LoadModelConstantImpedance, needed when the system frequency can
    change, e.g. in the all-SM9 network with governors).
    """
    load_classes = {
        "static": LoadModelStatic,
        "constant_impedance": LoadModelConstantImpedance,
    }
    assert load_model in load_classes, f"load_model must be one of {list(load_classes)}"
    components_parameters = load_component_parameters(
        case_name=case,
        gfm_replacing=gfm_replacing,
        sm9_replacing=sm9_replacing,
        generator_ctrl_ids=generator_ctrl_ids,
    )

    components = []
    component_bus_indices = []
    for component in components_parameters:
        if component["model"] == "StaticLoad":
            component_model = load_classes[load_model]()
        elif component["model"] == "Generator":
            component_model, _ = build_component_model(
                component_type="Generator", seed=component["name"]
            )
        elif component["model"] == "GFM":
            component_model, _ = build_component_model(
                component_type="GFM", seed=f"gfm_{component['name']}"
            )
        elif component["model"] == "SM9":
            component_model, _ = build_component_model(
                component_type="SM9", seed=f"sm9_{component['name']}"
            )
        else:
            raise Exception()
        components.append(component_model)
        component_bus_indices.append(component["bus_id"])

    network = NetworkModel(network_parameters=load_network_data(power_system_name=case))

    grid_model = PowerGrid(
        network=network,
        components=components,
        component_bus_indices=component_bus_indices,
    )
    return grid_model
