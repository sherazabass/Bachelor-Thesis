import numpy as np

from .load_network_data import import_matpower_acopf_case


def load_component_parameters(
    case_name,
    power_system_name=None,
    gfm_replacing=None,
    sm9_replacing=None,
    generator_ctrl_ids=None,
):
    """
    gfm_replacing: optional generator "name" (e.g. "ieee9_3") whose model
    entry should be built as "GFM" instead of "Generator" -- everything else
    about that component (bus, generator_id, name) stays the same, so the
    network topology and its position in the IEEE-9 case are unaffected.

    sm9_replacing: same idea, for the "SM9" (9th-order SM+AVR+Governor)
    diagnostic/thesis-candidate component instead.
    May also be a registered SM9 parameter-variant id, "<slot>_<variant>"
    (e.g. "ieee9_1_dpu_avrtuned", see load_sm9_data.py): the slot's
    component is then built from that variant's physics and carries its
    name, so SimulatorDistributed's generator_name check pairs a variant
    checkpoint with matching physics. (Overwriting generator_name on a
    default-physics grid instead -- as the dataset-alias sweep scripts do --
    is only valid for aliases with identical physics, which variants are not.)
    May also be a list/tuple of such ids, one per slot, to replace SEVERAL
    generators with SM9 at once -- e.g. the all-SM9 network,
    ["ieee9_1_sm9net", "ieee9_2_sm9net", "ieee9_3_sm9net"] (see
    load_sm9_data.py's per-slot tuned "_sm9net" parameter sets).

    At most one of gfm_replacing/sm9_replacing may be set at a time (this
    project has never needed two special replacements simultaneously;
    lifting that restriction would just mean allowing multiple checks
    below instead of asserting mutual exclusivity).

    generator_ctrl_ids: optional iterable of generator "name"s (e.g.
    ["ieee9_2", "ieee9_3"]) that should be built as their "ctrl" dataset/
    training variant instead (see load_generator_data.get_machine_data's
    docstring) -- the component stays "Generator"-type (physically
    identical machine parameters), only the built generator_id gets a
    "ctrl" suffix, so a checkpoint trained on e.g. "ieee9_2ctrl" can be
    loaded against a physically-matching component in
    SimulatorDistributed's generator_name assertion. Independent of
    gfm_replacing/sm9_replacing (a ctrl-suffixed name is simply never the
    same string as the un-suffixed one they match against).
    """
    _n_set = sum(x is not None for x in (gfm_replacing, sm9_replacing))
    assert _n_set <= 1, (
        "load_component_parameters: at most one of gfm_replacing/sm9_replacing "
        "may be set at a time."
    )
    if power_system_name is None:
        power_system_name = case_name
    buses_mat, generators_mat, _ = import_matpower_acopf_case(case_name=case_name)
    n_generators: int = len(generators_mat)

    loads = [
        dict({"bus_id": bus, "model": "StaticLoad"})
        for bus in np.where(buses_mat["Pd"].values > 0.0)[0]
    ]

    generator_ctrl_ids = set(generator_ctrl_ids or ())

    if sm9_replacing is None:
        sm9_ids = []
    elif isinstance(sm9_replacing, str):
        sm9_ids = [sm9_replacing]
    else:
        sm9_ids = list(sm9_replacing)

    def _sm9_id_for(name):
        matches = [i for i in sm9_ids if i == name or i.startswith(name + "_")]
        assert len(matches) <= 1, (
            f"more than one sm9_replacing id for slot {name}: {matches}"
        )
        return matches[0] if matches else None

    def _is_sm9_slot(name):
        return _sm9_id_for(name) is not None

    def _model_for(name):
        if name == gfm_replacing:
            return "GFM"
        if _is_sm9_slot(name):
            return "SM9"
        return "Generator"

    generators = []
    for ii in range(n_generators):
        base_name = f"{power_system_name}_{ii + 1}"
        if _is_sm9_slot(base_name):
            built_name = _sm9_id_for(base_name)
        elif base_name in generator_ctrl_ids:
            built_name = base_name + "ctrl"
        else:
            built_name = base_name
        generators.append(
            dict(
                {
                    "bus_id": generators_mat["bus"][ii] - 1,
                    "generator_id": generators_mat["bus"][ii],
                    "model": _model_for(base_name),
                    "name": built_name,
                }
            )
        )

    if gfm_replacing is not None:
        assert any(generator["model"] == "GFM" for generator in generators), (
            f"gfm_replacing='{gfm_replacing}' did not match any generator name "
            f"(expected one of {[g['name'] for g in generators]})."
        )
    if sm9_replacing is not None:
        assert any(generator["model"] == "SM9" for generator in generators), (
            f"sm9_replacing='{sm9_replacing}' did not match any generator name "
            f"(expected one of {[g['name'] for g in generators]})."
        )
        assert sum(generator["model"] == "SM9" for generator in generators) == len(
            sm9_ids
        ), f"sm9_replacing={sm9_replacing} did not match one generator slot per id."

    components_parameters = generators + loads

    return components_parameters
