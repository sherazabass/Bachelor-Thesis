"""
Dataset-generation settings for the SM9 PINN, following the structure of
the classical generator recipe: perturbations around one equilibrium per
generator.

All 9 states are perturbed, not only delta and omega, because every state
is dynamic in this model.
"""

import torch

# Per-state perturbation half-widths, order matches SM9Model.state_names:
# ["delta","omega","E_q_prime","E_d_prime","Efd","Rf","VR","PM","PSV"].
# Chosen roughly to cover the size of a real disturbance.
PERTURBATION_HALF_WIDTHS = torch.tensor([[1.5, 0.3, 0.3, 0.3, 0.5, 0.3, 1.0, 0.3, 0.3]])

VOLTAGE_PARAMETRISATION_LOW = torch.tensor([[-torch.pi, -0.1, -0.3, -0.4, -0.8, -0.5]])
VOLTAGE_PARAMETRISATION_HIGH = torch.tensor([[torch.pi, 0.35, 0.3, 0.4, 0.8, 0.5]])

# Range of set points [P, Q, theta, V] around each generator's base-case
# operating point, used to draw nearby equilibria (see
# equilibrium_consistency.py and the near-equilibrium tier). Kept small, so
# the points stay close to equilibrium while the control inputs still vary.
EQUILIBRIUM_ANCHOR_HALF_WIDTHS = {
    "ieee9_1": torch.tensor([0.03, 0.03, 0.016, 0.006]),
}
# Names of earlier single-generator experiments (see load_sm9_data.py).
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_boxonly"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_selfdist_only"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_task7b_only"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_task7b_diverse"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_selfdist_diverse"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_boxtraj"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_boxtraj5k"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_boxtrajnarrow"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_thevenin_mixed"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_coupled_diverse"] = (
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1"]
)
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_dpu"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_dpu_avrtuned"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
# All-SM9 network slots: same widths as ieee9_1 (only read by the near-
# equilibrium tier, which the sm9net scenario recipe does not use).
for _slot in ["ieee9_1", "ieee9_2", "ieee9_3"]:
    EQUILIBRIUM_ANCHOR_HALF_WIDTHS[f"{_slot}_sm9net"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
        "ieee9_1"
    ]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_mixnet"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_1_sgs"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]
EQUILIBRIUM_ANCHOR_HALF_WIDTHS["ieee9_3_sgs"] = EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
    "ieee9_1"
]


# Near-equilibrium tier: fraction of train/test rows with small
# disturbances around nearby operating points (see
# dataset_generation_sm9.sample_near_equilibrium_tier). Not used for
# collocation points.
NEAR_EQUILIBRIUM_FRACTION = 0.25
NEAR_EQUILIBRIUM_SCALE_MIN = (
    1.0e-3  # smallest disturbance: 0.1% of the normal half-widths
)
NEAR_EQUILIBRIUM_SCALE_MAX = (
    0.1  # largest disturbance in this tier: 10% of the normal half-widths
)


def define_sm9_dataset_config(dataset_type, generator_id="ieee9_1", seed=0):
    # Smaller than the paper's sizes, because simulate_dataset solves the
    # ODE once per row and is slow.
    if dataset_type == "train":
        n_operating_points = 400
        simulate_dataset = True
    elif dataset_type == "test":
        n_operating_points = 100
        simulate_dataset = True
    elif dataset_type == "collocation":
        n_operating_points = 3000
        simulate_dataset = False
    else:
        raise Exception(f"Unknown dataset_type '{dataset_type}'.")

    config = dict(
        {
            "name": f"{dataset_type}_sm9_{generator_id}",
            "dataset_type": dataset_type,
            "generator_id": generator_id,
            "n_operating_points": n_operating_points,
            "simulate_dataset": simulate_dataset,
            "sampling_seed": seed,
            "perturbation_half_widths": PERTURBATION_HALF_WIDTHS,
            "time_min": 0.0001,
            "time_max": 1.0,
            "time_sampling": "linear",
            "voltage_parametrisation_low": VOLTAGE_PARAMETRISATION_LOW,
            "voltage_parametrisation_high": VOLTAGE_PARAMETRISATION_HIGH,
            "near_equilibrium_fraction": (
                NEAR_EQUILIBRIUM_FRACTION if dataset_type in ("train", "test") else 0.0
            ),
            "near_equilibrium_set_point_half_widths": EQUILIBRIUM_ANCHOR_HALF_WIDTHS[
                generator_id
            ],
            "near_equilibrium_scale_min": NEAR_EQUILIBRIUM_SCALE_MIN,
            "near_equilibrium_scale_max": NEAR_EQUILIBRIUM_SCALE_MAX,
        }
    )
    return config
