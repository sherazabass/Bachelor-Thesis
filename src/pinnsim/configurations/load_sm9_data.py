"""
Physical parameters for the 9th-order SM+AVR+Governor component.

Machine parameters (H, D, Rs, Xd, Xd_prime, Xq, Xq_prime, Td0_prime,
Tq0_prime) are per generator and come from the standard WSCC 9-bus dataset
(Sauer & Pai; cross-checked with the PETSc 9-bus stability example,
https://petsc.org/main/src/ts/tutorials/power_grid/stability_9bus/ex9bus.c.html).
The generic machine of the toolbox paper does not fit this network.

Default AVR and governor parameters come from Karampinis et al.
(arXiv:2502.06412), Section IV-A. The final networks use their own tuned
values (see "_sm9net" below).

Re and Xep are set to 0, because the WSCC machine reactances already relate
the internal voltage directly to the network bus voltage.
"""

# Machine parameters per generator, WSCC 9-bus data on a 100 MVA base. The
# dataset does not define D, so it follows load_generator_data.py.
_WSCC9_MACHINE_PARAMETERS = {
    "ieee9_1": dict(
        H=23.64,
        D=2.364,
        Rs=0.0,
        Xd=0.146,
        Xd_prime=0.0608,
        Xq=0.436,
        Xq_prime=0.0969,
        Td0_prime=8.96,
        Tq0_prime=0.31,
    ),
    "ieee9_2": dict(
        H=6.4,
        D=1.28,
        Rs=0.0,
        Xd=0.8958,
        Xd_prime=0.1198,
        Xq=0.8645,
        Xq_prime=0.1969,
        Td0_prime=6.0,
        Tq0_prime=0.535,
    ),
    "ieee9_3": dict(
        H=3.01,
        D=0.903,
        Rs=0.0,
        Xd=1.3125,
        Xd_prime=0.1813,
        Xq=1.2578,
        Xq_prime=0.25,
        Td0_prime=5.89,
        Tq0_prime=0.6,
    ),
}

# Names of earlier single-generator experiments. They use the same Gen1
# machine with a different training dataset. They are kept so that those
# checkpoints can still be loaded by name.
_WSCC9_MACHINE_PARAMETERS["ieee9_1_boxonly"] = _WSCC9_MACHINE_PARAMETERS["ieee9_1"]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_selfdist_only"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_task7b_only"] = _WSCC9_MACHINE_PARAMETERS["ieee9_1"]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_task7b_diverse"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_selfdist_diverse"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_boxtraj"] = _WSCC9_MACHINE_PARAMETERS["ieee9_1"]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_boxtraj5k"] = _WSCC9_MACHINE_PARAMETERS["ieee9_1"]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_boxtrajnarrow"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_thevenin_mixed"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]
_WSCC9_MACHINE_PARAMETERS["ieee9_1_coupled_diverse"] = _WSCC9_MACHINE_PARAMETERS[
    "ieee9_1"
]

_AVR_GOVERNOR_PARAMETERS = dict(
    Re=0.0,
    Xep=0.0,
    KA=20.0,
    TA=0.2,
    KF=0.063,
    TF=0.35,
    KE=1.0,
    TE=0.314,
    VR_min=0.8,
    VR_max=8.0,
    TCH=0.4,
    TSV=0.2,
    RD=0.05,
    PSV_max=1.0,
    Omega_B=314.159,
)

# Variants. The names above stay unchanged, so older checkpoints still load.
#
# "_dpu": damping D in the units of SM9's omega. SM9's omega is in rad/s,
# while the D values above were made for a per-unit speed, so D is divided
# by Omega_B. Without this the damping is far too large.
#
# "_dpu_avrtuned": "_dpu" with a retuned exciter (KA, TA, KF, TF).
_TUNED_AVR_PARAMETERS = dict(KA=50.0, TA=0.05, KF=0.05, TF=1.0)
_AVR_OVERRIDES = {}
for _slot in ["ieee9_1", "ieee9_2", "ieee9_3"]:
    _dpu_machine = dict(_WSCC9_MACHINE_PARAMETERS[_slot])
    _dpu_machine["D"] = _dpu_machine["D"] / _AVR_GOVERNOR_PARAMETERS["Omega_B"]
    _WSCC9_MACHINE_PARAMETERS[f"{_slot}_dpu"] = _dpu_machine
    _WSCC9_MACHINE_PARAMETERS[f"{_slot}_dpu_avrtuned"] = _dpu_machine
    _AVR_OVERRIDES[f"{_slot}_dpu_avrtuned"] = _TUNED_AVR_PARAMETERS

# "_sm9net": the all-SM9 network used in the thesis. Build it with
# load_equilibrium_case(case="ieee9", sm9_replacing=["ieee9_1_sm9net",
# "ieee9_2_sm9net", "ieee9_3_sm9net"]).
# Each generator uses D in rad/s units (as "_dpu"), the Xq' stator
# (stator_uses_xq_prime) and its own governor settings, chosen to damp the
# network as well as possible. All three share one AVR setting, a
# compromise between voltage control and behaviour after large faults.
# The droop RD is given on each machine's own rating and converted to the
# 100 MVA system base.
_SM9NET_DROOP_MACHINE_BASE = 0.08
_SM9NET_MBASE_MVA = {"ieee9_1": 247.5, "ieee9_2": 192.0, "ieee9_3": 128.0}
_SM9NET_AVR = dict(KA=50.0, TA=0.05, KF=0.063, TF=0.35)
_SM9NET_AVR_GOVERNOR = {
    "ieee9_1": dict(_SM9NET_AVR, TSV=0.05, TCH=0.32),
    "ieee9_2": dict(_SM9NET_AVR, TSV=0.3, TCH=0.5),
    "ieee9_3": dict(_SM9NET_AVR, TSV=0.3, TCH=0.5),
}
for _slot, _mbase in _SM9NET_MBASE_MVA.items():
    _SM9NET_AVR_GOVERNOR[_slot]["RD"] = _SM9NET_DROOP_MACHINE_BASE * 100.0 / _mbase
# Loss normalisation computed from the training data of each generator:
# the state scale is the standard deviation of the state change x(t) - x0,
# and the residual scale is the standard deviation of dx/dt. This balances
# the states in the loss. Order:
# [delta, omega, E_q_prime, E_d_prime, Efd, Rf, VR, PM, PSV].
_SM9NET_NORM_TO_SCALE = {
    "ieee9_1": dict(
        norm_to_scale_states=[
            0.383144,
            0.515604,
            0.00477405,
            0.0550728,
            0.129921,
            0.00909456,
            0.26559,
            0.123621,
            0.197225,
        ],
        norm_to_scale_residual=[
            0.855635,
            3.85426,
            0.0126856,
            0.578065,
            0.647578,
            0.0420801,
            11.0548,
            0.492091,
            2.12243,
        ],
    ),
    "ieee9_2": dict(
        norm_to_scale_states=[
            0.412271,
            0.88838,
            0.0153499,
            0.0541645,
            0.129543,
            0.00571196,
            0.297576,
            0.154991,
            0.196353,
        ],
        norm_to_scale_residual=[
            1.12369,
            14.1661,
            0.0759868,
            0.397376,
            0.84611,
            0.0448395,
            13.9409,
            0.493962,
            0.639225,
        ],
    ),
    "ieee9_3": dict(
        norm_to_scale_states=[
            0.498592,
            1.42276,
            0.0178707,
            0.0649429,
            0.135654,
            0.0062558,
            0.308768,
            0.11658,
            0.144988,
        ],
        norm_to_scale_residual=[
            1.58266,
            26.9662,
            0.100323,
            0.488658,
            0.871869,
            0.0464587,
            14.3398,
            0.367764,
            0.483991,
        ],
    ),
}
for _slot in ["ieee9_1", "ieee9_2", "ieee9_3"]:
    _WSCC9_MACHINE_PARAMETERS[f"{_slot}_sm9net"] = _WSCC9_MACHINE_PARAMETERS[
        f"{_slot}_dpu"
    ]
    _AVR_OVERRIDES[f"{_slot}_sm9net"] = dict(
        _SM9NET_AVR_GOVERNOR[_slot],
        stator_uses_xq_prime=True,
        **_SM9NET_NORM_TO_SCALE[_slot],
    )

# "_mixnet": SM9 at Gen1 and classical generators at Gen2 and Gen3. Same
# physics as the "_sm9net" Gen1, with its own name so its files do not mix
# with the all-SM9 network.
_WSCC9_MACHINE_PARAMETERS["ieee9_1_mixnet"] = _WSCC9_MACHINE_PARAMETERS["ieee9_1_dpu"]
_AVR_OVERRIDES["ieee9_1_mixnet"] = dict(_AVR_OVERRIDES["ieee9_1_sm9net"])

# "_sgs": the SM9-GFM-SM9 network (SM9 at Gen1 and Gen3, GFM at Gen2). Same
# physics as the "_sm9net" machines, with their own names so their files do
# not mix with the all-SM9 network.
for _slot in ["ieee9_1", "ieee9_3"]:
    _WSCC9_MACHINE_PARAMETERS[f"{_slot}_sgs"] = _WSCC9_MACHINE_PARAMETERS[
        f"{_slot}_dpu"
    ]
    _AVR_OVERRIDES[f"{_slot}_sgs"] = dict(_AVR_OVERRIDES[f"{_slot}_sm9net"])


def define_sm9_physical_parameters(generator_id="ieee9_1"):
    """
    Return the full SM9 parameter set for a generator, for example
    "ieee9_1" or "ieee9_1_sm9net" (see _WSCC9_MACHINE_PARAMETERS and the
    variants above).
    """
    config = dict(_AVR_GOVERNOR_PARAMETERS)
    config.update(_AVR_OVERRIDES.get(generator_id, {}))
    config.update(_WSCC9_MACHINE_PARAMETERS[generator_id])
    return config


def get_sm9_data(seed=None):
    """
    Return the SM9 parameters for a generator name such as "ieee9_1" or
    "sm9_ieee9_1". The optional "sm9_" prefix is ignored for the parameter
    lookup, but generator_name keeps the name exactly as given, because
    trained checkpoints are matched by that name.
    """
    generator_id = (
        seed[len("sm9_") :] if seed is not None and seed.startswith("sm9_") else seed
    )
    config = define_sm9_physical_parameters(generator_id=generator_id)
    config["generator_name"] = seed
    config["parameter_set_name"] = f"SM9 ({seed})"
    return config
