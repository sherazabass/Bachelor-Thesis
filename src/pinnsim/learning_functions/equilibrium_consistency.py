"""
Direct physics-based equilibrium-consistency constraint.

At a true equilibrium with a flat voltage profile, nothing should change:
d/dt state = 0 for all t. This module penalises the PINN's predicted time
derivative at such equilibrium points directly against zero.

The normal physics loss only checks that the prediction satisfies the ODE
at the predicted state. A PINN can satisfy that and still move away from an
equilibrium, so this extra condition is needed.

It needs no extra dataset rows or ODE solves: the penalty is evaluated on a
small batch of equilibrium points every epoch. The points are sampled
around several nearby operating points, so the control inputs vary.
"""

import torch


def sample_equilibrium_anchor_set_points(
    component, base_set_point, half_widths, n_points, seed
):
    """
    Sample n_points set points (P, Q, theta, V) uniformly within
    +/- half_widths around base_set_point and compute the equilibrium for
    each. Points where the equilibrium solve fails are skipped.

    Returns (state_equilibrium, control_input_equilibrium, theta_list,
    V_list): the first two as stacked tensors, the last two as lists of the
    bus angle and voltage at each valid point.
    """
    generator = torch.Generator().manual_seed(seed)
    u = torch.rand((n_points, 4), generator=generator) * 2 - 1
    set_points = base_set_point + u * half_widths.reshape((1, 4))

    xeq_list, ueq_list, theta_list, V_list = [], [], [], []
    for i in range(n_points):
        try:
            x_eq, u_eq = component.compute_equilibrium(set_points[i : i + 1, :])
        except RuntimeError:
            continue
        xeq_list.append(x_eq)
        ueq_list.append(u_eq)
        theta_list.append(set_points[i, 2].item())
        V_list.append(set_points[i, 3].item())

    if not xeq_list:
        raise RuntimeError(
            "sample_equilibrium_anchor_set_points: no valid nearby equilibrium "
            "found -- check base_set_point/half_widths against the component's "
            "convergence radius."
        )
    return torch.vstack(xeq_list), torch.vstack(ueq_list), theta_list, V_list


def build_equilibrium_anchor_batch(
    component,
    base_set_point,
    half_widths,
    n_points,
    n_t_per_point,
    seed,
    t_min=1.0e-4,
    t_max=1.0,
    early_fraction=0.5,
    early_window_fraction=0.15,
):
    """
    Build (time, state_initial, control_input, voltage_parametrisation)
    tensors for the equilibrium penalty. There is no state_result, because
    the target is zero derivative. The voltage profile is flat: constant
    theta and V at the equilibrium, all higher coefficients zero.

    About half of the times are concentrated in the first
    early_window_fraction of [t_min, t_max]; the rest are uniform.
    """
    xeq, ueq, theta_list, V_list = sample_equilibrium_anchor_set_points(
        component=component,
        base_set_point=base_set_point,
        half_widths=half_widths,
        n_points=n_points,
        seed=seed,
    )
    n_valid = xeq.shape[0]

    generator = torch.Generator().manual_seed(seed + 1)
    n_early = int(round(n_t_per_point * early_fraction))
    n_rest = n_t_per_point - n_early
    early_end = t_min + early_window_fraction * (t_max - t_min)
    log_lo, log_hi = torch.log(torch.tensor(t_min)), torch.log(torch.tensor(early_end))

    time_rows, x0_rows, u_rows, vp_rows = [], [], [], []
    for i in range(n_valid):
        u_early = torch.rand((n_early,), generator=generator)
        t_early = torch.exp(log_lo + u_early * (log_hi - log_lo))
        t_rest = t_min + torch.rand((n_rest,), generator=generator) * (t_max - t_min)
        t_samples = torch.sort(torch.cat([t_early, t_rest])).values.reshape(-1, 1)
        n_t = t_samples.shape[0]

        time_rows.append(t_samples)
        x0_rows.append(xeq[i : i + 1, :].repeat((n_t, 1)))
        u_rows.append(ueq[i : i + 1, :].repeat((n_t, 1)))
        vp_row = torch.tensor([[theta_list[i], V_list[i], 0.0, 0.0, 0.0, 0.0]]).repeat(
            (n_t, 1)
        )
        vp_rows.append(vp_row)

    return (
        torch.vstack(time_rows),
        torch.vstack(x0_rows),
        torch.vstack(u_rows),
        torch.vstack(vp_rows),
    )


def equilibrium_consistency_loss(nn_model, loss_function, anchor_batch):
    """
    anchor_batch: (time, state_initial, control_input,
    voltage_parametrisation) from build_equilibrium_anchor_batch, on the
    training device. Penalises the PINN's predicted time derivative at
    these equilibrium points against zero.
    """
    time, state_initial, control_input, voltage_parametrisation = anchor_batch
    _, prediction_dt = nn_model.forward_dt(
        time=time,
        state_initial=state_initial,
        control_input=control_input,
        voltage_parametrisation=voltage_parametrisation,
    )
    return loss_function(inputs=prediction_dt, targets=torch.zeros_like(prediction_dt))
