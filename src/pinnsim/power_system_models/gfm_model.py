import numpy as np
import torch
from .. import f_0_Hz


class GFMModel(torch.nn.Module):
    """
    Grid-forming converter (GFM) component model with the same interface as
    GeneratorModel (update_function, compute_rhs, compute_lhs,
    compute_current_d_q, compute_current_D_Q, compute_equilibrium).

    Equations follow Fois (2025), Master's thesis, RWTH Aachen, Ch. 3.1
    (Eq. 3.4-3.29), checked against the reference implementation
    (GFM_model3.py). The grid angle is not a state (only the relative
    converter angle is), and there are no Rg/Lg parameters."""

    def __init__(self, gfm_config):
        super(GFMModel, self).__init__()
        self.n_states = 12
        self.n_control_inputs = 2  # [p_ref, q_ref]
        self.f_0_Hz = torch.nn.parameter.Parameter(
            torch.tensor(f_0_Hz.item()), requires_grad=False
        )
        self.omega_s = self.f_0_Hz * 2 * torch.pi  # == w_n / omega_B in GFM_model3.py
        self.gfm_config = gfm_config
        # Alias, because shared PINNSim code reads `component.generator_config`.
        self.generator_config = gfm_config

        self.ode_method = "scipy_solver"
        self.ode_options = {"solver": "BDF"}

        # --- electrical parameters (p.u.) - keys match GFM.yaml ---
        self.rf = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["rf"]), requires_grad=False
        )
        self.lf = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["lf"]), requires_grad=False
        )
        self.cf = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["cf"]), requires_grad=False
        )
        self.rt = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["rt"]), requires_grad=False
        )
        self.lt = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["lt"]), requires_grad=False
        )

        # --- control parameters (p.u.) - keys match GFM.yaml ---
        self.kp_v = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["kp_v"]), requires_grad=False
        )
        self.ki_v = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["ki_v"]), requires_grad=False
        )
        self.kp_c = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["kp_c"]), requires_grad=False
        )
        self.ki_c = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["ki_c"]), requires_grad=False
        )
        self.kFFi = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["kFFi"]), requires_grad=False
        )
        self.kFFv = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["kFFv"]), requires_grad=False
        )
        self.s_pf = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["s_pf"]), requires_grad=False
        )
        self.s_qv = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["s_qv"]), requires_grad=False
        )
        # self.wq = torch.nn.parameter.Parameter(torch.tensor(gfm_config["wq"]), requires_grad=False)
        self.wq = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["wq"], dtype=torch.get_default_dtype()),
            requires_grad=False,
        )

        # v_ref is an adjustable setpoint (unlike f_ref, which is always
        # 1.0 p.u. by definition of the base frequency)
        self.v_ref = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config.get("v_ref", 1.0)), requires_grad=False
        )

        # Every equation below is already explicit (dx/dt = ...),
        # so there's nothing to scale - lhs_factors is just 1 for every state.
        self.register_buffer(
            "lhs_factors", torch.ones((1, self.n_states)), persistent=False
        )
        self.differential_variable = [True] * self.n_states

        # additional model related information
        self.state_names = [
            "xi_d",
            "xi_q",
            "v_fd",
            "v_fq",
            "i_fd",
            "i_fq",
            "i_td",
            "i_tq",
            "sigma_d",
            "sigma_q",
            "gamma_q",
            "delta_gfm",
        ]
        self.delta_index = 11
        # Buffers (here and below), so they move with the model to the GPU.
        # They are derived from the config, not learned, so they are not
        # saved in checkpoints (persistent=False).
        self.register_buffer(
            "state_to_delta",
            torch.tensor([0.0] * 11 + [1.0]).reshape((-1, 1)),
            persistent=False,
        )
        self.component_type = "GFM"

        norm_to_scale_delta = torch.tensor(gfm_config.get("norm_to_scale_delta", 1.0))
        self.norm_to_scale_delta = torch.nn.parameter.Parameter(
            norm_to_scale_delta, requires_grad=False
        )
        # Per-state scale from the training data (norm_to_scale_states in
        # gfm_config); all ones if not given.
        norm_to_scale_states = gfm_config.get("norm_to_scale_states", None)
        if norm_to_scale_states is not None:
            norm_to_scale = torch.tensor(
                [norm_to_scale_states], dtype=torch.get_default_dtype()
            )
        else:
            norm_to_scale = torch.ones((1, self.n_states))
            norm_to_scale[0, self.delta_index] = norm_to_scale_delta
        self.register_buffer("norm_to_scale", norm_to_scale, persistent=False)
        self.register_buffer("scale_to_norm", 1.0 / norm_to_scale, persistent=False)

        # Separate scale for the physics residual dx/dt. The fast filter
        # equations have much larger derivatives than their state changes,
        # so the state scale would weight them too much (see
        # compute_residual_scaling_from_dataset). Falls back to norm_to_scale.
        norm_to_scale_residual = gfm_config.get("norm_to_scale_residual", None)
        if norm_to_scale_residual is not None:
            norm_to_scale_residual_t = torch.tensor(
                [norm_to_scale_residual], dtype=torch.get_default_dtype()
            )
        else:
            norm_to_scale_residual_t = norm_to_scale
        self.register_buffer(
            "norm_to_scale_residual", norm_to_scale_residual_t, persistent=False
        )
        self.register_buffer(
            "scale_to_norm_residual", 1.0 / norm_to_scale_residual_t, persistent=False
        )

        scale_states_to_print = torch.ones((1, self.n_states))
        scale_states_to_print[0, self.delta_index] = 180 / torch.pi
        self.register_buffer(
            "scale_states_to_print", scale_states_to_print, persistent=False
        )
        self.eval()

    def __repr__(self):
        return self.gfm_config.get("parameter_set_name", "GFM")

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def compute_rhs(self, time, state, control_input, theta, V):
        (
            xi_d,
            xi_q,
            vfd,
            vfq,
            ifd,
            ifq,
            itd,
            itq,
            sigma_d,
            sigma_q,
            gamma_q,
            delta_gfm,
        ) = state.split(split_size=1, dim=1)
        p_ref, q_ref = control_input.split(split_size=1, dim=1)

        p_real, q_real = self.compute_electric_power(vfd, vfq, itd, itq)

        # --- droop control (Eq. 3.17-3.21) ---
        # This is what makes it "grid-forming": frequency and voltage are
        # set by how far actual power is from the target, not measured from
        # an external grid signal.
        omega_gfm = 1.0 + self.s_pf * (p_ref - p_real)  # f_ref = 1.0 p.u. by definition
        d_dt_gamma_q = self.wq * (self.s_qv * (q_ref - q_real) - gamma_q)
        v_fd_star = self.v_ref + gamma_q
        v_fq_star = torch.zeros_like(v_fd_star)

        # --- relative converter angle (replaces theta_gfm, theta_grid) ---
        # θ̇_gfm = ω_gfm·ω_n and θ̇_grid = ω_n, subtracting gives δ̇_gfm = ω_n(ω_gfm − 1)
        d_dt_delta_gfm = self.omega_s * (omega_gfm - 1.0)

        # --- outer voltage control loop (Eq. 3.22-3.25) ---
        # Uses ki_c, not ki_v, and does NOT repeat the kFFi feedforward term
        # here - both deliberate and verified.
        d_dt_xi_d = v_fd_star - vfd
        d_dt_xi_q = v_fq_star - vfq
        i_fd_star = (
            self.kp_v * (v_fd_star - vfd)
            + self.ki_v * xi_d
            - omega_gfm * self.cf * vfq
        )
        i_fq_star = (
            self.kp_v * (v_fq_star - vfq)
            + self.ki_v * xi_q
            + omega_gfm * self.cf * vfd
        )

        # --- inner current control loop (Eq. 3.26-3.29) ---
        # kFFi (feedforward from the terminal current) is added here, once -
        # this is its only appearance in the whole model.
        d_dt_sigma_d = i_fd_star - ifd + self.kFFi * itd
        d_dt_sigma_q = i_fq_star - ifq + self.kFFi * itq
        vmd = (
            self.kp_c * (i_fd_star - ifd + self.kFFi * itd)
            + self.ki_c * sigma_d
            - omega_gfm * self.lf * ifq
            + vfd * self.kFFv
        )
        vmq = (
            self.kp_c * (i_fq_star - ifq + self.kFFi * itq)
            + self.ki_c * sigma_q
            + omega_gfm * self.lf * ifd
            + vfq * self.kFFv
        )

        # --- grid-side voltage, in the converter's own reference frame ---
        # theta and V come from the PINNSim network solution

        vgd = V * torch.cos(theta - delta_gfm)
        vgq = V * torch.sin(theta - delta_gfm)

        # --- electrical model (Eq. 3.4-3.9) ---
        d_dt_vfd = self.omega_s * ((ifd - itd) / self.cf + omega_gfm * vfq)
        d_dt_vfq = self.omega_s * ((ifq - itq) / self.cf - omega_gfm * vfd)
        d_dt_ifd = self.omega_s * (
            (vmd - vfd - self.rf * ifd) / self.lf + omega_gfm * ifq
        )
        d_dt_ifq = self.omega_s * (
            (vmq - vfq - self.rf * ifq) / self.lf - omega_gfm * ifd
        )
        d_dt_itd = self.omega_s * (
            (vfd - vgd - self.rt * itd) / self.lt + omega_gfm * itq
        )
        d_dt_itq = self.omega_s * (
            (vfq - vgq - self.rt * itq) / self.lt - omega_gfm * itd
        )

        return torch.hstack(
            [
                d_dt_xi_d,
                d_dt_xi_q,
                d_dt_vfd,
                d_dt_vfq,
                d_dt_ifd,
                d_dt_ifq,
                d_dt_itd,
                d_dt_itq,
                d_dt_sigma_d,
                d_dt_sigma_q,
                d_dt_gamma_q,
                d_dt_delta_gfm,
            ]
        )

    def update_function(self, time, state, control_input, theta, V):
        # lhs_factors is the identity here, so update_function and compute_rhs coincide
        # (unlike GeneratorModel, where update_function divides by (2H, T_d0', ...)).
        return self.compute_rhs(time, state, control_input, theta, V)

    def compute_lhs(self, time, d_dt_state):
        return d_dt_state * self.lhs_factors

    # ------------------------------------------------------------------
    # Network coupling
    # ------------------------------------------------------------------

    def compute_current_d_q(self, itd, itq):
        # A synchronous generator's stator current has to be solved for
        # algebraically from E, V, theta. This model doesn't need that step -
        # the terminal current is already one of its own states.
        return itd, itq

    # Called by the PINNSim network solver: takes i_td and i_tq from the
    # 12-state vector.
    def compute_current_D_Q(self, state, control_input=None, theta=None, V=None):
        (
            xi_d,
            xi_q,
            vfd,
            vfq,
            ifd,
            ifq,
            itd,
            itq,
            sigma_d,
            sigma_q,
            gamma_q,
            delta_gfm,
        ) = state.split(split_size=1, dim=1)
        i_d, i_q = self.compute_current_d_q(itd, itq)
        I_D, I_Q = self.transform_d_q_to_D_Q(I_d=i_d, I_q=i_q, delta=delta_gfm)
        return I_D, I_Q

    # ------------------------------------------------------------------
    # Analytic linearisation aid for PINNSim's Newton coupling
    # ------------------------------------------------------------------
    def compute_current_D_Q_voltage_sensitivity(self):
        """
        Approximate admittance between the GFM's terminal current and the
        network voltage, used only to improve the Newton step in
        SimulatorDistributed.

        In this model the terminal current is a state, so it does not depend
        directly on the bus voltage, and the learned sensitivity is too weak
        for Newton. The terminal filter (Rt, Lt) acts as a series impedance
        between the converter and the network, which gives

            Y_eq = -1 / (Rt + j*omega_s*Lt)

        (negative because a higher network voltage means less current out of
        the converter). It only changes the Newton step, not the equations
        being solved.
        """
        # A plain Python complex number, since no gradient is needed.
        rt = self.rt.item()
        lt = self.lt.item()
        omega_s = self.omega_s.item()
        Z_eq = complex(rt, omega_s * lt)
        return -1.0 / Z_eq

    # Active and reactive power at the converter's filter capacitor, in the
    # local d-q frame. Used by the droop control (p_real, q_real in compute_rhs).
    def compute_electric_power(self, vfd, vfq, itd, itq):
        # power = voltage x current, in d-q form. Checked against both the
        # thesis's Table 3.6 numbers and the reference code's p_inst/q_inst.
        p_real = vfd * itd + vfq * itq
        q_real = vfq * itd - vfd * itq
        return p_real, q_real

    # Power injected into the network bus
    def compute_power_injection(self, I_d, I_q, delta, theta, V):
        I_D, I_Q = self.transform_d_q_to_D_Q(I_d=I_d, I_q=I_q, delta=delta)
        S = V * torch.exp(1j * theta) * (I_D - 1j * I_Q)
        return S.real, S.imag

    @staticmethod
    def transform_d_q_to_D_Q(I_d, I_q, delta):
        # No "- pi/2" offset here, unlike GeneratorModel: this GFM uses the
        # power-electronics d-q convention (d along the real axis), while
        # the generator uses the synchronous-machine convention.
        I_D_Q = (I_d + 1j * I_q) * torch.exp(1j * delta)
        return I_D_Q.real, I_D_Q.imag

    # ------------------------------------------------------------------
    # Equilibrium / consistent initial conditions
    # ------------------------------------------------------------------
    # The steady state of the converter for a given power and voltage.
    def compute_equilibrium(self, set_point, n_iter=50, tol=1e-9):
        """
        Steady state at a power and voltage set point, found with Newton's
        method per sample (not vectorised, so not for use during training).

        set_point: (batch, 4) = [P, Q, theta, V], as in
        GeneratorModel.compute_equilibrium.

        """
        P, Q, theta, V = set_point.split(split_size=1, dim=1)
        batch = P.shape[0]
        equilibrium_state = torch.zeros((batch, self.n_states), dtype=set_point.dtype)
        equilibrium_control_input = torch.zeros(
            (batch, self.n_control_inputs), dtype=set_point.dtype
        )

        for b in range(batch):
            P_b, Q_b, theta_b, V_b = (
                P[b : b + 1],
                Q[b : b + 1],
                theta[b : b + 1],
                V[b : b + 1],
            )
            I_D = (P_b * torch.cos(theta_b) + Q_b * torch.sin(theta_b)) / V_b
            I_Q = (P_b * torch.sin(theta_b) - Q_b * torch.cos(theta_b)) / V_b

            def residual(z):
                (
                    vfd,
                    vfq,
                    ifd,
                    ifq,
                    itd,
                    itq,
                    sigma_d,
                    sigma_q,
                    xi_d,
                    xi_q,
                    gamma_q,
                    delta_gfm,
                    p_ref,
                    q_ref,
                ) = z.split(1, dim=-1)
                state = torch.stack(
                    [
                        xi_d,
                        xi_q,
                        vfd,
                        vfq,
                        ifd,
                        ifq,
                        itd,
                        itq,
                        sigma_d,
                        sigma_q,
                        gamma_q,
                        delta_gfm,
                    ],
                    dim=-1,
                ).reshape(1, -1)
                control_input = torch.stack([p_ref, q_ref], dim=-1).reshape(1, -1)
                f = self.compute_rhs(None, state, control_input, theta_b, V_b).reshape(
                    -1
                )

                # Inverse of transform_d_q_to_D_Q: (i_d + j*i_q) = (I_D + j*I_Q) * exp(-j*delta_gfm)
                i_d_target = I_D.reshape(()) * torch.cos(delta_gfm) + I_Q.reshape(
                    ()
                ) * torch.sin(delta_gfm)
                i_q_target = I_Q.reshape(()) * torch.cos(delta_gfm) - I_D.reshape(
                    ()
                ) * torch.sin(delta_gfm)
                g = torch.stack(
                    [(itd - i_d_target).reshape(()), (itq - i_q_target).reshape(())]
                )
                return torch.cat([f, g])

            z = torch.stack(
                [
                    V_b.reshape(()),
                    torch.zeros(()),
                    I_D.reshape(()),
                    I_Q.reshape(()),
                    I_D.reshape(()),
                    I_Q.reshape(()),
                    torch.zeros(()),
                    torch.zeros(()),
                    torch.zeros(()),
                    torch.zeros(()),
                    torch.zeros(()),
                    theta_b.reshape(()),
                    P_b.reshape(()),
                    Q_b.reshape(()),
                ]
            )

            for _ in range(n_iter):
                z = z.detach().requires_grad_(True)
                r = residual(z)
                if r.abs().max() < tol:
                    break
                J = torch.autograd.functional.jacobian(residual, z)
                dz = torch.linalg.solve(J, -r)
                z = (z + dz).detach()

            (
                vfd,
                vfq,
                ifd,
                ifq,
                itd,
                itq,
                sigma_d,
                sigma_q,
                xi_d,
                xi_q,
                gamma_q,
                delta_gfm,
                p_ref,
                q_ref,
            ) = z.split(1)
            equilibrium_state[b] = torch.stack(
                [
                    xi_d,
                    xi_q,
                    vfd,
                    vfq,
                    ifd,
                    ifq,
                    itd,
                    itq,
                    sigma_d,
                    sigma_q,
                    gamma_q,
                    delta_gfm,
                ]
            ).reshape(-1)
            equilibrium_control_input[b] = torch.stack([p_ref, q_ref]).reshape(-1)

        return equilibrium_state.detach(), equilibrium_control_input.detach()


# Table 3.4 ranges (thesis), state order matches GFMModel.state_names. theta_grid's
# range isn't included since this component doesn't carry that state

_TABLE_3_4_RANGES = {
    "xi_d": (0.0, 0.0),
    "xi_q": (0.0, 0.0),
    "v_fd": (0.8, 1.2),
    "v_fq": (-0.1, 0.1),
    "i_fd": (0.3, 0.7),
    "i_fq": (-0.1, 0.1),
    "i_td": (0.3, 0.7),
    "i_tq": (-0.1, 0.1),
    "sigma_d": (0.0, 0.0),
    "sigma_q": (0.0, 0.0),
    "gamma_q": (0.0, 0.0),
    "delta_gfm": (-0.1, 0.1),  # thesis's theta_gfm range - rad, approx +/-6 degrees
}


def sample_initial_condition(batch=1, rng=None):
    """
    Draw a random starting state within the thesis's Table 3.4 ranges.

    Returns a (batch, 12) tensor, column order = GFMModel.state_names.
    """
    rng = rng or np.random.default_rng()
    cols = []
    for name in [
        "xi_d",
        "xi_q",
        "v_fd",
        "v_fq",
        "i_fd",
        "i_fq",
        "i_td",
        "i_tq",
        "sigma_d",
        "sigma_q",
        "gamma_q",
        "delta_gfm",
    ]:
        lo, hi = _TABLE_3_4_RANGES[name]
        cols.append(rng.uniform(lo, hi, size=batch))
    return torch.tensor(np.stack(cols, axis=1), dtype=torch.float64)
