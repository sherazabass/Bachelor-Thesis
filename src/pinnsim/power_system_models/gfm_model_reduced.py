import numpy as np
import torch
from .. import f_0_Hz


def _regularized_solve(J, b, eps=1e-8, max_tries=6):
    """
    Robust version of torch.linalg.solve(J, b) for the Newton solves below.
    If J is singular, a small growing term eps*I is added until the solve
    works. If that still fails, least squares is used.
    """
    n = J.shape[-1]
    I = torch.eye(n, dtype=J.dtype)
    for i in range(max_tries):
        try:
            return torch.linalg.solve(J + (eps * 10**i) * I, b)
        except torch._C._LinAlgError:
            continue
    return torch.linalg.lstsq(J, b).solution


class GFMModelReduced(torch.nn.Module):
    """
    Reduced-order grid-forming converter (GFM) model: 4 states instead of
    GFMModel's 12, via a quasi-static (singular-perturbation) reduction of
    the fast inner-loop electrical states.

    Why: in the full GFMModel the terminal current is a differential state,
    so it reacts only weakly to the bus voltage in the PINNSim coupling. In
    this model the current is an algebraic function of the bus voltage, as
    for the synchronous generator.

    The LC-filter states and the inner current-loop integrators are fast,
    so their derivatives are set to zero. The outer voltage-loop integrators
    (xi_d, xi_q) and the droop states (gamma_q, delta_gfm) are slower and
    remain the 4 differential states.

    With the fast derivatives set to zero, everything reduces to one
    nonlinear 2x2 system in (i_td, i_tq), solved with a small Newton
    iteration. The other fast quantities follow in closed form.

    It has the same interface as GFMModel and can be used in its place.
    """

    def __init__(self, gfm_config, n_newton_iter=20):
        super(GFMModelReduced, self).__init__()
        self.n_states = 4
        self.n_control_inputs = 2  # [p_ref, q_ref]
        self.n_newton_iter = n_newton_iter
        self.f_0_Hz = torch.nn.parameter.Parameter(
            torch.tensor(f_0_Hz.item()), requires_grad=False
        )
        self.omega_s = self.f_0_Hz * 2 * torch.pi
        self.gfm_config = gfm_config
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
        self.wq = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config["wq"], dtype=torch.get_default_dtype()),
            requires_grad=False,
        )
        self.v_ref = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config.get("v_ref", 1.0)), requires_grad=False
        )

        self.register_buffer(
            "lhs_factors", torch.ones((1, self.n_states)), persistent=False
        )
        self.differential_variable = [True] * self.n_states

        self.state_names = ["xi_d", "xi_q", "gamma_q", "delta_gfm"]
        self.delta_index = 3
        self.register_buffer(
            "state_to_delta",
            torch.tensor([0.0, 0.0, 0.0, 1.0]).reshape((-1, 1)),
            persistent=False,
        )
        self.component_type = "GFM_reduced"

        norm_to_scale_delta = torch.tensor(gfm_config.get("norm_to_scale_delta", 1.0))
        self.norm_to_scale_delta = torch.nn.parameter.Parameter(
            norm_to_scale_delta, requires_grad=False
        )
        norm_to_scale_states = gfm_config.get("norm_to_scale_states_reduced", None)
        if norm_to_scale_states is not None:
            norm_to_scale = torch.tensor(
                [norm_to_scale_states], dtype=torch.get_default_dtype()
            )
        else:
            norm_to_scale = torch.ones((1, self.n_states))
            norm_to_scale[0, self.delta_index] = norm_to_scale_delta
        self.register_buffer("norm_to_scale", norm_to_scale, persistent=False)
        self.register_buffer("scale_to_norm", 1.0 / norm_to_scale, persistent=False)

        norm_to_scale_residual = gfm_config.get("norm_to_scale_residual_reduced", None)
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
        return self.gfm_config.get("parameter_set_name", "GFM_reduced")

    # ------------------------------------------------------------------
    # Fast-subsystem algebraic solve (the core of the reduction)
    # ------------------------------------------------------------------

    def solve_fast_subsystem(
        self, xi_d, xi_q, gamma_q, delta_gfm, p_ref, q_ref, theta, V
    ):
        """
        Given the 4 slow states + inputs, solve the quasi-static fast
        subsystem algebraically. Returns a dict of every fast quantity
        needed by compute_rhs / compute_current_D_Q.

        Closed-form parts:
            v_fd_star = v_ref + gamma_q ;  v_fq_star = 0
            v_fd = v_fd_star + (ki_v*xi_d - i_td*(1-kFFi)) / kp_v
            v_fq =            (ki_v*xi_q - i_tq*(1-kFFi)) / kp_v
        (the omega_gfm*cf outer/inner cross-coupling terms cancel exactly).
        Remaining 2x2 coupled nonlinear system, solved via Newton below:
            v_fd = vgd + rt*i_td - omega_gfm*lt*i_tq
            v_fq = vgq + rt*i_tq + omega_gfm*lt*i_td
        with omega_gfm = 1 + s_pf*(p_ref - (v_fd*i_td + v_fq*i_tq)).
        """
        # Smoothly limit the inputs (tanh). During training they come from
        # the PINN's prediction, which can be very large early on. The
        # bounds are far above physical values, so normal inputs are
        # unchanged.
        STATE_BOUND = 5.0
        xi_d = STATE_BOUND * torch.tanh(xi_d / STATE_BOUND)
        xi_q = STATE_BOUND * torch.tanh(xi_q / STATE_BOUND)
        gamma_q = STATE_BOUND * torch.tanh(gamma_q / STATE_BOUND)

        v_fd_star = self.v_ref + gamma_q
        vgd = V * torch.cos(theta - delta_gfm)
        vgq = V * torch.sin(theta - delta_gfm)
        a = (1.0 - self.kFFi) / self.kp_v
        C_d = v_fd_star + self.ki_v / self.kp_v * xi_d
        C_q = self.ki_v / self.kp_v * xi_q

        def residuals(itd, itq):
            v_fd = C_d - a * itd
            v_fq = C_q - a * itq
            p_real = v_fd * itd + v_fq * itq
            omega_gfm = 1.0 + self.s_pf * (p_ref - p_real)
            R1 = v_fd - vgd - self.rt * itd + omega_gfm * self.lt * itq
            R2 = v_fq - vgq - self.rt * itq - omega_gfm * self.lt * itd
            return R1, R2

        def jacobian(itd, itq):
            # Analytic Jacobian instead of autograd, because this runs in every
            # Newton iteration and autograd made it much slower.
            # domega_gfm/d_itd = -s_pf*(C_d - 2a*itd), and the same for itq
            # (p_real = C_d*itd - a*itd^2 + C_q*itq - a*itq^2).
            domega_ditd = -self.s_pf * (C_d - 2 * a * itd)
            domega_ditq = -self.s_pf * (C_q - 2 * a * itq)
            omega_gfm = 1.0 + self.s_pf * (
                p_ref - (C_d * itd - a * itd**2 + C_q * itq - a * itq**2)
            )
            dR1_ditd = -(a + self.rt) + self.lt * itq * domega_ditd
            dR1_ditq = omega_gfm * self.lt + self.lt * itq * domega_ditq
            dR2_ditd = -omega_gfm * self.lt - self.lt * itd * domega_ditd
            dR2_ditq = -(a + self.rt) - self.lt * itd * domega_ditq
            return dR1_ditd, dR1_ditq, dR2_ditd, dR2_ditq

        # The 2x2 system also has a second, non-physical root with very large
        # currents. Limiting the Newton step keeps the iteration near the
        # physical root, and a retry from zero catches remaining cases.
        MAX_STEP = 3.0  # p.u. per Newton iteration
        SANITY_BOUND = 10.0  # p.u.; larger currents mean the wrong root was found

        def damped_newton(itd, itq, n_iter):
            for _ in range(n_iter):
                R1, R2 = residuals(itd, itq)
                dR1_ditd, dR1_ditq, dR2_ditd, dR2_ditq = jacobian(itd, itq)
                det = dR1_ditd * dR2_ditq - dR1_ditq * dR2_ditd
                det = torch.where(det.abs() < 1e-12, det + 1e-12, det)
                d_itd = -(R1 * dR2_ditq - R2 * dR1_ditq) / det
                d_itq = -(dR1_ditd * R2 - dR2_ditd * R1) / det
                d_itd = torch.clamp(d_itd, -MAX_STEP, MAX_STEP)
                d_itq = torch.clamp(d_itq, -MAX_STEP, MAX_STEP)
                itd = itd + d_itd
                itq = itq + d_itq
            return itd, itq

        # Initial guess: DC/no-cross-coupling approximation (omega_gfm~=1).
        itd0 = (C_d - vgd) / (a + self.rt)
        itq0 = (C_q - vgq) / (a + self.rt)

        # Newton iteration without autograd, for speed.
        with torch.no_grad():
            itd, itq = damped_newton(itd0, itq0, self.n_newton_iter)
            # Retry from zero for samples that ended at an implausible value.
            bad = (itd.abs() > SANITY_BOUND) | (itq.abs() > SANITY_BOUND)
            if bad.any():
                itd_retry, itq_retry = damped_newton(
                    torch.zeros_like(itd), torch.zeros_like(itq), self.n_newton_iter
                )
                itd = torch.where(bad, itd_retry, itd)
                itq = torch.where(bad, itq_retry, itq)

        # One differentiable correction step with the converged Jacobian held
        # constant. This gives correct gradients with respect to the inputs
        # without tracking the whole Newton loop in autograd.
        itd, itq = itd.detach(), itq.detach()
        dR1_ditd, dR1_ditq, dR2_ditd, dR2_ditq = jacobian(itd, itq)
        det = dR1_ditd * dR2_ditq - dR1_ditq * dR2_ditd
        det = torch.where(det.abs() < 1e-12, det + 1e-12, det)
        R1, R2 = residuals(itd, itq)  # differentiable w.r.t. C_d, C_q, vgd, vgq, p_ref
        itd = itd - (R1 * dR2_ditq - R2 * dR1_ditq) / det
        itq = itq - (dR1_ditd * R2 - dR2_ditd * R1) / det

        # Smoothly limit i_td and i_tq (tanh). During training the physics
        # loss is evaluated at the PINN's predicted states, which can be far
        # from physical early on and make the solve blow up. Physical
        # currents are far below SATURATION_BOUND, so they are unchanged.
        SATURATION_BOUND = 15.0
        itd = SATURATION_BOUND * torch.tanh(itd / SATURATION_BOUND)
        itq = SATURATION_BOUND * torch.tanh(itq / SATURATION_BOUND)

        v_fd = C_d - a * itd
        v_fq = C_q - a * itq
        p_real = v_fd * itd + v_fq * itq
        q_real = v_fq * itd - v_fd * itq
        omega_gfm = 1.0 + self.s_pf * (p_ref - p_real)
        i_fd = itd - omega_gfm * self.cf * v_fq
        i_fq = itq + omega_gfm * self.cf * v_fd
        sigma_d = (v_fd * (1.0 - self.kFFv) + self.rf * i_fd) / self.ki_c
        sigma_q = (v_fq * (1.0 - self.kFFv) + self.rf * i_fq) / self.ki_c

        return {
            "i_td": itd,
            "i_tq": itq,
            "v_fd": v_fd,
            "v_fq": v_fq,
            "i_fd": i_fd,
            "i_fq": i_fq,
            "sigma_d": sigma_d,
            "sigma_q": sigma_q,
            "omega_gfm": omega_gfm,
            "p_real": p_real,
            "q_real": q_real,
            "v_fd_star": v_fd_star,
        }

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def compute_rhs(self, time, state, control_input, theta, V):
        xi_d, xi_q, gamma_q, delta_gfm = state.split(split_size=1, dim=1)
        p_ref, q_ref = control_input.split(split_size=1, dim=1)

        fast = self.solve_fast_subsystem(
            xi_d, xi_q, gamma_q, delta_gfm, p_ref, q_ref, theta, V
        )

        d_dt_xi_d = fast["v_fd_star"] - fast["v_fd"]
        d_dt_xi_q = 0.0 - fast["v_fq"]
        d_dt_gamma_q = self.wq * (self.s_qv * (q_ref - fast["q_real"]) - gamma_q)
        d_dt_delta_gfm = self.omega_s * (fast["omega_gfm"] - 1.0)

        return torch.hstack([d_dt_xi_d, d_dt_xi_q, d_dt_gamma_q, d_dt_delta_gfm])

    def update_function(self, time, state, control_input, theta, V):
        return self.compute_rhs(time, state, control_input, theta, V)

    def compute_lhs(self, time, d_dt_state):
        return d_dt_state * self.lhs_factors

    # ------------------------------------------------------------------
    # Network coupling
    # ------------------------------------------------------------------

    def compute_current_d_q(self, state, control_input, theta, V):
        xi_d, xi_q, gamma_q, delta_gfm = state.split(split_size=1, dim=1)
        p_ref, q_ref = control_input.split(split_size=1, dim=1)
        fast = self.solve_fast_subsystem(
            xi_d, xi_q, gamma_q, delta_gfm, p_ref, q_ref, theta, V
        )
        return fast["i_td"], fast["i_tq"]

    def compute_current_D_Q(self, state, control_input=None, theta=None, V=None):
        xi_d, xi_q, gamma_q, delta_gfm = state.split(split_size=1, dim=1)
        i_d, i_q = self.compute_current_d_q(state, control_input, theta, V)
        I_D, I_Q = self.transform_d_q_to_D_Q(I_d=i_d, I_q=i_q, delta=delta_gfm)
        return I_D, I_Q

    def compute_electric_power(self, v_fd, v_fq, i_td, i_tq):
        p_real = v_fd * i_td + v_fq * i_tq
        q_real = v_fq * i_td - v_fd * i_tq
        return p_real, q_real

    def compute_power_injection(self, I_d, I_q, delta, theta, V):
        I_D, I_Q = self.transform_d_q_to_D_Q(I_d=I_d, I_q=I_q, delta=delta)
        S = V * torch.exp(1j * theta) * (I_D - 1j * I_Q)
        return S.real, S.imag

    @staticmethod
    def transform_d_q_to_D_Q(I_d, I_q, delta):
        I_D_Q = (I_d + 1j * I_q) * torch.exp(1j * delta)
        return I_D_Q.real, I_D_Q.imag

    # ------------------------------------------------------------------
    # Equilibrium / consistent initial conditions
    # ------------------------------------------------------------------

    def compute_equilibrium(self, set_point, n_iter=50, tol=1e-9):
        """
        Steady state of the reduced model at a [P, Q, theta, V] set point,
        found with Newton's method per sample, as in
        GFMModel.compute_equilibrium.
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
                xi_d, xi_q, gamma_q, delta_gfm, p_ref, q_ref = z.split(1, dim=-1)
                state = torch.stack([xi_d, xi_q, gamma_q, delta_gfm], dim=-1).reshape(
                    1, -1
                )
                control_input = torch.stack([p_ref, q_ref], dim=-1).reshape(1, -1)
                f = self.compute_rhs(None, state, control_input, theta_b, V_b).reshape(
                    -1
                )

                i_d_target = I_D.reshape(()) * torch.cos(delta_gfm) + I_Q.reshape(
                    ()
                ) * torch.sin(delta_gfm)
                i_q_target = I_Q.reshape(()) * torch.cos(delta_gfm) - I_D.reshape(
                    ()
                ) * torch.sin(delta_gfm)
                i_td, i_tq = self.compute_current_d_q(
                    state, control_input, theta_b, V_b
                )
                g = torch.stack(
                    [
                        (i_td.reshape(()) - i_d_target).reshape(()),
                        (i_tq.reshape(()) - i_q_target).reshape(()),
                    ]
                )
                return torch.cat([f, g])

            z = torch.stack(
                [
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
                dz = _regularized_solve(J, -r)
                z = (z + dz).detach()

            xi_d, xi_q, gamma_q, delta_gfm, p_ref, q_ref = z.split(1)
            equilibrium_state[b] = torch.stack(
                [xi_d, xi_q, gamma_q, delta_gfm]
            ).reshape(-1)
            equilibrium_control_input[b] = torch.stack([p_ref, q_ref]).reshape(-1)

        return equilibrium_state.detach(), equilibrium_control_input.detach()

    def solve_consistent_xi(
        self, gamma_q, delta_gfm, control_input, theta, V, n_iter=30, tol=1e-9
    ):
        """
        For given gamma_q, delta_gfm and operating point, find xi_d and xi_q
        with d_dt_xi_d = d_dt_xi_q = 0.

        Perturbing xi_d and xi_q independently can give starting states for
        which the current solve has no physical solution. Computing them
        from the other states avoids that. Called once per trajectory.
        """
        batch = gamma_q.shape[0]
        xi_out = torch.zeros((batch, 2), dtype=gamma_q.dtype)

        for b in range(batch):
            gamma_q_b = gamma_q[b : b + 1]
            delta_gfm_b = delta_gfm[b : b + 1]
            control_input_b = control_input[b : b + 1]
            theta_b = theta[b : b + 1]
            V_b = V[b : b + 1]

            def residual(z):
                xi_d, xi_q = z[0], z[1]
                state = torch.stack(
                    [xi_d, xi_q, gamma_q_b.reshape(()), delta_gfm_b.reshape(())], dim=-1
                ).reshape(1, -1)
                f = self.compute_rhs(
                    None, state, control_input_b, theta_b, V_b
                ).reshape(-1)
                return f[0:2]  # d_dt_xi_d, d_dt_xi_q only

            z = torch.zeros(2, dtype=gamma_q.dtype)
            for _ in range(n_iter):
                z = z.detach().requires_grad_(True)
                r = residual(z)
                if r.abs().max() < tol:
                    break
                J = torch.autograd.functional.jacobian(residual, z)
                dz = _regularized_solve(J, -r)
                z = (z + dz).detach()

            xi_out[b] = z.detach()

        return xi_out[:, 0:1], xi_out[:, 1:2]


_TABLE_3_4_RANGES_REDUCED = {
    "xi_d": (0.0, 0.0),
    "xi_q": (0.0, 0.0),
    "gamma_q": (0.0, 0.0),
    "delta_gfm": (-0.1, 0.1),
}


def sample_initial_condition(batch=1, rng=None):
    rng = rng or np.random.default_rng()
    cols = []
    for name in ["xi_d", "xi_q", "gamma_q", "delta_gfm"]:
        lo, hi = _TABLE_3_4_RANGES_REDUCED[name]
        cols.append(rng.uniform(lo, hi, size=batch))
    return torch.tensor(np.stack(cols, axis=1), dtype=torch.float64)
