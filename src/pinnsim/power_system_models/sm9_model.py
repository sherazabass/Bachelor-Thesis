"""
9th-order Synchronous Machine with AVR (3rd order) and Governor (2nd order).

Equations follow Karampinis et al., "Toolbox for Developing Physics
Informed Neural Networks for Power Systems Components" (arXiv:2502.06412,
2025), Eq. 8-10, based on Sauer & Pai, "Power system dynamics and
stability" (1998).

States: delta, omega, E_q_prime, E_d_prime, Efd, Rf, VR, PM, PSV
Control inputs: the AVR and governor setpoints Vref and Pc. Unlike the
classical GeneratorModel, P_M and E_fd are internal states here.

The paper connects the machine to an infinite bus through a line impedance
(Re, Xep). Here (Re, Xep) is the impedance to the network bus, and the bus
voltage (theta, V) from PINNSim takes the place of the infinite bus, as for
the other PINNSim components.
"""

import torch

from .. import f_0_Hz


class SM9Model(torch.nn.Module):
    def __init__(self, sm9_config):
        super(SM9Model, self).__init__()

        self.n_states = 9
        self.n_control_inputs = 2  # [Vref, Pc]

        self.f_0_Hz = torch.nn.parameter.Parameter(
            torch.tensor(f_0_Hz.item()), requires_grad=False
        )
        self.sm9_config = sm9_config
        self.generator_config = sm9_config  # alias used by shared code

        p = lambda key: torch.nn.parameter.Parameter(
            torch.tensor(sm9_config[key], dtype=torch.get_default_dtype()),
            requires_grad=False,
        )

        # --- machine electrical parameters ---
        self.H = p("H")
        self.D = p("D")
        self.Rs = p("Rs")
        self.Xd = p("Xd")
        self.Xd_prime = p("Xd_prime")
        self.Xq = p("Xq")
        self.Xq_prime = p("Xq_prime")
        self.Td0_prime = p("Td0_prime")
        self.Tq0_prime = p("Tq0_prime")
        # Reactance in the stator's d-axis equation. The standard two-axis
        # model uses Xq'; using Xq breaks the power balance between the swing
        # equation and the power delivered to the bus. Set
        # sm9_config["stator_uses_xq_prime"] = True for the correct Xq'
        # (used by the final networks). The default False keeps older
        # checkpoints working.
        self.stator_uses_xq_prime = bool(sm9_config.get("stator_uses_xq_prime", False))
        self.Xq_stator = self.Xq_prime if self.stator_uses_xq_prime else self.Xq
        # --- line/transformer impedance to the network bus ---
        self.Re = p("Re")
        self.Xep = p("Xep")
        # --- AVR parameters ---
        self.KA = p("KA")
        self.TA = p("TA")
        self.KF = p("KF")
        self.TF = p("TF")
        self.KE = p("KE")
        self.TE = p("TE")
        self.VR_min = p("VR_min")
        self.VR_max = p("VR_max")
        # --- governor parameters ---
        self.TCH = p("TCH")
        self.TSV = p("TSV")
        self.RD = p("RD")
        self.PSV_max = p("PSV_max")
        # --- system ---
        self.Omega_B = p("Omega_B")

        self.state_names = [
            "delta",
            "omega",
            "E_q_prime",
            "E_d_prime",
            "Efd",
            "Rf",
            "VR",
            "PM",
            "PSV",
        ]
        self.delta_index = 0
        self.register_buffer(
            "state_to_delta",
            torch.tensor([1.0] + [0.0] * 8).reshape((-1, 1)),
            persistent=False,
        )
        self.component_type = "SM9"

        # Left-hand-side coefficients of Eq. 8, in the order of state_names.
        self.register_buffer(
            "lhs_factors",
            torch.stack(
                [
                    torch.ones_like(self.H),
                    2 * self.H / self.Omega_B,
                    self.Td0_prime,
                    self.Tq0_prime,
                    self.TE,
                    self.TF,
                    self.TA,
                    self.TCH,
                    self.TSV,
                ]
            ).reshape((1, -1)),
            persistent=False,
        )
        self.differential_variable = [True] * self.n_states

        # Typical size of each state, used to normalise the loss. The final
        # parameter sets provide values computed from the training data;
        # otherwise these rough default magnitudes are used.
        norm_to_scale_default = sm9_config.get(
            "norm_to_scale_states",
            [2.0, 1.0, 0.3, 0.3, 0.5, 1.0, 2.0, 0.5, 0.5],
        )
        self.register_buffer(
            "norm_to_scale",
            torch.tensor([norm_to_scale_default], dtype=torch.get_default_dtype()),
            persistent=False,
        )
        self.register_buffer(
            "scale_to_norm", 1.0 / self.norm_to_scale, persistent=False
        )
        # Optional separate scale for the physics residual d(state)/dt.
        # Without it, the state scale is reused, which weights the equations
        # badly when their time constants are far from 1 s (for example the
        # fast AVR).
        if "norm_to_scale_residual" in sm9_config:
            self.register_buffer(
                "norm_to_scale_residual",
                torch.tensor(
                    [sm9_config["norm_to_scale_residual"]],
                    dtype=torch.get_default_dtype(),
                ),
                persistent=False,
            )
            self.register_buffer(
                "scale_to_norm_residual",
                1.0 / self.norm_to_scale_residual,
                persistent=False,
            )
        else:
            self.norm_to_scale_residual = self.norm_to_scale
            self.scale_to_norm_residual = self.scale_to_norm

        scale_states_to_print = torch.ones((1, self.n_states))
        scale_states_to_print[0, self.delta_index] = 180 / torch.pi
        self.register_buffer(
            "scale_states_to_print", scale_states_to_print, persistent=False
        )
        self.eval()

    def __repr__(self):
        return self.sm9_config.get("parameter_set_name", "SM9")

    # ------------------------------------------------------------------
    # Dynamics
    # ------------------------------------------------------------------

    def compute_current_d_q(self, E_q_prime, E_d_prime, delta, theta, V):
        """Stator current equations, as in GeneratorModel.compute_current_d_q,
        with the line impedance (Re, Xep) added in series.

        This differs from the paper's Eq. 9 on purpose: there, Id and Iq do
        not depend on E_q_prime and E_d_prime, so the excitation would have
        no effect on the currents."""
        v1 = E_d_prime - V * torch.sin(delta - theta)
        v2 = E_q_prime - V * torch.cos(delta - theta)
        a11, a12 = self.Rs + self.Re, -(self.Xq_stator + self.Xep)
        a21, a22 = self.Xd_prime + self.Xep, self.Rs + self.Re
        det = a11 * a22 - a12 * a21
        I_d = (a22 * v1 - a12 * v2) / det
        I_q = (a11 * v2 - a21 * v1) / det
        return I_d, I_q

    def compute_current_D_Q(self, state, control_input=None, theta=None, V=None):
        delta = state[:, self.delta_index : self.delta_index + 1]
        E_q_prime = state[:, 2:3]
        E_d_prime = state[:, 3:4]
        I_d, I_q = self.compute_current_d_q(E_q_prime, E_d_prime, delta, theta, V)
        I_D = I_d * torch.cos(delta - torch.pi / 2) - I_q * torch.sin(
            delta - torch.pi / 2
        )
        I_Q = I_d * torch.sin(delta - torch.pi / 2) + I_q * torch.cos(
            delta - torch.pi / 2
        )
        return I_D, I_Q

    def compute_terminal_voltage(self, I_d, I_q, delta, theta, V):
        """Eq. 10: terminal voltage Vd, Vq, Vt on the machine side of the
        line impedance. Used only as the AVR feedback."""
        V_d = self.Re * I_d - self.Xep * I_q + V * torch.sin(delta - theta)
        V_q = self.Re * I_q - self.Xep * I_d + V * torch.cos(delta - theta)
        V_t = torch.sqrt(V_d**2 + V_q**2)
        return V_d, V_q, V_t

    @staticmethod
    def _saturation(Efd):
        # Eq. 10: S_E(Efd) = 0.098 * exp(0.55 * Efd). The exponent is clamped
        # only to avoid overflow: realistic Efd values never reach the clamp,
        # but an untrained PINN can predict very large Efd during training.
        return 0.098 * torch.exp(torch.clamp(0.55 * Efd, max=30.0))

    def compute_rhs(self, time, state, control_input, theta, V):
        (delta, omega, E_q_prime, E_d_prime, Efd, Rf, VR, PM, PSV) = torch.split(
            state, 1, dim=1
        )
        Vref, Pc = control_input[:, 0:1], control_input[:, 1:2]

        I_d, I_q = self.compute_current_d_q(E_q_prime, E_d_prime, delta, theta, V)
        _, _, V_t = self.compute_terminal_voltage(I_d, I_q, delta, theta, V)
        S_E = self._saturation(Efd)

        d_delta = omega
        d_omega = (
            PM
            - E_d_prime * I_d
            - E_q_prime * I_q
            - (self.Xq_prime - self.Xd_prime) * I_d * I_q
            - self.D * omega
        )
        d_E_q_prime = -E_q_prime - (self.Xd - self.Xd_prime) * I_d + Efd
        d_E_d_prime = -E_d_prime + (self.Xq - self.Xq_prime) * I_q
        d_Efd = -(self.KE + S_E) * Efd + VR
        d_Rf = -Rf + (self.KF / self.TF) * Efd
        d_VR_raw = (
            self.KA * Rf
            - (self.KA * self.KF / self.TF) * Efd
            + self.KA * (Vref - V_t)
            - VR
        )
        # Anti-windup limit on the exciter output, as in real exciters: when
        # VR is at VR_min or VR_max and would move further out, its
        # derivative is set to zero. Inside the limits VR moves freely.
        at_upper_limit = (VR >= self.VR_max) & (d_VR_raw > 0)
        at_lower_limit = (VR <= self.VR_min) & (d_VR_raw < 0)
        d_VR = torch.where(
            at_upper_limit | at_lower_limit, torch.zeros_like(d_VR_raw), d_VR_raw
        )
        d_PM = -PM + PSV
        d_PSV = -PSV + Pc - (1.0 / self.RD) * (omega / self.Omega_B)

        return torch.hstack(
            [d_delta, d_omega, d_E_q_prime, d_E_d_prime, d_Efd, d_Rf, d_VR, d_PM, d_PSV]
        )

    def compute_lhs(self, time, d_dt_state):
        return d_dt_state * self.lhs_factors

    def update_function(self, time, state, control_input, theta, V):
        return self.compute_rhs(time, state, control_input, theta, V) / self.lhs_factors

    def compute_electric_power(self, E_q_prime, E_d_prime, I_d, I_q):
        return (
            E_d_prime * I_d
            + E_q_prime * I_q
            + (self.Xq_prime - self.Xd_prime) * I_d * I_q
        )

    def compute_power_injection(self, state, control_input, theta, V):
        # S = V * conj(I), V = V*e^{j theta}, I = I_D + j*I_Q  =>
        # P = V(I_D cos(theta) + I_Q sin(theta)), Q = V(I_D sin(theta) - I_Q cos(theta)).
        I_D, I_Q = self.compute_current_D_Q(state, control_input, theta, V)
        P = V * (I_D * torch.cos(theta) + I_Q * torch.sin(theta))
        Q = V * (I_D * torch.sin(theta) - I_Q * torch.cos(theta))
        return P, Q

    # ------------------------------------------------------------------
    # Equilibrium: find delta, rotate the network current into the d-q
    # frame, then solve the remaining states from the steady-state
    # equations. set_point columns: [P, Q, theta, V].
    # ------------------------------------------------------------------

    def _E_d_prime_mismatch(self, delta, P, Q, theta, V):
        """Zero at the equilibrium delta: the E_d_prime from the stator
        equation must equal the E_d_prime from d(E_d_prime)/dt = 0. Needed
        because E_d_prime is a dynamic state here, unlike in GeneratorModel."""
        V_complex = V * torch.exp(1j * theta)
        I_complex = torch.conj(torch.complex(P, Q) / V_complex)
        I_dq = I_complex * torch.exp(-1j * (delta - torch.pi / 2))
        I_d, I_q = I_dq.real, I_dq.imag
        v1 = (self.Rs + self.Re) * I_d - (self.Xq_stator + self.Xep) * I_q
        E_d_prime_from_eq9 = v1 + V * torch.sin(delta - theta)
        E_d_prime_from_row4 = (self.Xq - self.Xq_prime) * I_q
        return E_d_prime_from_eq9 - E_d_prime_from_row4

    def compute_equilibrium(self, set_point, n_iter=20, tol=1e-12):
        P, Q, theta, V = torch.split(set_point, 1, dim=1)

        V_complex = V * torch.exp(1j * theta)
        I_complex = torch.conj(torch.complex(P, Q) / V_complex)
        Z_behind_Xq = torch.complex(self.Rs + self.Re, self.Xq + self.Xep)
        delta = torch.angle(V_complex + Z_behind_Xq * I_complex)  # initial guess

        # Newton iteration on delta only; the other states follow from it.
        for _ in range(n_iter):
            delta = delta.detach().requires_grad_(True)
            g = self._E_d_prime_mismatch(delta, P, Q, theta, V)
            if g.abs().max().item() < tol:
                delta = delta.detach()
                break
            (dg_ddelta,) = torch.autograd.grad(g.sum(), delta)
            with torch.no_grad():
                delta = delta - g / dg_ddelta
        delta = delta.detach()
        final_g = self._E_d_prime_mismatch(delta, P, Q, theta, V).abs().max().item()
        if final_g > 1e-8:
            raise RuntimeError(
                f"SM9Model.compute_equilibrium: delta refinement did not "
                f"converge (max residual {final_g:.3e})."
            )

        I_dq = I_complex * torch.exp(-1j * (delta - torch.pi / 2))
        I_d, I_q = I_dq.real, I_dq.imag

        v2 = (self.Xd_prime + self.Xep) * I_d + (self.Rs + self.Re) * I_q
        E_d_prime = (self.Xq - self.Xq_prime) * I_q
        E_q_prime = v2 + V * torch.cos(delta - theta)

        Efd = E_q_prime + (self.Xd - self.Xd_prime) * I_d
        PM = (
            E_d_prime * I_d
            + E_q_prime * I_q
            + (self.Xq_prime - self.Xd_prime) * I_d * I_q
        )

        Rf = (self.KF / self.TF) * Efd
        VR = (self.KE + self._saturation(Efd)) * Efd
        _, _, V_t = self.compute_terminal_voltage(I_d, I_q, delta, theta, V)
        Vref = V_t + VR / self.KA
        PSV = PM
        Pc = PSV
        omega = torch.zeros_like(P)

        equilibrium_state = torch.hstack(
            [delta, omega, E_q_prime, E_d_prime, Efd, Rf, VR, PM, PSV]
        )
        equilibrium_control_input = torch.hstack([Vref, Pc])
        return equilibrium_state, equilibrium_control_input
