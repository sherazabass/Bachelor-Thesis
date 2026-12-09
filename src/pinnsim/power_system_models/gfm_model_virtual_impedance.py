import torch

from .gfm_model import GFMModel


class GFMModelVirtualImpedance(GFMModel):
    """
    GFMModel with a virtual impedance in the outer voltage loop, a standard
    grid-forming converter technique. The measured terminal current is fed
    back into the voltage reference:

        v_fd_star = v_ref + gamma_q - Rv*i_td + Xv*i_tq
        v_fq_star =        0        - Rv*i_tq - Xv*i_td

    This acts like a series impedance (Rv + jXv) between the converter's
    internal voltage and its terminal and damps the oscillation of the
    LC filter and droop angle. With Rv = Xv = 0 (default) it equals GFMModel.
    """

    def __init__(self, gfm_config):
        super().__init__(gfm_config)
        # Read from gfm_config, so the values are saved with the checkpoint.
        # from_values below sets them directly for standalone scripts.
        self.virtual_resistance = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config.get("virtual_resistance", 0.0)), requires_grad=False
        )
        self.virtual_reactance = torch.nn.parameter.Parameter(
            torch.tensor(gfm_config.get("virtual_reactance", 0.0)), requires_grad=False
        )

    @classmethod
    def from_values(cls, gfm_config, virtual_resistance=0.0, virtual_reactance=0.0):
        """Build the model with given Rv and Xv, for standalone scripts."""
        cfg = dict(gfm_config)
        cfg["virtual_resistance"] = virtual_resistance
        cfg["virtual_reactance"] = virtual_reactance
        return cls(cfg)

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

        omega_gfm = 1.0 + self.s_pf * (p_ref - p_real)
        d_dt_gamma_q = self.wq * (self.s_qv * (q_ref - q_real) - gamma_q)

        # --- virtual impedance (the difference to GFMModel) ---
        v_fd_star = (
            self.v_ref
            + gamma_q
            - self.virtual_resistance * itd
            + self.virtual_reactance * itq
        )
        v_fq_star = 0.0 - self.virtual_resistance * itq - self.virtual_reactance * itd

        d_dt_delta_gfm = self.omega_s * (omega_gfm - 1.0)

        d_dt_xi_d = v_fd_star - vfd
        d_dt_xi_q = v_fq_star - vfq
        i_fd_star = (
            self.kp_v * (v_fd_star - vfd) + self.ki_v * xi_d - omega_gfm * self.cf * vfq
        )
        i_fq_star = (
            self.kp_v * (v_fq_star - vfq) + self.ki_v * xi_q + omega_gfm * self.cf * vfd
        )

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

        vgd = V * torch.cos(theta - delta_gfm)
        vgq = V * torch.sin(theta - delta_gfm)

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
