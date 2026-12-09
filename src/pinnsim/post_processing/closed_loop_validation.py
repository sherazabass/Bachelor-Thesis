"""
Helpers for the system-level validation of the all-SM9 network:

  * `CASES` / `make_controls`: the disturbances of the validation matrix as a control-input list (identical for the exact
    solver and PINNSim)
  * `run_ida`: the exact reference solution (Assimulo / IDA)
  * `make_pinnsim`: PINNSim with the settings of the thesis runs; `LoggedSimulatorDistributed` additionally records, per
    Gauss-Newton iteration, the accepted step length and the residual norms. It is built from the source text of
    `SimulatorDistributed.update_voltage_parametrisation` with logging statements inserted, so the numerics are the
    library's own and the simulator source is not modified.
  * `PredictorBDFExact`: exact-ODE predictor (SciPy BDF) used as a reference leg
"""
import inspect
import re
import textwrap

import torch

import pinnsim.numerics.simulators.simulator_distributed as _sd
from pinnsim.numerics import PredictorStatic, SimulatorAssimulo

from pinnsim.dataset_functions.dataset_generation_sm9net import build_grid  # noqa: F401  (re-exported)

SIMPLE_SET = ["fgas8lyx", "zyec3l7f", "sh3z9scd"]
H = 0.25          # PINNSim time step [s]
DT_REF = 0.005    # IDA output step [s]; 0.125 = h/2 is a multiple, so collocation instants are on the grid

# validation matrix: name -> (kind, argument)
CASES = {
    "none": (None, None),
    "pc1_x0.8": ("pc", (1, 0.8)),
    "pc1_x0.88": ("pc", (1, 0.88)),
    "pc2_x0.78": ("pc", (2, 0.78)),
    "load7_x1.05": ("load", (7, 1.05)),
    "pc1_x1.4": ("pc", (1, 1.4)),
    "pc2_x1.4": ("pc", (2, 1.4)),
}


def make_controls(grid, eq_controls, case):
    kind, arg = CASES[case]
    u = [c.clone() for c in eq_controls]
    if kind == "pc":                       # governor setpoint Pc of generator K (control column 1)
        u[arg[0] - 1][:, 1] *= arg[1]
    elif kind == "load":                   # P and Q of the constant-impedance load at bus B (columns 0:2)
        u[grid.component_bus_indices.index(arg[0] - 1)][:, 0:2] *= arg[1]
    return u


def run_ida(grid, xs, us, th, V, t_end, dt_out=DT_REF):
    # torch.arange(0, T + 0.005, 0.005) overshoots to 10.005 for T = 10 and trips the simulator's own end-time assert,
    # so IDA is run on a 2.5 ms output grid (exact end point) and every second sample is kept (5 ms grid).
    res = SimulatorAssimulo(grid_model=grid, output_timestep_size=dt_out / 2).simulate_trajectory(
        time_end=t_end, component_state_list_initial=[x.clone() for x in xs],
        control_input_list=[c.clone() for c in us], theta_initial=th, V_initial=V)
    res = dict(res)
    res["time"] = res["time"][::2]
    res["theta"] = res["theta"][::2]
    res["V"] = res["V"][::2]
    res["component_states_list"] = [s[::2] for s in res["component_states_list"]]
    assert abs(res["time"][-1].item() - t_end) < 1e-9 and abs(res["time"][1].item() - dt_out) < 1e-9
    return res


_src = textwrap.dedent(inspect.getsource(_sd.SimulatorDistributed.update_voltage_parametrisation))

# (1) a per-iteration log list
_src = _src.replace(
    "    singular_value_list = list()\n",
    "    singular_value_list = list()\n    iter_log = list()\n", 1)
assert "iter_log = list()" in _src
# (2) per-iteration record, appended right after k_iteration += 1 (inside the while loop)
_log_code = (
    "        k_iteration += 1\n"
    "        _min_alpha = 1e-6\n"
    "        _exhausted = bool(alpha <= _min_alpha)\n"
    "        _alpha_used = alpha * 2.0 if _exhausted else alpha\n"
    "        iter_log.append(dict(\n"
    "            iteration=k_iteration,\n"
    "            alpha=float(_alpha_used),\n"
    "            line_search_exhausted=_exhausted,\n"
    "            residual_before=float(residual_norm_before_step),\n"
    "            residual_after=float(trial_residual_norm),\n"
    "            max_update_applied=float(max_variable_change),\n"
    "            max_update_full_step=float(torch.max(torch.abs(torch.hstack([u.flatten() for u in voltage_parametrisation_update_list_full]))).item()),\n"
    "            sv_min=sv_min, sv_max=sv_max, condition_number=condition_number,\n"
    "        ))\n"
)
_old = "        k_iteration += 1\n"
assert _src.count(_old) == 1
_src = _src.replace(_old, _log_code, 1)
# (3) expose the log in the step summary
_old = '            "singular_values": singular_value_list,\n'
assert _src.count(_old) == 1
_src = _src.replace(_old, _old + '            "iter_log": iter_log,\n', 1)

_ns = dict(vars(_sd))
exec(compile(_src, "<ch4 logged update_voltage_parametrisation>", "exec"), _ns)


class LoggedSimulatorDistributed(_sd.SimulatorDistributed):
    update_voltage_parametrisation = _ns["update_voltage_parametrisation"]


def make_pinnsim(grid, schemes, logged=True, h=H):
    cls = LoggedSimulatorDistributed if logged else _sd.SimulatorDistributed
    full = list(schemes) + [PredictorStatic] * (len(grid.components) - len(schemes))
    return cls(grid_model=grid, timestep_size=h, predictor_schemes=full, voltage_profile_order=2, n_extra_points=0,
               border_points=True, newton_damping_factor=0.0, newton_voltage_anchor_factor=0.0)


import numpy as np
from pinnsim.numerics.predictors.predictor_module import PredictorModule
from scipy.integrate import solve_ivp


class PredictorBDFExact(PredictorModule):
    FD_EPS = 1e-6

    def __repr__(self):
        return "BDFexact"

    def _solve(self, time, state, control_input, vp):
        x0 = state.reshape(-1, state.shape[-1])[0].detach().numpy()
        u = control_input.reshape(1, -1)[0:1].detach()
        vp = vp.reshape(1, -1)[0:1].detach()
        t_req = time[:, 0].detach().numpy()

        def rhs(t, x):
            th_, V_ = self.voltage_profile.get_voltage(time=torch.tensor([[t]]), voltage_parametrisation=vp)
            return self.component.update_function(time=torch.tensor([[t]]), state=torch.from_numpy(x).reshape(1, -1),
                                                  control_input=u, theta=th_, V=V_).numpy().flatten()

        t_eval = np.unique(np.concatenate([[0.0], t_req]))
        sol = solve_ivp(rhs, [0.0, float(t_eval[-1])], x0, method="BDF", t_eval=t_eval, rtol=1e-9, atol=1e-11)
        assert sol.success, sol.message
        return torch.tensor(sol.y[:, np.searchsorted(t_eval, t_req)].T)

    def predict_state(self, time, state, control_input, voltage_parametrisation):
        return self._solve(time, state, control_input, voltage_parametrisation)

    def predict_current_jacobian(self, time, state, control_input, voltage_parametrisation):
        vp0 = voltage_parametrisation.reshape(1, -1)[0:1].detach()
        I_D, I_Q = self.predict_current(time=time, state=state, control_input=control_input, voltage_parametrisation=vp0)
        dD, dQ = [], []
        for k in range(vp0.shape[1]):
            e = torch.zeros_like(vp0)
            e[0, k] = self.FD_EPS
            Dp, Qp = self.predict_current(time=time, state=state, control_input=control_input, voltage_parametrisation=vp0 + e)
            Dm, Qm = self.predict_current(time=time, state=state, control_input=control_input, voltage_parametrisation=vp0 - e)
            dD.append((Dp - Dm) / (2 * self.FD_EPS))
            dQ.append((Qp - Qm) / (2 * self.FD_EPS))
        return I_D.detach(), I_Q.detach(), torch.hstack(dD).detach(), torch.hstack(dQ).detach()
