import math

import pinnsim
import torch
from matplotlib import pyplot as plt


class GridTrajectoryPlot:
    # Component types with a rotor angle followed by a rotor speed state
    # (as in SimulationResult._SWING_STATE_TYPES).
    _SWING_STATE_TYPES = {"Generator", "SM9"}

    # Factor converting 'omega' into a frequency deviation in Hz:
    #   - GeneratorModel: omega is per unit, so multiply by the nominal
    #     frequency.
    #   - SM9Model: omega is in rad/s, so divide by 2*pi.
    _OMEGA_TO_HZ_FACTOR = {
        "Generator": float(pinnsim.f_0_Hz),
        "SM9": 1.0 / (2 * math.pi),
    }

    # Colours per machine, used only with color_by_component. They avoid the
    # black and red used for exact and PINNSim in the default mode.
    _COMPONENT_COLORS = [
        "#1f77b4",
        "#ff7f0e",
        "#2ca02c",
        "#9467bd",
        "#8c564b",
        "#17becf",
    ]

    def __init__(self, grid_model, color_by_component=False):
        """
        color_by_component: if False (default), every trace uses `line_style`.
        If True, the rotor-angle and frequency panels give each machine its
        own colour and keep the dash pattern of `line_style`, so solid and
        dashed curves of one colour are the two solvers for one machine. The
        bus panels keep `line_style`. Call add_swing_legend() afterwards to
        draw the legend.
        """
        super(GridTrajectoryPlot, self).__init__()

        self.grid_model = grid_model
        self.color_by_component = color_by_component
        self._swing_labels_drawn = False

        self.fig, self.axs = plt.subplots(nrows=4, ncols=1, sharex="all", squeeze=True)

        self.axs[0].set_ylabel(r"$\delta_i - \theta_i$ [deg]")
        self.axs[1].set_ylabel(r"$\Delta \omega_i$ [Hz]")
        self.axs[2].set_ylabel(r"$\theta_i - \theta_1$ [deg]")
        self.axs[3].set_ylabel(r"$V_i$ [p.u.]")
        self.axs[3].set_xlabel(r"Time [s]")

    @staticmethod
    def _dash_pattern(line_style):
        """
        Return only the dash pattern of a format string such as "-k" or
        "--r", so the colour can be replaced. "--" is checked before "-".
        """
        for pattern in ("--", "-.", ":", "-"):
            if line_style.startswith(pattern):
                return pattern
        return "-"

    def _swing_style(self, line_style, swing_order, component, component_bus):
        """
        Return ((positional_args, keyword_args), label) for one machine's
        trace. In default mode the format string is used as given. With
        color_by_component the colour comes from the machine, and the first
        pass adds the legend labels.
        """
        if not self.color_by_component:
            return ((line_style,), {}), None

        color = self._COMPONENT_COLORS[swing_order % len(self._COMPONENT_COLORS)]
        kwargs = {"linestyle": self._dash_pattern(line_style), "color": color}

        if self._swing_labels_drawn:
            return ((), kwargs), None

        name = component.generator_config.get(
            "generator_name", component.component_type
        )
        return ((), kwargs), f"{name} (bus {component_bus + 1})"

    def add_swing_legend(self, **kwargs):
        """
        Draw the machine legend on the rotor-angle panel. Does nothing
        unless color_by_component is on.
        """
        if not self.color_by_component:
            return
        handles, labels = self.axs[0].get_legend_handles_labels()
        if handles:
            self.axs[0].legend(
                handles, labels, **{"fontsize": 7, "loc": "best", **kwargs}
            )

    def add_results(self, results_data, line_style="-k"):
        # Rotor angle and frequency are only plotted for machines with a
        # swing equation (GeneratorModel, SM9Model), not for the GFM. The
        # column comes from each component's delta_index, because it differs
        # between the models.
        swing_order = 0
        for component_result, component, component_bus in zip(
            results_data["component_states_list"],
            self.grid_model.components,
            self.grid_model.component_bus_indices,
        ):
            if component.component_type not in self._SWING_STATE_TYPES:
                continue
            angle_index = component.delta_index
            omega_index = component.delta_index + 1

            style_args, label = self._swing_style(
                line_style, swing_order, component, component_bus
            )
            swing_order += 1

            self.axs[0].plot(
                results_data["time"][:, 0],
                torch.rad2deg(
                    component_result[:, angle_index]
                    - results_data["theta"][:, component_bus]
                ),
                *style_args[0],
                **style_args[1],
                label=label,
            )

            self.axs[1].plot(
                results_data["time"][:, 0],
                component_result[:, omega_index]
                * self._OMEGA_TO_HZ_FACTOR[component.component_type],
                *style_args[0],
                **style_args[1],
            )

        if self.color_by_component:
            self._swing_labels_drawn = True

        for result_series in results_data["theta"].T:
            self.axs[2].plot(
                results_data["time"][:, 0],
                torch.rad2deg(result_series - results_data["theta"][:, 0]),
                line_style,
            )

        for result_series in results_data["V"].T:
            self.axs[3].plot(results_data["time"][:, 0], result_series, line_style)

        pass

    def show_plot(self, time_end):

        self.axs[3].set_xlim([0.0, time_end])

        self.fig.show()
