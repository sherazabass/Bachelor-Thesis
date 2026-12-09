import torch


class LossNormedState(torch.nn.Module):
    def __init__(self, component_model=None, scale_to_norm=None, state_weight=None):
        """
        scale_to_norm: optional scale, e.g. component_model.scale_to_norm_residual
        for the physics loss. Defaults to component_model.scale_to_norm.

        state_weight: optional (1, n_states) extra weight per state, on top of
        scale_to_norm. scale_to_norm only equalises the size of the states;
        state_weight gives chosen states more emphasis. None: no extra weight.
        """
        super(LossNormedState, self).__init__()
        # Buffers, so .to(device) moves them for GPU training. state_weight
        # may be None.
        self.register_buffer(
            "scale_to_norm",
            scale_to_norm
            if scale_to_norm is not None
            else component_model.scale_to_norm,
            persistent=False,
        )
        self.register_buffer("state_weight", state_weight, persistent=False)

    def forward(self, inputs, targets, row_weight=None):
        """
        row_weight: optional (N, 1) weight per row, applied before averaging.
        The mean still divides by N, so a row with weight below 1 really
        contributes less. None: no row weighting.
        """
        loss_full = (inputs - targets) * self.scale_to_norm
        if self.state_weight is not None:
            # sqrt so that, after the squared L2 norm below, each state's
            # contribution is scaled by state_weight itself (not its sqrt).
            loss_full = loss_full * torch.sqrt(self.state_weight)
        loss_point_wise = torch.square(
            torch.linalg.norm(loss_full, ord=2, dim=1, keepdim=True)
        )
        if row_weight is not None:
            loss_point_wise = loss_point_wise * row_weight
        loss = torch.mean(loss_point_wise)
        return loss
