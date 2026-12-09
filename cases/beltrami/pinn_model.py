"""Beltrami network and the three-dimensional Navier–Stokes residual."""

import torch
from torch import nn

from config import HIDDEN_LAYERS, HIDDEN_WIDTH


class PINN(nn.Module):
    def __init__(self):
        super().__init__()
        self.base = nn.Sequential()
        widths = [4] + [HIDDEN_WIDTH] * HIDDEN_LAYERS + [4]
        for layer, (n_in, n_out) in enumerate(zip(widths, widths[1:])):
            self.base.add_module(f"{layer}linear", nn.Linear(n_in, n_out))
            if layer < HIDDEN_LAYERS:
                self.base.add_module(f"{layer}Act", nn.Tanh())
        for layer in self.base:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_normal_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, coordinates):
        return self.base(coordinates)


def derivative(value, coordinates):
    return torch.autograd.grad(value.sum(), coordinates, create_graph=True)[0]


def equation_loss(model, coordinates, mean, scale, dmean, dscale):
    """Apply the chain rule and evaluate the physical NS residual (Re=1)."""
    coordinates = coordinates.detach().requires_grad_(True)
    prediction = model(coordinates)
    spatial_scale = scale[:, :3]
    time_scale = scale[:, 3]
    velocity = prediction[:, :3] * scale[:, 4:7] + mean[:, 4:7]
    pressure_gradient = derivative(prediction[:, 3], coordinates)[:, :3]
    pressure_gradient = pressure_gradient * scale[:, 7:8] / spatial_scale

    momentum = []
    divergence = torch.zeros_like(prediction[:, 0])
    for component in range(3):
        field = prediction[:, component]
        gradient = derivative(field, coordinates)
        field_scale = scale[:, 4 + component]
        spatial_gradient = gradient[:, :3] * field_scale[:, None] / spatial_scale
        # The moving scale and mean contribute to the physical time derivative.
        time_derivative = (
            gradient[:, 3] * field_scale / time_scale
            + field * dscale[:, component]
            + dmean[:, component]
        )
        laplacian = sum(
            derivative(gradient[:, axis], coordinates)[:, axis]
            * field_scale
            / scale[:, axis].square()
            for axis in range(3)
        )
        convection = (velocity * spatial_gradient).sum(dim=1)
        momentum.append(time_derivative + convection + pressure_gradient[:, component] - laplacian)
        divergence = divergence + spatial_gradient[:, component]

    return sum(residual.square().mean() for residual in (*momentum, divergence))
