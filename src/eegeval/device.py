"""Pick a device for EEGNet, and make it prove it computes what the CPU computes.

On Apple silicon the GPU (MPS) trains EEGNet several times faster than the
CPU. In torch 2.14 its grouped convolution also returns wrong values for
EEGNet's spatial layer on 64-channel input whenever the batch size is a
multiple of 32. Nothing raises. The training loss sits at ln 2 and the model
scores at chance, which looks exactly like a model with nothing to learn.

So no device is trusted on its name. ``place`` runs real batches through the
model on the CPU and on the device, forward and backward, and compares. If
they differ it swaps the spatial layer for the same maths written as a matrix
product, which the GPU gets right, and compares again. If they still differ
it trains on the CPU.

What this certifies: outputs and gradients agree at the probed batch sizes,
for freshly initialised weights. It is not a proof for every shape.
"""
from __future__ import annotations

import copy
import warnings

import torch

TOLERANCE = 1e-3      # round-off is about 1e-6 for outputs and 1e-5 for gradients; the known fault is 1e-2 and 1


def available_devices() -> list[str]:
    """Slowest to fastest."""
    devices = ["cpu"]
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        devices.append("mps")
    if torch.cuda.is_available():
        devices.append("cuda")
    return devices


def default_device() -> str:
    return available_devices()[-1]


class SpatialAsMatmul(torch.nn.Module):
    """EEGNet's depthwise spatial convolution as a matrix product: same weights, same output."""

    def __init__(self, conv: torch.nn.Module):
        super().__init__()
        self.conv = conv

    def forward(self, x: torch.Tensor) -> torch.Tensor:           # (batch, F1, channels, time)
        weight = self.conv.weight.view(x.shape[1], -1, x.shape[2])              # (F1, D, channels)
        return torch.einsum("bfct,fdc->bfdt", x, weight).flatten(1, 2).unsqueeze(2)


def device_gap(model: torch.nn.Module, probes: list[torch.Tensor], device: str) -> float:
    """Largest disagreement with the CPU over ``probes``: absolute for outputs, relative for the gradient.

    Same weights on both sides, eval mode (dropout would draw differently on each device). One probe
    per batch size the model will be run at, because a fault can depend on the batch size.
    """
    worst = 0.0
    for x in probes:
        outs, grads = [], []
        for where in ("cpu", device):
            net = copy.deepcopy(model).to(where).eval()
            out = net(x.to(where))
            out.square().mean().backward()
            outs.append(out.detach().cpu())
            grads.append(torch.cat([p.grad.flatten().cpu() for p in net.parameters() if p.grad is not None]))
        output_gap = (outs[0] - outs[1]).abs().max()
        gradient_gap = (grads[0] - grads[1]).norm() / (grads[0].norm() + 1e-12)
        worst = max(worst, float(output_gap), float(gradient_gap))
    return worst


def place(model: torch.nn.Module, probes: list[torch.Tensor], device: str) -> str:
    """Move ``model`` to ``device`` if it reproduces the CPU there. Returns the device actually used."""
    if device != "cpu" and device_gap(model, probes, device) > TOLERANCE:
        model.conv_spatial = SpatialAsMatmul(model.conv_spatial)
        if device_gap(model, probes, device) > TOLERANCE:
            warnings.warn(f"{device} does not reproduce the CPU's outputs and gradients; training on the CPU instead",
                          RuntimeWarning, stacklevel=2)
            device = "cpu"
    model.to(device)
    return device
