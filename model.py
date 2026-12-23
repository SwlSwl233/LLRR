"""LRR, LLRR, and LLRR-PWC from Algorithms 1–3."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class SingularValueThreshold(torch.autograd.Function):
    """Spectral derivative with finite limits for repeated singular values."""

    @staticmethod
    def forward(ctx, matrix, threshold):
        u, s, vh = torch.linalg.svd(matrix, full_matrices=False)
        active = s > threshold
        shrunk = (s - threshold).clamp_min(0)
        ctx.save_for_backward(u, s, vh, shrunk, active)
        return (u * shrunk.unsqueeze(-2)) @ vh

    @staticmethod
    def backward(ctx, grad):
        u, s, vh, shrunk, active = ctx.saved_tensors
        v = vh.mT
        projected = u.mT @ grad @ v
        symmetric = 0.5 * (projected + projected.mT)
        antisymmetric = 0.5 * (projected - projected.mT)
        delta = s.unsqueeze(-1) - s.unsqueeze(-2)
        total = s.unsqueeze(-1) + s.unsqueeze(-2)
        active = active.to(s.dtype)
        close = delta.abs() <= torch.finfo(s.dtype).eps * s.amax(-1)[..., None, None]
        slope = torch.where(close, (active.unsqueeze(-1) + active.unsqueeze(-2)) * 0.5,
                            (shrunk.unsqueeze(-1) - shrunk.unsqueeze(-2)) / torch.where(close, 1, delta))
        tiny = torch.finfo(s.dtype).tiny
        rotation = (shrunk.unsqueeze(-1) + shrunk.unsqueeze(-2)) / total.clamp_min(tiny)
        ratio = (shrunk / s.clamp_min(tiny)).unsqueeze(-2)
        result = u @ (slope * symmetric + rotation * antisymmetric) @ vh
        # Orthogonal complements for rectangular matrices.
        if grad.shape[-2] > grad.shape[-1]:
            result = result + ((grad @ v - u @ projected) * ratio) @ vh
        elif grad.shape[-1] > grad.shape[-2]:
            result = result + (u * ratio) @ (u.mT @ grad - projected @ vh)
        threshold_grad = -(projected.diagonal(dim1=-2, dim2=-1) * active).sum()
        return result, threshold_grad


def svt(matrix, threshold):
    return SingularValueThreshold.apply(matrix, torch.as_tensor(threshold, dtype=matrix.dtype, device=matrix.device))


def inverse_softplus(value):
    return math.log(math.expm1(value))


def lrr_trace(a, y, lam, iterations, tolerance=0.0):
    """Algorithm 1, with the usual stop when the iterate change is small."""
    step = 1 / torch.linalg.matrix_norm(a, ord=2).square()
    x = y.new_zeros((*y.shape[:-2], a.shape[1], y.shape[-1]))
    values = []
    for _ in range(iterations):
        updated = svt(x + step * (a.mT @ (y - a @ x)), lam * step)
        values.append(updated)
        if tolerance > 0 and torch.linalg.vector_norm(updated - x) <= tolerance:
            break
        x = updated
    return values


class Unrolled(nn.Module):
    def __init__(self, a, depth, method, threshold=0.05, nu=0.01):
        super().__init__()
        self.depth, self.method, self.nu = depth, method, nu
        self.register_buffer("a", a)
        p = a.shape[1]
        identity = torch.eye(p, device=a.device, dtype=a.dtype)
        self.register_buffer("identity", identity)
        step = 1 / torch.linalg.matrix_norm(a, ord=2).square()
        w2 = step * a.mT
        if method == "pwc-constrained":
            u, s, vh = torch.linalg.svd(a, full_matrices=False)
            keep = s > (s.max() * max(a.shape) * torch.finfo(s.dtype).eps)
            self.register_buffer("right", vh[keep].mT)
            self.register_buffer("inverse_left", u[:, keep].mT / s[keep, None])
            self.weights = nn.Parameter(a.new_zeros(depth, int(keep.sum())))
        else:
            self.weights = nn.Parameter(w2.repeat(depth, 1, 1))
        if method in ("llrr", "llrr-fixed", "lista"):
            self.w1 = nn.Parameter((identity - w2 @ a).repeat(depth, 1, 1))
        if method == "llrr-fixed":
            self.register_buffer("fixed_threshold", a.new_full((depth,), threshold))
        else:
            self.threshold_logits = nn.Parameter(a.new_full((depth,), inverse_softplus(threshold)))

    def thresholds(self):
        return self.fixed_threshold if self.method == "llrr-fixed" else F.softplus(self.threshold_logits)

    def weights_at(self, layer):
        if self.method == "pwc-constrained":
            gains = 1 - self.nu * self.weights[layer].sigmoid()
            return (self.right * gains) @ self.inverse_left
        return self.weights[layer]

    def forward(self, y):
        x = y.new_zeros((*y.shape[:-2], self.a.shape[1], y.shape[-1]))
        values = []
        for layer, threshold in enumerate(self.thresholds()):
            w2 = self.weights_at(layer)
            if self.method in ("llrr", "llrr-fixed", "lista"):
                z = self.w1[layer] @ x + w2 @ y
            else:
                z = x + w2 @ (y - self.a @ x)
            if self.method == "lista":
                x = z.sign() * (z.abs() - threshold).clamp_min(0)
            else:
                x = svt(z, threshold)
            values.append(x)
        return values

    @torch.no_grad()
    def diagnostics(self):
        thresholds = self.thresholds().tolist()
        if self.method in ("llrr", "llrr-fixed", "lista"):
            coupling = torch.linalg.matrix_norm(self.identity - self.w1 - self.weights @ self.a).tolist()
        else:
            coupling = [0.0] * self.depth
        result = {"threshold": thresholds, "coupling_residual": coupling,
                  "trainable_parameters": sum(p.numel() for p in self.parameters())}
        if self.method == "pwc-constrained":
            basis = self.right
            diagonals, off_diagonals = [], []
            for layer in range(self.depth):
                expressed = basis.mT @ self.weights_at(layer) @ self.a @ basis
                diagonal = expressed.diagonal()
                diagonals.append(diagonal.tolist())
                off_diagonals.append(float((expressed - diagonal.diag()).abs().max()))
            result.update(active_diagonal=diagonals, max_active_off_diagonal=off_diagonals)
        return result


@torch.no_grad()
def theorem_trace(a, y, rank, operator_bound, noise_nuclear_bound, depth, nu):
    """A specific W in Definition 5 and a conservative Appendix F schedule."""
    u, s, vh = torch.linalg.svd(a, full_matrices=False)
    keep = s > s.max() * max(a.shape) * torch.finfo(s.dtype).eps
    w = (1 - nu / 2) * vh[keep].mT @ (u[:, keep].mT / s[keep, None])
    cw = float(torch.linalg.matrix_norm(w, ord=2))
    beta = nu * math.sqrt(a.shape[1])
    contraction = (rank + 1) * beta
    if not 0 < contraction < 1:
        raise ValueError("theorem mode requires 0 < nu * sqrt(p) * (rank + 1) < 1")
    x = y.new_zeros((*y.shape[:-2], a.shape[1], y.shape[-1]))
    bound = rank * operator_bound
    values, bounds, thresholds = [], [], []
    for _ in range(depth):
        theta = beta * bound + cw * noise_nuclear_bound
        x = svt(x + w @ (y - a @ x), theta)
        bound = contraction * bound + 2 * rank * cw * noise_nuclear_bound
        values.append(x)
        thresholds.append(theta)
        bounds.append(bound)
    return values, bounds, thresholds

