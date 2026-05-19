"""
Weight initialisation for the Maiorov-Pinkus Bratu network.

Architecture (no activations yet — those live in `activations.py`):

    u_theta(x,y) = sum_{i=1..M} sigma_{2,i}( sum_{j=1..K} a_{ij} sigma_{1,ij}(xi_j) + d_i )
        xi_j(x,y) = w_{j,1} x + w_{j,2} y + b_j

This module exposes:
  * the collocation grid (N_GRID, xs, ys, X_mesh, Y_mesh)
  * the linear theta = {a_{ij}, w_{j,1}, w_{j,2}, b_j, d_i} parameters as
    `BratuWeights`, an nn.Module without activations.
"""

from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn

device = torch.device("cpu")
torch.manual_seed(42)
np.random.seed(42)


# --------------------------------------------------------------------------
# Collocation grid
# --------------------------------------------------------------------------

N_GRID  = 50
xs      = np.linspace(0.0, 1.0, N_GRID)
ys      = np.linspace(0.0, 1.0, N_GRID)
X_mesh, Y_mesh = np.meshgrid(xs, ys)


# --------------------------------------------------------------------------
# Weight parameters only (no activations)
# --------------------------------------------------------------------------

class BratuWeights(nn.Module):
    """
    Linear theta parameters of the architecture.

    Parameters
    ----------
    M : int  - number of outer neurons (i index)
    K : int  - number of inner / direction neurons (j index)

    Tensors
    -------
    W : (K, 2)  rows are (w_{j,1}, w_{j,2}) for j = 1..K
    b : (K,)    direction biases b_j
    a : (M, K)  combination weights a_{ij}
    d : (M,)    outer biases d_i
    """

    def __init__(self, M: int = 16, K: int = 16):
        super().__init__()
        self.M = M
        self.K = K

        # Wider init: each xi_j(x,y) = w*x + w*y + b should span a useful chunk
        # of the activation t-grid [-5, 5] for (x, y) in [0,1]^2.  With std=2.0
        # the level curves of xi_j cover most of the t-grid, so A(t) has many
        # nonzero entries and the EL ODE is well-posed on every direction.
        self.W = nn.Parameter(2.0 * torch.randn(K, 2))   # w_{j,1}, w_{j,2}
        self.b = nn.Parameter(2.0 * torch.randn(K))      # b_j

        # 1/sqrt(K) keeps z_i = sum_j a_{ij} * (...) order-1 at init.
        self.a = nn.Parameter(torch.randn(M, K) / math.sqrt(K))   # a_{ij}
        self.d = nn.Parameter(0.1 * torch.randn(M))               # d_i


# --------------------------------------------------------------------------
# Smoke check
# --------------------------------------------------------------------------

if __name__ == "__main__":
    M, K = 4, 4
    print(f"Initialising weights for M={M}, K={K}")
    dx = 1.0 / (N_GRID - 1)
    print(f"Collocation grid: {N_GRID}x{N_GRID}, dx={dx:.4f}")
    print()

    w = BratuWeights(M=M, K=K).to(device)

    print("Parameter shapes:")
    print(f"  W shape  = {tuple(w.W.shape)}   (rows: w_j,1 & w_j,2)")
    print(f"  b shape  = {tuple(w.b.shape)}     (direction biases b_j)")
    print(f"  a shape  = {tuple(w.a.shape)}   (combination weights a_ij)")
    print(f"  d shape  = {tuple(w.d.shape)}     (outer biases d_i)")
    print()

    expected = K * 2 + K + M * K + M
    actual   = sum(p.numel() for p in w.parameters())
    print(f"Total trainable scalars: {actual}  (expected {expected})")
    assert actual == expected, "Parameter count mismatch."

    for name, p in w.named_parameters():
        assert p.requires_grad, f"{name} should require grad"
    print("All theta tensors have requires_grad=True.")
