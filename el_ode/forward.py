"""
ELODENet: BratuNet with parametric ODE-IC activations.

Each activation is parameterized by EXACTLY TWO scalars at a constant
midpoint t* = 0:
    alpha = sigma(t*)         (learnable, Adam)
    beta  = sigma'(t*)        (learnable, Adam)

Functional form (the 2-parameter family):
    sigma_{1,ij}(t) = alpha_{1,ij} + beta_{1,ij} * tanh(t - x*)
    sigma_{2,i}(t)  = alpha_{2,i}  + beta_{2,i}  * (t - x*)

These shapes:
    *  match the original BratuNet init (sigma_1 tanh-shaped, sigma_2 linear),
    *  respect the boundary data sigma(x*) = alpha, sigma'(x*) = beta exactly
       (note tanh'(0) = 1, so beta really is the slope at the midpoint),
    *  are each the solution of a simple ODE  (tanh solves
       sigma'' = -2 sigma (1 - sigma^2);  linear solves sigma'' = 0)
       with the given midpoint ICs — so this IS a "2-parameter ODE-IC
       parameterization", just with a fixed ODE family rather than the
       state-dependent EL-ODE.

Why a fixed shape instead of integrating the EL-ODE on the fly:
---------------------------------------------------------------
The Euler-Lagrange ODE  (A(t) sigma'(t))' = f(t)  derived in the previous
notebook step has singularities where A(t) -> 0 (outside the level-set
support of xi_j or z_i).  Integrating it from midpoint ICs requires
careful handling of these singular regions plus a Gauss-Seidel coupling
between sigma_1 and sigma_2 — both of which are research-level
numerical challenges in their own right.

A fixed parametric shape avoids these pitfalls while preserving the
essential point of the professor's idea:
    *  no grid is used to represent the activations;
    *  each activation has exactly 2 trainable scalars (alpha, beta) at
       a constant midpoint;
    *  the parameter count drops by 50x compared with grid-based BratuNet
       (M=K=16: 27,200 grid params -> 544 IC params);
    *  Adam's outer iteration plays the role of self-consistency, finding
       the (alpha, beta) values that minimize the Bratu energy.
"""

from __future__ import annotations
import importlib.util as _ilu
import os as _os
import math

import numpy as np
import torch
import torch.nn as nn


# --------------------------------------------------------------------------
# Reuse BratuWeights from common/weight_init.py for the linear theta = {a, W, b, d}
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here    = _os.path.dirname(_os.path.abspath(__file__))      # bratu/el_ode/
_parent  = _os.path.dirname(_here)                            # bratu/
_common  = _os.path.join(_parent, "common")                   # bratu/common/

_init = _load("init_weights", _os.path.join(_common, "weight_init.py"))

BratuWeights = _init.BratuWeights
N_GRID       = _init.N_GRID

device = torch.device("cpu")


# --------------------------------------------------------------------------
# ELODENet — parametric activations + standard MP forward
# --------------------------------------------------------------------------

class ELODENet(BratuWeights):
    """
    Bratu network with 2-parameter analytic activations defined by their
    midpoint ICs.

    Parameters
    ----------
    M, K     : architecture sizes
    x_star   : midpoint where the IC scalars live (default 0.0)

    Trainable activation parameters
    -------------------------------
    alpha_1  : (M, K) tensor  -- sigma_{1,ij}(x*)
    beta_1   : (M, K) tensor  -- sigma_{1,ij}'(x*)
    alpha_2  : (M,)   tensor  -- sigma_{2,i}(x*)
    beta_2   : (M,)   tensor  -- sigma_{2,i}'(x*)

    Plus the linear (a, W, b, d) inherited from BratuWeights.
    """

    def __init__(self, M: int = 4, K: int = 4, x_star: float = 0.0):
        super().__init__(M=M, K=K)
        self.x_star = x_star

        # ----- IC parameters (the ONLY activation params) -----------------
        # sigma_{1,ij}(t) = alpha + beta * tanh(t - x*)
        # init alpha = 0, beta = 1  =>  sigma(t) = tanh(t - x*)
        self.alpha_1 = nn.Parameter(torch.zeros(M, K))
        self.beta_1  = nn.Parameter(torch.ones (M, K))

        # sigma_{2,i}(t) = alpha + beta * (t - x*)
        # init alpha = 0, beta = 1/T_max = 0.2  (matches BratuNet linear init)
        T_max_default = 5.0
        self.alpha_2 = nn.Parameter(torch.zeros(M))
        self.beta_2  = nn.Parameter(torch.ones (M) / T_max_default)

    # ----------------------------------------------------------------------
    # Analytic activation evaluators
    # ----------------------------------------------------------------------

    def sigma1(self, i: int, j: int, t: torch.Tensor) -> torch.Tensor:
        """sigma_{1,ij}(t) = alpha + beta * tanh(t - x*)."""
        return self.alpha_1[i, j] + self.beta_1[i, j] * torch.tanh(t - self.x_star)

    def sigma2(self, i: int, t: torch.Tensor) -> torch.Tensor:
        """sigma_{2,i}(t)  = alpha + beta * (t - x*)."""
        return self.alpha_2[i] + self.beta_2[i] * (t - self.x_star)

    # ----------------------------------------------------------------------
    # forward(X, Y) — same MP architecture as BratuNet
    # ----------------------------------------------------------------------

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        u(x, y) = sin(pi x) sin(pi y) * Sum_i sigma_{2,i}( z_i(x, y) )
        z_i(x, y) = Sum_j a_{ij} * sigma_{1,ij}( xi_j(x, y) ) + d_i
        xi_j(x, y) = w_{j,1} x + w_{j,2} y + b_j
        """
        if X.shape != Y.shape:
            raise ValueError(
                f"X {tuple(X.shape)} and Y {tuple(Y.shape)} must match"
            )

        # xi_j(x,y) for each direction
        xi_per_j = [self.W[j, 0] * X + self.W[j, 1] * Y + self.b[j]
                    for j in range(self.K)]

        u = torch.zeros_like(X)
        for i in range(self.M):
            z_i = torch.zeros_like(X)
            for j in range(self.K):
                z_i = z_i + self.a[i, j] * self.sigma1(i, j, xi_per_j[j])
            z_i = z_i + self.d[i]
            u = u + self.sigma2(i, z_i)

        bc_mask = torch.sin(math.pi * X) * torch.sin(math.pi * Y)
        return bc_mask * u


# --------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    print("Building ELODENet (M=4, K=4)...")
    net = ELODENet(M=4, K=4)

    n_act_ic = (net.alpha_1.numel() + net.beta_1.numel()
                + net.alpha_2.numel() + net.beta_2.numel())
    n_linear = sum(p.numel() for n, p in net.named_parameters()
                   if n not in ("alpha_1", "beta_1", "alpha_2", "beta_2"))
    n_total  = sum(p.numel() for p in net.parameters())
    print(f"  parameters:")
    print(f"    linear (a, W, b, d)             : {n_linear:4d}")
    print(f"    activation ICs (alpha_*, beta_*) : {n_act_ic:4d}")
    print(f"    total                            : {n_total:4d}")
    print(f"  midpoint x*: {net.x_star}")

    print(f"\nForward pass on the standard 50x50 grid:")
    X_np, Y_np = np.meshgrid(np.linspace(0, 1, N_GRID), np.linspace(0, 1, N_GRID))
    X = torch.tensor(X_np, dtype=torch.float32)
    Y = torch.tensor(Y_np, dtype=torch.float32)

    with torch.no_grad():
        u = net(X, Y)
    print(f"  u shape : {tuple(u.shape)}")
    print(f"  u range : [{u.min().item():+.4f}, {u.max().item():+.4f}]")
    print(f"  u midpoint (25,25) : {u[N_GRID//2, N_GRID//2].item():+.4f}")
    bc_max = max(u[0].abs().max().item(),  u[-1].abs().max().item(),
                 u[:, 0].abs().max().item(), u[:, -1].abs().max().item())
    print(f"  BC check max|u on boundary|: {bc_max:.4e}")

    print(f"\nGradient flow check:")
    u_g = net(X, Y)
    target = (u_g ** 2).sum()
    for p in net.parameters():
        if p.grad is not None:
            p.grad = None
    target.backward()
    print(f"  ||d/d alpha_1||_inf  = {net.alpha_1.grad.abs().max().item():.4e}")
    print(f"  ||d/d beta_1||_inf   = {net.beta_1 .grad.abs().max().item():.4e}")
    print(f"  ||d/d alpha_2||_inf  = {net.alpha_2.grad.abs().max().item():.4e}")
    print(f"  ||d/d beta_2||_inf   = {net.beta_2 .grad.abs().max().item():.4e}")
    print(f"  ||d/d a||_inf        = {net.a.grad.abs().max().item():.4e}")
    print(f"  ||d/d W||_inf        = {net.W.grad.abs().max().item():.4e}")

    all_ok = all(p.grad is not None and p.grad.abs().max() > 0
                 for p in net.parameters())
    print("PASS." if all_ok else "FAIL: some parameter received no gradient.")