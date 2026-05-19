"""
Forward pass for the grid-activation Bratu network.

    u_theta(x,y) = sum_{i=1..M} sigma_{2,i}(
                       sum_{j=1..K} a_{ij} * sigma_{1,ij}(xi_j(x,y)) + d_i
                   )
        xi_j(x,y) = w_{j,1} x + w_{j,2} y + b_j         (depends on j only)

Reuses
------
*  BratuWeights from weight_init.py        (theta = {a, W, b, d})
*  eval_activation from activations.py    (linear-interp activation)

Architecture
------------
*  M outer neurons, K inner directions  ->  M*K inner activations
*  Each sigma_{1,ij}, sigma_{2,i} is its own nn.Parameter of shape (N_GRID_T,),
   stored in a ParameterList so PyTorch sees them all as separate trainables.
*  All activations share the same t_grid (knot positions), since the
   discretisation of the Euler-Lagrange ODE must be uniform.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import numpy as np
import torch
import torch.nn as nn

# --------------------------------------------------------------------------
# Load sibling common modules via importlib (no __init__.py in bratu/common/)
# --------------------------------------------------------------------------

def _load(name: str, path: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_here = _os.path.dirname(_os.path.abspath(__file__))
_init = _load("init_weights",  _os.path.join(_here, "weight_init.py"))
_acts = _load("activations",   _os.path.join(_here, "activations.py"))

BratuWeights            = _init.BratuWeights
eval_activation         = _acts.eval_activation
make_t_grid             = _acts.make_t_grid
make_sigma_grid_linear  = _acts.make_sigma_grid_linear
make_sigma_grid_tanh    = _acts.make_sigma_grid_tanh
N_GRID_T                = _acts.N_GRID_T
T_MIN                   = _acts.T_MIN
T_MAX                   = _acts.T_MAX

# Reuse the collocation grid from weight_init.py (50x50 over [0,1]^2).
N_GRID = _init.N_GRID
xs, ys = _init.xs, _init.ys
X_mesh = torch.tensor(_init.X_mesh, dtype=torch.float32)
Y_mesh = torch.tensor(_init.Y_mesh, dtype=torch.float32)

device = torch.device("cpu")
torch.manual_seed(42)
np.random.seed(42)


# --------------------------------------------------------------------------
# Network
# --------------------------------------------------------------------------

class BratuNet(BratuWeights):
    """
    Inherits the linear theta = {a, W, b, d} from BratuWeights and adds
    M*K inner + M outer grid-based activations.

    Forward signature
    -----------------
    forward(X, Y) where X and Y are (50, 50) tensors of the collocation
    grid coordinates; returns u of shape (50, 50).
    """

    def __init__(self, M: int = 16, K: int = 16,
                 n_grid_t: int = N_GRID_T,
                 t_min:    float = T_MIN,
                 t_max:    float = T_MAX):
        super().__init__(M=M, K=K)

        # Shared knot positions (buffer so it moves with the module but is
        # not a trainable Parameter).
        t_grid = make_t_grid(n=n_grid_t, t_min=t_min, t_max=t_max)
        self.register_buffer("t_grid", t_grid)

        # M*K inner activations sigma_{1,ij}.  Index convention: idx = i*K + j.
        # Each is its own nn.Parameter, initialised as tanh (range [-1, 1],
        # anti-symmetric).  Tanh gives both signs at init, which lets the
        # outer linear combination form richer features without first having
        # to learn negative weights.
        self.sigma1 = nn.ParameterList([
            make_sigma_grid_tanh(t_grid)
            for _ in range(M * K)
        ])

        # M outer activations sigma_{2,i}, initialised as identity-like
        # sigma(t) = t / T_MAX (range [-1, 1]).  No saturation ceiling, so
        # Adam can grow the slope past 1/T_MAX to reach the amplitudes
        # needed near the Bratu fold.
        self.sigma2 = nn.ParameterList([
            make_sigma_grid_linear(t_grid, t_max=t_max)
            for _ in range(M)
        ])

    def forward(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        X, Y : (50, 50) tensors of collocation-grid coordinates.

        Returns
        -------
        u : (50, 50) tensor.
        """
        if X.shape != Y.shape:
            raise ValueError(f"X {tuple(X.shape)} and Y {tuple(Y.shape)} must match")

        # ---- ξ_j(x,y) for each direction j -- shape (50, 50) per j --------
        # xi[j] = W[j,0] * X + W[j,1] * Y + b[j]
        xi_per_j = []
        for j in range(self.K):
            xi_j = self.W[j, 0] * X + self.W[j, 1] * Y + self.b[j]
            xi_per_j.append(xi_j)

        # ---- z_i(x,y) = sum_j a_{ij} * sigma_{1,ij}(ξ_j) + d_i -----------
        z_per_i = []
        for i in range(self.M):
            z_i = torch.full_like(X, fill_value=0.0)
            for j in range(self.K):
                idx     = i * self.K + j                          # ParameterList index
                sigma1  = self.sigma1[idx]                         # (N_GRID_T,)
                s1_val  = eval_activation(sigma1, self.t_grid, xi_per_j[j])   # (50, 50)
                z_i     = z_i + self.a[i, j] * s1_val
            z_i = z_i + self.d[i]
            z_per_i.append(z_i)

        # ---- u(x,y) = sum_i sigma_{2,i}(z_i) ------------------------------
        u = torch.zeros_like(X)
        for i in range(self.M):
            sigma2 = self.sigma2[i]                                # (N_GRID_T,)
            u = u + eval_activation(sigma2, self.t_grid, z_per_i[i])

        # B(x, y) = sin(πx) sin(πy) — Dirichlet prefactor that enforces
        # u_θ = 0 on the boundary by construction.  Distinct from the
        # boundary-indicator mask used in weight_update.py.
        B = torch.sin(torch.pi * X) * torch.sin(torch.pi * Y)
        return B * u


# --------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    M, K = 4, 4
    print(f"Building BratuNet  M={M}, K={K}, N_GRID_T={N_GRID_T}")
    net = BratuNet(M=M, K=K).to(device)

    # Parameter accounting --------------------------------------------------
    n_W   = net.W.numel()
    n_b   = net.b.numel()
    n_a   = net.a.numel()
    n_d   = net.d.numel()
    n_s1  = sum(p.numel() for p in net.sigma1)
    n_s2  = sum(p.numel() for p in net.sigma2)
    print(f"  weights : W={n_W}, b={n_b}, a={n_a}, d={n_d}  -> {n_W+n_b+n_a+n_d}")
    print(f"  σ_{{1,ij}}: {len(net.sigma1)} grids of {N_GRID_T} -> {n_s1}")
    print(f"  σ_{{2,i}} : {len(net.sigma2)} grids of {N_GRID_T} -> {n_s2}")
    print(f"  total trainable scalars: {sum(p.numel() for p in net.parameters())}")

    # ---- Forward pass on the 50x50 collocation grid ----
    print(f"\nForward pass on {N_GRID}x{N_GRID} grid:")
    print(f"  input  X shape: {tuple(X_mesh.shape)},  Y shape: {tuple(Y_mesh.shape)}")
    with torch.no_grad():
        u = net(X_mesh, Y_mesh)
    print(f"  output u shape: {tuple(u.shape)}")
    print(f"  u min : {u.min().item():+.6f}")
    print(f"  u max : {u.max().item():+.6f}")
    print(f"  u mean: {u.mean().item():+.6f}")
    print(f"  u(x*, y*) [midpoint]: {u[N_GRID//2, N_GRID//2].item():+.6f}")
    print(f"  ||u||_rms          : {torch.sqrt(torch.mean(u**2)).item():.6f}")

    # Sanity: σ_{1,ij} tanh-init -> [-1, 1]; σ_{2,i} linear-init ->
    # [-1, 1] (range of t/T_MAX with t_grid clamped to [T_MIN, T_MAX]).
    # Sum over i ∈ [-M, M] = [-4, 4] for M=4.
    assert tuple(u.shape) == (N_GRID, N_GRID), "Output shape mismatch"
    assert -M - 0.1 <= u.min().item() and u.max().item() <= M + 0.1, (
        f"u outside expected linear-init range: [{u.min().item()}, {u.max().item()}]"
    )
    print("\nForward pass looks sensible.")