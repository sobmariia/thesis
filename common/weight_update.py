"""
Weight (theta) update via backpropagation on the Bratu energy functional.

    J[u] = integral_{[0,1]^2} (1/2)(u_x^2 + u_y^2) - lambda * exp(u) dx dy
         ~= sum_{i,j} [(1/2)(u_x^2 + u_y^2) - lambda * exp(u)]_(x_i,y_j) * h^2

    L_bc = alpha_bc * sum_{(x,y) in dOmega} u^2 * h

The smoke-check entry point `train_weights_only` freezes the activation
grids sigma_{1,ij} and sigma_{2,i} so only the linear theta = {a_{ij},
w_{j,1}, w_{j,2}, b_j, d_i} parameters are updated.  The activation update
is handled by the Newton-on-EL solver in bratu/newton_el/.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim


# --------------------------------------------------------------------------
# Reuse BratuNet from forward.py
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_here = _os.path.dirname(_os.path.abspath(__file__))
_fwd  = _load("forward", _os.path.join(_here, "forward.py"))

BratuNet = _fwd.BratuNet
N_GRID   = _fwd.N_GRID
xs, ys   = _fwd.xs, _fwd.ys

device = torch.device("cpu")
torch.manual_seed(42)
np.random.seed(42)


# --------------------------------------------------------------------------
# Differentiable collocation-grid coordinates
#
# We need (a) X, Y as 2D tensors so the existing forward(X, Y) works, and
# (b) a single leaf tensor xy with requires_grad=True so torch.autograd.grad
# can compute u_x, u_y at every grid point in one shot.  The view() below
# keeps X, Y on the same autograd graph as xy.
# --------------------------------------------------------------------------

def make_xy_leaf(n_grid: int = N_GRID, dtype=torch.float32):
    xs_ = np.linspace(0.0, 1.0, n_grid)
    ys_ = np.linspace(0.0, 1.0, n_grid)
    Xn, Yn = np.meshgrid(xs_, ys_)
    xy_np = np.stack([Xn.ravel(), Yn.ravel()], axis=1)
    xy = torch.tensor(xy_np, dtype=dtype, device=device, requires_grad=True)
    X  = xy[:, 0].view(n_grid, n_grid)
    Y  = xy[:, 1].view(n_grid, n_grid)
    return xy, X, Y


# --------------------------------------------------------------------------
# Bratu energy functional + boundary penalty
# --------------------------------------------------------------------------

def bratu_energy_loss(
    net,
    xy:        torch.Tensor,
    X:         torch.Tensor,
    Y:         torch.Tensor,
    lam:       float,
    alpha_bc:  float = 100.0,
):
    """
    Returns (total_loss, J_value, bc_value, u_grid).

    The midpoint-rule quadrature uses h^2 = (1/(N-1))^2 in the interior and
    h = 1/(N-1) for the edge integral.  The Bratu energy functional has its
    minimiser at the lower (left) solution branch, so for small lambda the
    minimum of J + alpha_bc * BC is the smooth positive Bratu bump.
    """
    N = X.shape[0]
    h = 1.0 / (N - 1)

    # Forward.  u : (N, N).
    u = net(X, Y)

    # Gradients u_x, u_y at every collocation point via a single autograd call.
    u_flat = u.reshape(-1)
    ones   = torch.ones_like(u_flat)
    grads  = torch.autograd.grad(
        u_flat, xy, grad_outputs=ones, create_graph=True
    )[0]                                   # (N*N, 2)
    u_x = grads[:, 0].view(N, N)
    u_y = grads[:, 1].view(N, N)

    # Energy functional J ~ sum [ 0.5*(u_x^2 + u_y^2) - lam * exp(u) ] * h^2.
    # The -lam*exp(u) sign is the one whose Euler-Lagrange equation is the
    # actual Bratu PDE (-Δu = λ e^u).  With the +sign one would minimise
    # toward the trivial u=0 (which has J=lam) instead.
    energy_density = 0.5 * (u_x ** 2 + u_y ** 2) - lam * torch.exp(u)
    J = energy_density.sum() * h * h

    # Boundary penalty.  `boundary_indicator` is 1 on the four edges of
    # the (N, N) collocation grid and 0 in the interior.  With the sin·sin
    # prefactor B(x, y) in forward.py, u_θ is already exactly 0 at
    # every boundary grid index, so bc_term should evaluate to 0 in
    # practice; we keep the computation as a runtime sanity check that
    # the hard-BC construction is working.
    boundary_indicator = torch.zeros_like(u)
    boundary_indicator[0,    :] = 1.0
    boundary_indicator[-1,   :] = 1.0
    boundary_indicator[:,    0] = 1.0
    boundary_indicator[:,   -1] = 1.0
    bc_term = (boundary_indicator * u ** 2).sum() * h

    total = J + alpha_bc * bc_term
    return total, J, bc_term, u


# --------------------------------------------------------------------------
# Training driver — weight update only
# --------------------------------------------------------------------------

def train_weights_only(
    lam:        float = 1.0,
    n_steps:    int   = 200,
    lr:         float = 1e-3,
    alpha_bc:   float = 100.0,
    print_every:int   = 50,
):
    net = BratuNet(M=4, K=4).to(device)

    # Freeze the activation grids — this step updates theta only.
    for p in list(net.sigma1) + list(net.sigma2):
        p.requires_grad = False

    theta_params = [net.W, net.b, net.a, net.d]
    n_theta = sum(p.numel() for p in theta_params)
    n_act   = sum(p.numel() for p in list(net.sigma1) + list(net.sigma2))
    print(f"Trainable theta scalars: {n_theta}")
    print(f"Frozen activation scalars: {n_act}")
    print(f"lambda = {lam},  alpha_bc = {alpha_bc},  lr = {lr},  steps = {n_steps}\n")

    opt = optim.Adam(theta_params, lr=lr)

    xy, X, Y = make_xy_leaf()
    print(f"{'step':>5}  {'total':>10}  {'J':>10}  {'bc':>10}  {'u_max':>7}  {'u_mid':>7}")
    print("-" * 60)

    for step in range(1, n_steps + 1):
        opt.zero_grad()
        total, J, bc_term, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
        total.backward()
        opt.step()

        if step % print_every == 0 or step == 1:
            with torch.no_grad():
                u_max = u.max().item()
                u_mid = u[N_GRID // 2, N_GRID // 2].item()
            print(f"{step:5d}  {total.item():10.4e}  {J.item():10.4e}"
                  f"  {bc_term.item():10.4e}  {u_max:7.4f}  {u_mid:7.4f}")

    # Final solution snapshot
    with torch.no_grad():
        u_final = net(X, Y).detach().cpu().numpy()

    return net, u_final


# --------------------------------------------------------------------------
# Plot helper
# --------------------------------------------------------------------------

def plot_solution(u_grid: np.ndarray, lam: float, out_path: str):
    fig = plt.figure(figsize=(11, 4.2))

    ax0 = fig.add_subplot(1, 2, 1)
    im = ax0.imshow(
        u_grid, origin="lower", extent=(0, 1, 0, 1),
        cmap="viridis", aspect="equal",
    )
    ax0.set_title(rf"$u_\theta(x,y)$ at $\lambda={lam}$  (heatmap)")
    ax0.set_xlabel("x"); ax0.set_ylabel("y")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    Xm, Ym = np.meshgrid(np.linspace(0, 1, u_grid.shape[1]),
                         np.linspace(0, 1, u_grid.shape[0]))
    ax1.plot_surface(Xm, Ym, u_grid, cmap="viridis",
                     rstride=1, cstride=1, edgecolor="none")
    ax1.set_title(rf"$u_\theta$  surface")
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel(r"$u$")

    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\nSaved solution plot -> {out_path}")


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

if __name__ == "__main__":
    net, u_final = train_weights_only(
        lam=1.0, n_steps=200, lr=1e-3, alpha_bc=100.0, print_every=50,
    )

    print(f"\nFinal solution stats:")
    print(f"  u min : {u_final.min():+.6f}")
    print(f"  u max : {u_final.max():+.6f}")
    print(f"  u midpoint : {u_final[N_GRID//2, N_GRID//2]:+.6f}")
    # Boundary check (should be ~0 with alpha_bc penalty)
    bc_max = max(abs(u_final[0,:]).max(), abs(u_final[-1,:]).max(),
                 abs(u_final[:,0]).max(), abs(u_final[:,-1]).max())
    print(f"  max |u| on boundary: {bc_max:.4e}  (small = BC enforced)")

    plot_solution(u_final, lam=1.0, out_path="weight_update_lam1.png")