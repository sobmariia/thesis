"""
Alternating Adam (theta) + Newton-EL (sigma_{1,ij}) loop.

Per outer iteration:
    1. n_adam Adam steps on theta = {a, W, b, d}, with all activation grids
       frozen.   Loss = bratu_energy_loss from weight_update.py.
    2. For each (i, j): solve the EL ODE for sigma_{1,ij} via solve_EL_sigma1
       from el_solve.py (with damping so the Newton step does not overshoot),
       copy the result back into net.sigma1[i*K + j].
    3. For each i: solve the EL ODE for sigma_{2,i} via solve_EL_sigma2
       from solve_sigma2.py, with the same adaptive damping scheme.
    4. Re-evaluate the energy and print outer-step diagnostics.

After the loop, plot u_theta on the 50x50 grid and report u.min/max/mid.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.optim as optim


# --------------------------------------------------------------------------
# Reuse previous-step modules
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_here   = _os.path.dirname(_os.path.abspath(__file__))   # bratu/newton_el/
_parent = _os.path.dirname(_here)                        # bratu/
_common = _os.path.join(_parent, "common")               # bratu/common/
_fwd  = _load("forward",         _os.path.join(_common, "forward.py"))
_wu   = _load("weight_update",   _os.path.join(_common, "weight_update.py"))
_els  = _load("els",             _os.path.join(_here,   "el_solve.py"))
_els2 = _load("els2",            _os.path.join(_here,   "solve_sigma2.py"))

BratuNet           = _fwd.BratuNet
N_GRID             = _fwd.N_GRID
make_xy_leaf       = _wu.make_xy_leaf
bratu_energy_loss  = _wu.bratu_energy_loss
solve_EL_sigma1    = _els.solve_EL_sigma1
solve_EL_sigma2    = _els2.solve_EL_sigma2

device = torch.device("cpu")


# --------------------------------------------------------------------------
# Alternating loop
# --------------------------------------------------------------------------

def _adaptive_damping(delta: np.ndarray, cap: float = 0.1) -> float:
    """Adaptive damping for a Newton step.

    Returns 1.0 (full Newton step) when max|delta| <= cap, otherwise
    scales down to cap / max|delta| so that ||damp * delta||_inf = cap.

    This keeps the actual update bounded by `cap` while not damping
    already-small steps — the previous form min(cap, cap/m) capped every
    step at `cap` even when the raw delta was tiny, slowing convergence.
    """
    m = float(np.abs(delta).max())
    return min(1.0, cap / max(m, 1e-8))


def alternating_loop(
    net,
    lam:        float,
    n_outer:    int   = 5,
    n_adam:     int   = 200,
    lr:         float = 1e-3,
    alpha_bc:   float = 100.0,
    A_thresh:   float = 1e-6,
    verbose:    bool  = True,
    return_history: bool = False,
):
    """
    Run the alternating loop and return the final u_theta (50x50 numpy).

    If `return_history=True`, returns (u_final, theta_loss_history) where
    theta_loss_history is a list of `total` losses recorded right after
    each Adam phase — used by the continuation driver to decide whether
    to budget more outer iterations.
    """
    xy, X, Y = make_xy_leaf()
    t_grid   = net.t_grid
    M, K     = net.M, net.K

    if verbose:
        print(f"alternating_loop: lam={lam}, n_outer={n_outer}, n_adam={n_adam}, "
              f"adaptive damping (||Δσ||_inf <= 0.1), A_thresh={A_thresh}")
        print(f"{'outer':>5}  {'phase':>8}  {'total':>12}  {'J':>12}  "
              f"{'bc':>10}  {'u_max':>7}  {'u_mid':>7}  {'max|Δσ|':>11}")
        print("-" * 92)

    theta_loss_history: list[float] = []

    for outer in range(1, n_outer + 1):
        # ---- Phase 1: Adam on theta, activations frozen ------------------
        for p in list(net.sigma1) + list(net.sigma2):
            p.requires_grad = False
        for p in (net.W, net.b, net.a, net.d):
            p.requires_grad = True

        opt = optim.Adam([net.W, net.b, net.a, net.d], lr=lr)
        for _ in range(n_adam):
            opt.zero_grad()
            total, J, bc, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
            total.backward()
            opt.step()

        total, J, bc, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
        theta_loss_history.append(total.item())
        if verbose:
            print(f"{outer:5d}  {'theta':>8}  {total.item():12.4e}  {J.item():12.4e}"
                  f"  {bc.item():10.3e}  {u.max().item():+7.3f}  "
                  f"{u[N_GRID//2, N_GRID//2].item():+7.3f}  {'-':>11}")

        # ---- Phase 2: EL update for each sigma_{1,ij} --------------------
        # Adaptive damping: each update is scaled so ||sigma_new - sigma_old||_inf
        # never exceeds the cap (default 0.1).  We run the raw solve with
        # damping=1.0 inside solve_EL_sigma1, then damp here using the actual
        # delta — full Newton step when the raw delta is already <= cap.
        max_delta_s1 = 0.0
        for i in range(M):
            for j in range(K):
                sigma_old = net.sigma1[i * K + j].detach().cpu().numpy().copy().astype(np.float64)
                sigma_raw = solve_EL_sigma1(
                    i, j, net, t_grid,
                    lam=lam, A_thresh=A_thresh, damping=1.0,
                ).numpy().astype(np.float64)
                delta = sigma_raw - sigma_old
                damp = _adaptive_damping(delta)
                sigma_new = sigma_old + damp * delta
                with torch.no_grad():
                    net.sigma1[i * K + j].data.copy_(
                        torch.from_numpy(sigma_new).to(t_grid.dtype)
                    )
                d = float(np.abs(sigma_new - sigma_old).max())
                if d > max_delta_s1:
                    max_delta_s1 = d

        total, J, bc, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
        if verbose:
            print(f"{outer:5d}  {'sigma1':>8}  {total.item():12.4e}  {J.item():12.4e}"
                  f"  {bc.item():10.3e}  {u.max().item():+7.3f}  "
                  f"{u[N_GRID//2, N_GRID//2].item():+7.3f}  {max_delta_s1:11.3e}")

        # ---- Phase 3: EL update for each sigma_{2,i} ---------------------
        # Same adaptive damping as the sigma_1 phase, with curved level sets
        # of z_i found by marching squares (see solve_sigma2.py).
        max_delta_s2 = 0.0
        for i in range(M):
            sigma2_old = net.sigma2[i].detach().cpu().numpy().copy().astype(np.float64)
            sigma2_raw = solve_EL_sigma2(
                i, net, t_grid, lam=lam, A_thresh=A_thresh,
            ).numpy().astype(np.float64)
            delta = sigma2_raw - sigma2_old
            damp = _adaptive_damping(delta)
            sigma2_new = sigma2_old + damp * delta
            with torch.no_grad():
                net.sigma2[i].data.copy_(
                    torch.from_numpy(sigma2_new).to(t_grid.dtype)
                )
            d = float(np.abs(sigma2_new - sigma2_old).max())
            if d > max_delta_s2:
                max_delta_s2 = d

        total, J, bc, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
        if verbose:
            print(f"{outer:5d}  {'sigma2':>8}  {total.item():12.4e}  {J.item():12.4e}"
                  f"  {bc.item():10.3e}  {u.max().item():+7.3f}  "
                  f"{u[N_GRID//2, N_GRID//2].item():+7.3f}  {max_delta_s2:11.3e}")

    with torch.no_grad():
        u_final = net(X, Y).detach().cpu().numpy()

    if return_history:
        return u_final, theta_loss_history
    return u_final


# --------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------

def plot_u(u: np.ndarray, lam: float, out_path: str):
    fig = plt.figure(figsize=(11, 4.4))
    ax0 = fig.add_subplot(1, 2, 1)
    im = ax0.imshow(u, origin="lower", extent=(0, 1, 0, 1),
                    cmap="viridis", aspect="equal")
    ax0.set_title(rf"$u_\theta(x,y)$ at $\lambda={lam}$")
    ax0.set_xlabel("x"); ax0.set_ylabel("y")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    ax1 = fig.add_subplot(1, 2, 2, projection="3d")
    Xm, Ym = np.meshgrid(np.linspace(0, 1, u.shape[1]),
                         np.linspace(0, 1, u.shape[0]))
    ax1.plot_surface(Xm, Ym, u, cmap="viridis",
                     rstride=1, cstride=1, edgecolor="none")
    ax1.set_title(r"$u_\theta$  surface")
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel("u")
    plt.tight_layout()
    plt.savefig(out_path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    net  = BratuNet(M=4, K=4).to(device)
    u    = alternating_loop(net, lam=1.0, n_outer=5, n_adam=200)

    print("\nFinal u_theta:")
    print(f"  u.min()    : {u.min():+.6f}")
    print(f"  u.max()    : {u.max():+.6f}")
    print(f"  u[25, 25]  : {u[25, 25]:+.6f}")

    plot_u(u, lam=1.0, out_path="05d_newton_loop.png")
    print("\nSaved -> 05d_newton_loop.png")