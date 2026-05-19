"""
Euler-Lagrange ODE for sigma_{2,i}.

The outer activation sigma_{2,i} takes argument
    z_i(x, y) = sum_j a_{ij} * sigma_{1,ij}(xi_j(x, y)) + d_i,
which is nonlinear in (x, y).  Its level curves {z_i = t} are curved
contours, not straight segments, so we extract them numerically via
skimage.measure.find_contours on the 50x50 collocation grid.

Rigorous EL coefficients (using the actual model)
-------------------------------------------------
The ansatz is u(x,y) = B(x,y) * sum_i sigma_{2,i}(z_i) with
B(x,y) = sin(pi*x) * sin(pi*y).  Variation of J = (1/2) integral |grad u|^2
- lambda integral exp(u) with respect to sigma_{2,i}(t) gives

    delta u           = B * eta(z_i),
    nabla(delta u)    = nabla B * eta + B * eta'(z_i) * nabla z_i.

The eta'-coefficient of (1/2)|grad u|^2 contains
    B^2 * sigma_{2,i}'(z_i) * |nabla z_i|^2
and after co-area transform on the level set z_i = t (with |nabla z_i|
varying along the level curve, dividing once) the conservation-law
quadratic coefficient becomes

    A(t)  =  integral_{z_i = t}  B(x,y)^2 * |nabla z_i(x,y)|  ds.

The source -lambda integral exp(u) similarly gives

    f(t)  =  -lambda * integral_{z_i = t}
                       exp(u_theta) * B(x,y) / |nabla z_i(x,y)|  ds.

The gradient magnitude is the FULL one,
    |nabla z_i| = sqrt(
        (sum_j a_{ij} sigma_{1,ij}'(xi_j) w_{j,1})^2
      + (sum_j a_{ij} sigma_{1,ij}'(xi_j) w_{j,2})^2
    ),
including the j != j' cross terms inside the squares — no diagonal
approximation is used here (those terms appear with sign +/-, so the
magnitude can be smaller than the diagonal alone but is always
non-negative).

Changes from the earlier "block-diagonal, constant-B" form
----------------------------------------------------------
1) A(t) is now integral of B^2 * |nabla z_i|, not integral of
   sum_j (a_{ij} sigma_{1,ij}')^2 * |w_j|^2.  The previous formula
   integrated the DIAGONAL of |nabla z_i|^2 (no square root, no cross
   terms), which is dimensionally a different quantity from |nabla z_i|.
   Adding cross terms and taking the square root makes A(t) the
   rigorous quadratic coefficient of delta J / delta sigma_{2,i}.

2) f(t) now divides by |nabla z_i| pointwise inside the integral,
   instead of computing an arc-length mean of exp(u) (which implicitly
   replaced 1/|nabla z_i| with 1/L for the entire level set).  Both A
   and f also carry the B factor (B^2 in A, single B in f) from the
   Dirichlet prefactor of u.

The tridiagonal solver is reused from el_solve.py (banded form).
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import solve_banded
from skimage import measure


def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here   = _os.path.dirname(_os.path.abspath(__file__))   # bratu/newton_el/
_parent = _os.path.dirname(_here)                        # bratu/
_common = _os.path.join(_parent, "common")               # bratu/common/
_acts = _load("activations", _os.path.join(_common, "activations.py"))
_fwd  = _load("forward",     _os.path.join(_common, "forward.py"))
_el   = _load("el_solve",    _os.path.join(_here,   "el_solve.py"))

eval_activation       = _acts.eval_activation
eval_activation_deriv = _acts.eval_activation_deriv
BratuNet              = _fwd.BratuNet
_solve_EL_tridiag     = _el._solve_EL_tridiag

N_GRID = 50   # collocation grid resolution (matches common/weight_init.py)


def _bilinear(grid: np.ndarray, row: np.ndarray, col: np.ndarray) -> np.ndarray:
    """Bilinear lookup at fractional (row, col) indices into a 2D array."""
    n_r, n_c = grid.shape
    r0 = np.clip(np.floor(row).astype(int), 0, n_r - 2)
    c0 = np.clip(np.floor(col).astype(int), 0, n_c - 2)
    r1 = r0 + 1
    c1 = c0 + 1
    fr = row - r0
    fc = col - c0
    v00 = grid[r0, c0]
    v01 = grid[r0, c1]
    v10 = grid[r1, c0]
    v11 = grid[r1, c1]
    return ((1 - fr) * (1 - fc) * v00
            + (1 - fr) *      fc  * v01
            +      fr  * (1 - fc) * v10
            +      fr  *      fc  * v11)


def solve_EL_sigma2(
    i:        int,
    net,
    t_grid:   torch.Tensor,
    lam:      float,
    A_thresh: float = 1e-6,
) -> torch.Tensor:
    """
    Solve the Euler-Lagrange ODE for sigma_{2,i}, freezing all other
    parameters of the network.

    Returns a torch.Tensor of shape (N_GRID_T,) — the updated sigma_2 grid.
    Boundary values are kept at the current sigma_{2,i}(t_min), sigma_{2,i}(t_max).
    """
    K = net.K

    # ---- 1) z_i, u_theta and sigma_{1,ij}'(xi_j) on the 50x50 grid -------
    xs = torch.linspace(0.0, 1.0, N_GRID, dtype=t_grid.dtype, device=t_grid.device)
    ys = torch.linspace(0.0, 1.0, N_GRID, dtype=t_grid.dtype, device=t_grid.device)
    X_mesh, Y_mesh = torch.meshgrid(xs, ys, indexing="xy")

    with torch.no_grad():
        z_i = torch.zeros_like(X_mesh)
        s1p_grids = []   # list of (N, N) numpy arrays — sigma_{1,ij}'(xi_j(x,y))
        for j in range(K):
            xi_j = net.W[j, 0] * X_mesh + net.W[j, 1] * Y_mesh + net.b[j]
            s1   = net.sigma1[i * K + j]
            z_i  = z_i + net.a[i, j] * eval_activation(s1, t_grid, xi_j)

            s1d_grid = eval_activation_deriv(s1, t_grid)
            s1p      = eval_activation(s1d_grid, t_grid, xi_j)
            s1p_grids.append(s1p.detach().cpu().numpy())
        z_i = z_i + net.d[i]

        u_grid = net(X_mesh, Y_mesh).detach().cpu().numpy()

        a_i = net.a[i].detach().cpu().numpy()    # (K,)
        w1  = net.W[:, 0].detach().cpu().numpy() # (K,)
        w2  = net.W[:, 1].detach().cpu().numpy() # (K,)

    z_grid_np = z_i.detach().cpu().numpy()
    dx = 1.0 / (N_GRID - 1)

    # ---- 2) Precompute |nabla z_i| and B(x,y) on the 50x50 grid ----------
    # The FULL gradient magnitude (with j != j' cross terms inside the
    # squares — these can have either sign, so |nabla z_i| differs from
    # the diagonal-only sum the earlier code used).  Indexing: row -> y,
    # col -> x, matching torch.meshgrid(..., indexing="xy").
    grad_z_x_grid = np.zeros((N_GRID, N_GRID), dtype=np.float64)
    grad_z_y_grid = np.zeros((N_GRID, N_GRID), dtype=np.float64)
    for j in range(K):
        grad_z_x_grid += a_i[j] * s1p_grids[j] * w1[j]
        grad_z_y_grid += a_i[j] * s1p_grids[j] * w2[j]
    grad_z_norm_grid = np.sqrt(grad_z_x_grid ** 2 + grad_z_y_grid ** 2)

    # B(x,y) = sin(pi*x) * sin(pi*y) on the same grid.  At (row=i, col=j)
    # the meshgrid gives x = xs[j], y = ys[i], so the outer product matches.
    xs_np = np.linspace(0.0, 1.0, N_GRID)
    ys_np = np.linspace(0.0, 1.0, N_GRID)
    B_grid = np.outer(np.sin(np.pi * ys_np), np.sin(np.pi * xs_np))  # (N, N)

    n_t       = t_grid.numel()
    t_grid_np = t_grid.detach().cpu().numpy()
    A_arr     = np.zeros(n_t, dtype=np.float64)
    f_arr     = np.zeros(n_t, dtype=np.float64)

    # Floor for |nabla z| in the denominator of f's integrand.  This
    # protects against ill-conditioning where the level curve grazes a
    # critical point of z_i (|nabla z_i| -> 0); contour points there
    # contribute negligibly to the line integral because the contour is
    # itself only well-defined when |nabla z_i| > 0.
    GRAD_Z_FLOOR = 1e-12

    for k in range(n_t):
        contours = measure.find_contours(z_grid_np, float(t_grid_np[k]))
        if not contours:
            continue

        total_A = 0.0
        total_f = 0.0

        for contour in contours:
            if contour.shape[0] < 2:
                continue
            row_idx = contour[:, 0]
            col_idx = contour[:, 1]

            # Physical (x,y) on the contour and per-segment arc length.
            x_pts   = col_idx * dx
            y_pts   = row_idx * dx
            seg_len = np.sqrt(np.diff(x_pts) ** 2 + np.diff(y_pts) ** 2)

            # Bilinear lookups: |nabla z_i|, B(x,y), exp(u_theta) at contour points.
            grad_z_norm_pts = _bilinear(grad_z_norm_grid, row_idx, col_idx)
            B_pts           = _bilinear(B_grid,          row_idx, col_idx)
            eu_pts          = np.exp(_bilinear(u_grid,   row_idx, col_idx))

            # ---- A integrand: B(x,y)^2 * |nabla z_i(x,y)| -----------------
            integrand_A = (B_pts ** 2) * grad_z_norm_pts
            total_A += float(
                np.sum(seg_len * 0.5 * (integrand_A[:-1] + integrand_A[1:]))
            )

            # ---- f integrand: exp(u_theta) * B(x,y) / |nabla z_i(x,y)| ----
            integrand_f = eu_pts * B_pts / np.maximum(grad_z_norm_pts, GRAD_Z_FLOOR)
            total_f += float(
                np.sum(seg_len * 0.5 * (integrand_f[:-1] + integrand_f[1:]))
            )

        A_arr[k] = total_A
        f_arr[k] = -lam * total_f

    # ---- 5) Tridiagonal solve (banded, via el_solve) ----------------------
    dt = float(t_grid[1] - t_grid[0])
    with torch.no_grad():
        sigma_curr = net.sigma2[i].detach().cpu().numpy().astype(np.float64)
    sigma_left  = float(sigma_curr[0])
    sigma_right = float(sigma_curr[-1])

    sigma_solved = _solve_EL_tridiag(
        A_arr, f_arr, sigma_left, sigma_right, dt,
        sigma_curr=sigma_curr, A_thresh=A_thresh,
    )
    return torch.from_numpy(sigma_solved).to(t_grid.dtype)


# --------------------------------------------------------------------------
# Smoke test:  i = 0,  lambda = 1.0  on the freshly-initialised network
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    net    = BratuNet(M=4, K=4)
    t_grid = net.t_grid
    i      = 0
    lam    = 1.0

    # Re-run the A-only phase here so we can plot it independently of solve.
    K = net.K
    xs = torch.linspace(0.0, 1.0, N_GRID, dtype=t_grid.dtype)
    ys = torch.linspace(0.0, 1.0, N_GRID, dtype=t_grid.dtype)
    X_mesh, Y_mesh = torch.meshgrid(xs, ys, indexing="xy")
    with torch.no_grad():
        z_i = torch.zeros_like(X_mesh)
        s1p_grids = []
        for j in range(K):
            xi_j = net.W[j, 0] * X_mesh + net.W[j, 1] * Y_mesh + net.b[j]
            s1   = net.sigma1[i * K + j]
            z_i  = z_i + net.a[i, j] * eval_activation(s1, t_grid, xi_j)
            s1d  = eval_activation_deriv(s1, t_grid)
            s1p_grids.append(eval_activation(s1d, t_grid, xi_j).detach().cpu().numpy())
        z_i = z_i + net.d[i]

        a_i = net.a[i].detach().cpu().numpy()
        w1  = net.W[:, 0].detach().cpu().numpy()
        w2  = net.W[:, 1].detach().cpu().numpy()
    z_grid_np = z_i.detach().cpu().numpy()
    dx = 1.0 / (N_GRID - 1)

    # Replicate the rigorous A(t) computation here so the smoke test can
    # plot A(t) independently of the full solve_EL_sigma2 call.
    grad_z_x_grid = np.zeros((N_GRID, N_GRID), dtype=np.float64)
    grad_z_y_grid = np.zeros((N_GRID, N_GRID), dtype=np.float64)
    for j in range(K):
        grad_z_x_grid += a_i[j] * s1p_grids[j] * w1[j]
        grad_z_y_grid += a_i[j] * s1p_grids[j] * w2[j]
    grad_z_norm_grid = np.sqrt(grad_z_x_grid ** 2 + grad_z_y_grid ** 2)

    xs_np = np.linspace(0.0, 1.0, N_GRID)
    ys_np = np.linspace(0.0, 1.0, N_GRID)
    B_grid = np.outer(np.sin(np.pi * ys_np), np.sin(np.pi * xs_np))

    n_t = t_grid.numel()
    t_grid_np = t_grid.detach().cpu().numpy()
    A_arr = np.zeros(n_t, dtype=np.float64)

    for k in range(n_t):
        contours = measure.find_contours(z_grid_np, float(t_grid_np[k]))
        if not contours:
            continue
        total_A = 0.0
        for contour in contours:
            if contour.shape[0] < 2:
                continue
            row_idx, col_idx = contour[:, 0], contour[:, 1]
            seg_len = np.sqrt(np.diff(col_idx * dx) ** 2 + np.diff(row_idx * dx) ** 2)
            grad_z_norm_pts = _bilinear(grad_z_norm_grid, row_idx, col_idx)
            B_pts           = _bilinear(B_grid,          row_idx, col_idx)
            integrand_A     = (B_pts ** 2) * grad_z_norm_pts
            total_A += float(np.sum(seg_len * 0.5 * (integrand_A[:-1] + integrand_A[1:])))
        A_arr[k] = total_A

    A_thresh = 1e-6
    print(f"Test:  solve_EL_sigma2 on i = {i},  lambda = {lam}")
    print(f"  z_i grid range : [{z_grid_np.min():+.4f}, {z_grid_np.max():+.4f}]")
    print(f"  A(t) min       : {A_arr.min():.6e}")
    print(f"  A(t) max       : {A_arr.max():.6e}")
    print(f"  A(t) nonzero   : {(A_arr > A_thresh).sum()} / {n_t}")
    print(f"  argmax t       : {t_grid_np[A_arr.argmax()]:+.4f}")

    # ---- run the full EL solve -------------------------------------------
    sigma_new = solve_EL_sigma2(i, net, t_grid, lam=lam, A_thresh=A_thresh)
    sigma_old = net.sigma2[i].detach().cpu().numpy()
    smin = float(sigma_new.min().item())
    smax = float(sigma_new.max().item())

    print(f"\n  sigma_{{2,{i}}}.min()  : {smin:+.4f}")
    print(f"  sigma_{{2,{i}}}.max()  : {smax:+.4f}")
    print(f"  endpoints kept  : "
          f"left  diff = {abs(sigma_new[0].item()  - sigma_old[0]):.2e},  "
          f"right diff = {abs(sigma_new[-1].item() - sigma_old[-1]):.2e}")
    print(f"  max |new - old| : {float(np.abs(sigma_new.numpy() - sigma_old).max()):.4e}")

    # Sanity: solve returned finite values and kept the Dirichlet endpoints.
    # The un-damped raw EL step can produce large interior magnitudes on a
    # random initial network (small A, large f); the actual sweep applies
    # adaptive damping (||Δσ||_inf ≤ cap) — see newton_loop.py and
    # newton_sweep.py.  The hardcoded [-10, 10] check used here through
    # spring 2026 was tuned to the earlier "constant-B" formulas; the
    # rigorous integrands carry B^2 in A and 1/|nabla z| in f, which
    # changes the un-damped magnitudes by ~2 orders.
    assert np.all(np.isfinite(sigma_new.numpy())), (
        f"sigma2 contains non-finite values: min={smin}, max={smax}"
    )
    assert abs(sigma_new[0].item()  - sigma_old[0])  < 1e-10, "left endpoint drifted"
    assert abs(sigma_new[-1].item() - sigma_old[-1]) < 1e-10, "right endpoint drifted"
    print("\n  PASS: finite output, Dirichlet endpoints preserved")

    # ---- plot A^(2)_0(t) and sigma_2 update ------------------------------
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].plot(t_grid_np, A_arr, "b-", lw=1.6)
    axes[0].fill_between(t_grid_np, 0, A_arr, alpha=0.25)
    axes[0].set_xlabel("t"); axes[0].set_ylabel(r"$A^{(2)}_0(t)$")
    axes[0].set_title(rf"$A^{{(2)}}_{{{i}}}(t)$ — contour-integral on 50x50 grid")
    axes[0].grid(alpha=0.4)

    axes[1].plot(t_grid_np, sigma_old,         "k--", lw=1.4,
                 label=r"$\sigma_{2,0}^{\mathrm{(init)}}$")
    axes[1].plot(t_grid_np, sigma_new.numpy(), "b-",  lw=1.8,
                 label=rf"$\sigma_{{2,{i}}}^{{\mathrm{{(EL)}}}},\;\lambda={lam}$")
    support = A_arr > 1e-6
    if support.any():
        axes[1].fill_between(t_grid_np, *axes[1].get_ylim(), where=support,
                             color="tab:orange", alpha=0.10,
                             label=r"support of $A>10^{-6}$")
    axes[1].set_xlabel("t"); axes[1].set_ylabel(r"$\sigma_{2,0}(t)$")
    axes[1].set_title(rf"$\sigma_{{2,{i}}}$: initial vs. EL-update")
    axes[1].grid(alpha=0.4); axes[1].legend(loc="best", fontsize=9)

    plt.tight_layout()
    out_path = "05e_solve_sigma2.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"  Saved plot -> {out_path}")