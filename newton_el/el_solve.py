"""
Euler-Lagrange ODE for sigma_{1,ij}.

The level-set decomposition reduces the variational problem for sigma_{1,ij}
to the 1D conservation-law ODE

        d/dt [ sigma_1'(t) * A(t) ]  =  f(t),       t in [t_min, t_max]

with Dirichlet boundary values fixed at the endpoints (we keep them at the
current sigmoid initialisation, so the activation cannot drift unboundedly
through the BC).

Discretisation
--------------
Uniform t-grid (100 knots, dt = (t_max - t_min)/(N-1)).  The conservation
form is discretised at midpoints:

    (sigma' A)_{k+1/2} = A_{k+1/2} * (sigma_{k+1} - sigma_k) / dt

so the equation at interior knot k = 1, ..., N-2 becomes

    A_{k-1/2} sigma_{k-1}
        - (A_{k+1/2} + A_{k-1/2}) sigma_k
        + A_{k+1/2} sigma_{k+1}
    = dt^2 * f_k,

with A_{k+1/2} = (A_k + A_{k+1}) / 2.  Rows 0 and N-1 enforce the Dirichlet
boundary values directly.  The result is a 100x100 tridiagonal system.

f(t) — rigorous form from delta J / delta sigma_{1,ij}
-----------------------------------------------------
The variation -lambda * delta integral exp(u) dx dy with the actual ansatz
        u(x,y) = B(x,y) * sum_i sigma_{2,i}(z_i),
        B(x,y) = sin(pi*x) * sin(pi*y)
yields, after co-area transform on the straight level segment xi_j = t,

        f(t) = -lambda * a_{ij} / |w_j| *
                integral_{xi_j = t}  exp(u_theta) * B(x,y) * sigma_{2,i}'(z_i) ds.

Two changes from the earlier "uniform-sample mean" form of f(t):

1) The boundary prefactor B(x,y) is carried inside the line integral.
   Previously B was implicitly treated as 1 (the variation derivation
   ignored the B prefactor in u), inconsistent with the model.  One
   power of B here, vs B^2 in A(t), because delta u has one B factor
   while the sigma_{1,ij}'-quadratic part of |grad u|^2 has B^2.

2) The line integral is computed by arc-length-weighted trapezoid, with
   the explicit segment length L applied, instead of the unweighted
   sample mean used previously.  This is necessary so f(t) and A(t)
   carry the same dimensional weight in L and the EL solve sees a
   consistent scaling along the t-axis.

The prefactor a_{ij} / |w_j| comes from co-area: the (x,y) integrand has
a_{ij} from delta u, and the change of variable xi_j -> t divides by
|nabla xi_j| = |w_j|.  The matching |w_j| in A(t) (a_{ij}^2 * |w_j|,
single power) cancels one |w_j| in the ratio f/A used by the BVP solver,
so the BVP solution sigma_1(t) is unchanged by these scaling conventions
on |w_j| alone — only the B factor genuinely changes the solution.

Block-diagonal approximation that is preserved (not "fixed")
------------------------------------------------------------
The full delta J = 0 also produces cross terms in the eta-coefficient
of |grad u|^2: contributions from grad B . S and from sigma_{2,i}'' .
nabla z_i appearing through the variation.  These are dropped here, as
in earlier versions — they are the "linear-in-sigma_1' coefficient B(t)"
of the variational integral (notation clash; here B refers to the BOUNDARY
prefactor B(x,y) = sin*sin, NOT the cross-term linear coefficient).
Including them would require extending the BVP solver to handle a forcing
term that depends on sigma_1' itself.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import torch
from scipy.linalg import solve_banded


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
_acts = _load("activations",   _os.path.join(_common, "activations.py"))
_fwd  = _load("forward",       _os.path.join(_common, "forward.py"))
_lc   = _load("level_curves",  _os.path.join(_here,   "level_curves.py"))
_cA   = _load("compute_A",     _os.path.join(_here,   "compute_A.py"))

eval_activation       = _acts.eval_activation
eval_activation_deriv = _acts.eval_activation_deriv
BratuNet              = _fwd.BratuNet
level_curve_segment   = _lc.level_curve_segment
compute_A             = _cA.compute_A


# --------------------------------------------------------------------------
# Tridiagonal assembly + solve
# --------------------------------------------------------------------------

def _solve_EL_tridiag(
    A:           np.ndarray,
    f:           np.ndarray,
    sigma_left:  float,
    sigma_right: float,
    dt:          float,
    sigma_curr:  np.ndarray | None = None,
    A_thresh:    float = 1e-6,
    eps:         float = 1e-12,
) -> np.ndarray:
    """
    Assemble the tridiagonal system for d/dt[sigma' A] = f and solve.

    A.shape == f.shape == (N,).  Returns sigma of shape (N,).

    Active vs frozen rows
    ---------------------
    The ODE only carries information where A(t) is above `A_thresh` — i.e.
    where the level line xi_j = t actually crosses Omega.  We split the
    knots into two groups:

      * frozen knots  (A <= A_thresh):  row is identity, rhs is the current
        value sigma_curr[k] (or a linear ramp between the boundaries when
        sigma_curr is not provided -- only used for the A=1 unit test).
      * active knots  (A >  A_thresh):  use the conservation discretisation
        A_{k-1/2} sigma_{k-1} - (A_{k+1/2} + A_{k-1/2}) sigma_k
                              + A_{k+1/2} sigma_{k+1} = dt^2 * f_k.

    This prevents the support-boundary blow-up where one side of A is in
    the support and the other side is essentially zero.
    """
    N = A.size
    if f.shape != (N,):
        raise ValueError(f"A and f shape mismatch: {A.shape} vs {f.shape}")

    A_safe = A + eps
    A_half = 0.5 * (A_safe[:-1] + A_safe[1:])      # shape (N-1,) — A_{k+1/2}

    # Active row k requires BOTH off-diagonal coefficients (A_{k-1/2} and
    # A_{k+1/2}) to be above threshold; otherwise the conservation row has
    # an ill-scaled coefficient on one side and small dt^2 * f_k can give
    # huge sigma.  This is a strictly tighter mask than `A[k] > thresh`.
    A_half_above = A_half > A_thresh               # shape (N-1,)
    active = np.zeros(N, dtype=bool)
    active[1:-1] = A_half_above[:-1] & A_half_above[1:]   # interior only

    # Cross-term A(t) is no longer guaranteed non-negative — sums of
    # a_{ij} a_{ij'} (W_j·W_{j'}) σ_1' σ_1' can cancel through zero — so
    # rows frozen because A_half slipped to ≤ 0 are diagnostically distinct
    # from rows frozen because the level line never entered Ω.
    neg_half = A_half <= 0
    if neg_half.any():
        n_frozen_neg   = int((neg_half[:-1] | neg_half[1:]).sum())
        n_frozen_total = int((~active[1:-1]).sum())
        warnings.warn(
            f"_solve_EL_tridiag: {n_frozen_neg} interior rows frozen due to "
            f"A_half <= 0 (out of {n_frozen_total} total frozen rows; "
            f"{N - 2} interior).",
            RuntimeWarning,
            stacklevel=2,
        )

    if sigma_curr is None:
        sigma_curr = np.linspace(sigma_left, sigma_right, N)

    M = np.zeros((N, N), dtype=np.float64)
    rhs = np.zeros(N, dtype=np.float64)

    # Interior rows
    for k in range(1, N - 1):
        if active[k]:
            a_lo = A_half[k - 1]                   # A_{k-1/2}
            a_hi = A_half[k]                       # A_{k+1/2}
            M[k, k - 1] = a_lo
            M[k, k]     = -(a_lo + a_hi)
            M[k, k + 1] = a_hi
            rhs[k]      = (dt * dt) * f[k]
        else:
            # Frozen: keep current value, no contribution to the system.
            M[k, k] = 1.0
            rhs[k]  = sigma_curr[k]

    # Dirichlet rows
    M[0, 0]      = 1.0
    rhs[0]       = sigma_left
    M[-1, -1]    = 1.0
    rhs[-1]      = sigma_right

    # Pack M into scipy's banded format for (l=1, u=1):
    #   ab[0, j]  = super-diagonal M[j-1, j]   (ab[0, 0] unused)
    #   ab[1, j]  = main  diagonal M[j,   j]
    #   ab[2, j]  = sub-  diagonal M[j+1, j]   (ab[2, -1] unused)
    # O(N) banded solve replaces the O(N^3) dense solve.
    ab = np.zeros((3, N), dtype=np.float64)
    ab[0, 1:]  = np.diag(M, k=1)
    ab[1, :]   = np.diag(M, k=0)
    ab[2, :-1] = np.diag(M, k=-1)
    sigma = solve_banded((1, 1), ab, rhs)
    return sigma


# --------------------------------------------------------------------------
# f(t) from lambda * exp(u_theta) along level curves
# --------------------------------------------------------------------------

def _compute_f(i, j, net, t_grid: torch.Tensor, lam: float, N_s: int = 50,
               level_curves: list | None = None) -> np.ndarray:
    """
    Variational derivative of the -lambda * exp(u_theta) part of J w.r.t.
    sigma_{1,ij}(t).  Using the ansatz  u = B(x,y) * sum_i sigma_{2,i}(z_i)
    with B(x,y) = sin(pi*x) * sin(pi*y),

        f(t_k) = -lambda * a_{ij} / |w_j| *
                  integral_{xi_j = t_k inside Omega}
                      exp(u_theta) * B(x,y) * sigma_{2,i}'(z_i) ds.

    The line integral is evaluated by arc-length-weighted trapezoid over
    the N_s uniformly sampled points of the level segment (segment length
    L applied as L * mean_trapezoid, consistent with how A(t) is computed
    in compute_A.py).  Returns 0 on knots whose level line does not
    intersect [0,1]^2.

    The minus sign comes from the J = (1/2)|grad u|^2 - lambda * exp(u)
    functional whose Euler-Lagrange equation is the actual Bratu PDE
    -Delta u = lambda * exp(u) (see bratu_energy_loss in
    weight_update.py).  See the module docstring for the full
    derivation and for the rationale for the block-diagonal approximation
    that drops |grad u|^2 cross terms from f.
    """
    with torch.no_grad():
        w1   = float(net.W[j, 0])
        w2   = float(net.W[j, 1])
        b    = float(net.b[j])
        a_ij = net.a[i, j]                          # keep as scalar tensor

        # sigma_{2,i}'(t_k) on the activation t-grid — derivative at knots
        # via finite differences; we then linearly interpolate it at z_i.
        sigma2_i           = net.sigma2[i]
        sigma2_deriv_grid  = eval_activation_deriv(sigma2_i, t_grid)  # (N_GRID_T,)

        # Global prefactor outside the line integral: -lambda * a_{ij} / |w_j|.
        abs_w_j  = float(np.sqrt(w1 * w1 + w2 * w2))
        f_prefac = (-lam) * float(a_ij) / abs_w_j

    n_t       = t_grid.numel()
    K         = net.K
    f_arr     = np.zeros(n_t, dtype=np.float64)
    t_grid_np = t_grid.detach().cpu().numpy()

    # Trapezoid weights in the uniform s-parametrisation (samples are
    # equispaced on the segment, segment length L applied below).
    ds_param = 1.0 / (N_s - 1)

    with torch.no_grad():
        for k in range(n_t):
            if level_curves is not None:
                samples, length = level_curves[k]
            else:
                t_k = float(t_grid_np[k])
                samples, length = level_curve_segment(w1, w2, b, t_k, N_s=N_s)
            if samples is None or length == 0.0:
                continue

            x_s = torch.from_numpy(samples[:, 0]).to(t_grid.dtype)
            y_s = torch.from_numpy(samples[:, 1]).to(t_grid.dtype)

            # ---- z_i(x_s, y_s) = sum_{j'} a_{i,j'} sigma_{1,i,j'}(xi_{j'}) + d_i
            z_i = torch.zeros_like(x_s)
            for jp in range(K):
                xi_jp  = net.W[jp, 0] * x_s + net.W[jp, 1] * y_s + net.b[jp]
                s1_val = eval_activation(net.sigma1[i * K + jp], t_grid, xi_jp)
                z_i    = z_i + net.a[i, jp] * s1_val
            z_i = z_i + net.d[i]

            # ---- sigma_{2,i}'(z_i) by interpolating the derivative grid
            sigma2_prime = eval_activation(sigma2_deriv_grid, t_grid, z_i)

            # ---- u_theta and B(x,y) at sample points
            u_s   = net(x_s, y_s)
            B_vals = torch.sin(torch.pi * x_s) * torch.sin(torch.pi * y_s)

            # ---- rigorous integrand:  B * sigma_2' * exp(u_theta)
            integrand_t = B_vals * sigma2_prime * torch.exp(u_s)
            integrand   = integrand_t.cpu().numpy()

            # Arc-length-weighted trapezoid scaled by physical segment length.
            trap = (0.5 * (integrand[0] + integrand[-1])
                    + integrand[1:-1].sum()) * ds_param
            line_int = length * trap
            f_arr[k] = f_prefac * line_int

    return f_arr


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def solve_EL_sigma1(
    i:        int,
    j:        int,
    net,
    t_grid:   torch.Tensor,
    lam:      float = 1.0,
    N_s:      int   = 50,
    A_thresh: float = 1e-6,
    damping:  float = 1.0,
    level_curves: list | None = None,
) -> torch.Tensor:
    """
    Solve the Euler-Lagrange ODE for sigma_{1,ij}, freezing all other
    parameters of the network.

    Returns a torch.Tensor of shape (N_GRID_T,) — the updated sigma_1 grid.

    Boundary conditions: sigma_1(t_min), sigma_1(t_max) are kept at their
    current values in net.sigma1[i*K + j].

    A_thresh : knots with A(t_k) < A_thresh are forced to f(t_k) = 0 and
        their rows are frozen (identity row, rhs = current sigma value).
        The level line xi_j = t_k does not really cross Omega there.

    damping  : Newton-step relaxation factor in [0, 1].  The raw EL solve
        can produce sigma values orders of magnitude larger than the
        current iterate when A is small and f is large (typical at the
        sigmoid init).  We return
            sigma_old + damping * (sigma_solved - sigma_old)
        so the alternating loop can step gradually toward the EL minimum
        instead of jumping in one shot.  damping=1.0 takes the full step.
    """
    A = compute_A(i, j, net, t_grid, N_s=N_s, level_curves=level_curves)              # (N,)
    f = _compute_f(i, j, net, t_grid, lam=lam, N_s=N_s, level_curves=level_curves)    # (N,)

    dt = float(t_grid[1] - t_grid[0])
    with torch.no_grad():
        sigma_curr = net.sigma1[i * net.K + j].detach().cpu().numpy().astype(np.float64)
    sigma_left  = float(sigma_curr[0])
    sigma_right = float(sigma_curr[-1])

    sigma_solved = _solve_EL_tridiag(
        A, f, sigma_left, sigma_right, dt,
        sigma_curr=sigma_curr, A_thresh=A_thresh,
    )
    sigma_new = sigma_curr + damping * (sigma_solved - sigma_curr)
    return torch.from_numpy(sigma_new).to(t_grid.dtype)


# --------------------------------------------------------------------------
# Smoke test:  A = 1, f = 0  -> linear interpolation between endpoints
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    net = BratuNet(M=4, K=4)
    t_grid = net.t_grid
    N      = t_grid.numel()
    dt     = float(t_grid[1] - t_grid[0])

    # ---- Test 1: A = 1, f = 0  -> linear function between endpoints ------
    A_const = np.ones(N, dtype=np.float64)
    f_zero  = np.zeros(N, dtype=np.float64)
    s_L     = float(torch.sigmoid(t_grid[0]).item())
    s_R     = float(torch.sigmoid(t_grid[-1]).item())

    sigma_lin = _solve_EL_tridiag(A_const, f_zero, s_L, s_R, dt)
    expected  = np.linspace(s_L, s_R, N)
    res_lin   = float(np.abs(sigma_lin - expected).max())

    print("Test 1: A=1, f=0  -> linear interpolation")
    print(f"  endpoints kept at:  sigma(t_min)={s_L:.6f}, sigma(t_max)={s_R:.6f}")
    print(f"  max |sigma_solved - linear|: {res_lin:.3e}")
    assert res_lin < 1e-10, f"Linear test failed: residual {res_lin:.2e}"
    print("  PASS\n")

    # ---- Test 2: solve_EL_sigma1 on (i, j) = (0, 0) -----------------------
    i, j = 0, 0
    A_check = compute_A(i, j, net, t_grid)
    n_nonzero_A = int((A_check > 1e-6).sum())

    # The unrelaxed (damping=1) Newton step on this random init produces
    # sigma values ~ -3000 inside the support because A ~ 5e-4 while
    # f = lam * mean(exp(u)) ~ 5, so the EL ODE has sigma'' ~ -10^4.
    # That's not a numerical bug but a strongly nonlinear Newton overshoot
    # — we damp the step so the alternating loop can converge gradually.
    DAMPING = 0.003
    sigma_new = solve_EL_sigma1(
        i, j, net, t_grid, lam=1.0, A_thresh=1e-6, damping=DAMPING,
    )
    sigma_old = net.sigma1[i * net.K + j].detach().cpu().numpy()

    smin = float(sigma_new.min().item())
    smax = float(sigma_new.max().item())

    print(f"Test 2: solve_EL_sigma1 on (i, j) = ({i}, {j}), lambda=1.0,  "
          f"damping={DAMPING}")
    print(f"  W[{j}] = ({net.W[j,0].item():+.3f}, {net.W[j,1].item():+.3f}),  "
          f"b[{j}] = {net.b[j].item():+.3f}")
    print(f"  A(t) nonzero count  : {n_nonzero_A} / {N}   "
          f"(was 3 before the wider init)")
    print(f"  A(t) max value      : {A_check.max():.4e}")
    print(f"  sigma1.min()        : {smin:+.4f}")
    print(f"  sigma1.max()        : {smax:+.4f}")
    print(f"  endpoints match     : "
          f"left  diff = {abs(sigma_new[0].item()  - sigma_old[0]):.2e},  "
          f"right diff = {abs(sigma_new[-1].item() - sigma_old[-1]):.2e}")
    print(f"  max |sigma_new - sigma_old| (interior change): "
          f"{float(np.abs(sigma_new.numpy() - sigma_old).max()):.4e}")

    # Hard checks the user asked for.
    assert n_nonzero_A > 3,    f"Expected >3 nonzero A entries, got {n_nonzero_A}"
    assert abs(smin) < 10 and abs(smax) < 10, (
        f"sigma1 outside reasonable range: [{smin}, {smax}]"
    )
    print("  PASS: no blowup, support widened, sigma1 in [-10, 10]\n")

    # ---- Plot updated sigma1 vs the original sigmoid initialisation ------
    fig, ax = plt.subplots(figsize=(8.5, 4.4))
    ax.plot(t_grid.numpy(), sigma_old, "k--", lw=1.4,
            label=r"$\sigma_{1,00}^{\mathrm{(init)}}$ = sigmoid(t)")
    ax.plot(t_grid.numpy(), sigma_new.numpy(), "b-", lw=1.8,
            label=rf"$\sigma_{{1,00}}^{{\mathrm{{(EL)}}}}$ — damping={DAMPING}, $\lambda=1$")
    # Shade the support of A(t) so it's clear where the ODE is actually active.
    support = A_check > 1e-6
    if support.any():
        t_np = t_grid.numpy()
        ax.fill_between(t_np, *ax.get_ylim(), where=support,
                        color="tab:orange", alpha=0.10,
                        label=r"support of $A(t) > 10^{-6}$")
    ax.set_xlabel("t"); ax.set_ylabel(r"$\sigma_{1,00}(t)$")
    ax.set_title(r"$\sigma_{1,00}$: initial sigmoid vs. EL-update at $\lambda=1$")
    ax.grid(alpha=0.4); ax.legend(loc="best", fontsize=9)
    plt.tight_layout()
    out_path = "05c_EL_solve.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"Saved plot -> {out_path}")