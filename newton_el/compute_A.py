"""
Assemble the level-set integrand A(t) for sigma_{1,ij}.

A(t) is the coefficient of [sigma_{1,ij}'(t)]^2 in the level-set
decomposition of (1/2) integral |grad u|^2 - lambda integral exp(u),
written for the actual ansatz used in forward.py:

        u(x, y) = B(x, y) * sum_i sigma_{2,i}(z_i(x, y)),
        B(x, y) = sin(pi*x) * sin(pi*y).

Derivation
----------
Varying sigma_{1,ij} produces
        delta u = B(x,y) * sigma_{2,i}'(z_i) * a_{ij} * eta(xi_j)
        nabla(delta u) ⊃ B(x,y) * sigma_{2,i}'(z_i) * a_{ij} * w_j * eta'(xi_j).

The sigma_{1,ij}'-quadratic part of (1/2)|grad u|^2 is therefore

        (1/2) * B(x,y)^2 * (sigma_{2,i}'(z_i))^2 * a_{ij}^2 * |w_j|^2
                * (sigma_{1,ij}'(xi_j))^2.

The level set {xi_j = t} is a straight segment with |nabla xi_j| = |w_j|
constant, so the co-area formula gives
        integral over Omega F(x,y) dx dy
            = integral over t  [integral over {xi_j=t} F / |w_j| ds]  dt.

Applied to the integrand above with sigma_{1,ij}'(xi_j) = sigma_{1,ij}'(t)
factored out:

        A(t) = a_{ij}^2 * |w_j| * integral_{xi_j = t}
                                  B(x,y)^2 * (sigma_{2,i}'(z_i(x,y)))^2 ds

Two changes from the earlier "block-diagonal, constant-B" form of A(t)
that this file used through the spring 2026 runs:

1) The boundary prefactor B(x,y)^2 = sin^2(pi*x) sin^2(pi*y) is now
   carried inside the line integral.  Previously B was treated as
   constant when extracting the sigma_{1,ij}'-quadratic part of
   |grad u|^2 — that simplification was implicit in the docstring
   derivation but inconsistent with the actual model in forward.py
   (which multiplies the network output by B for hard Dirichlet BC).

2) The constant prefactor outside the integral is a_{ij}^2 * |w_j|, NOT
   a_{ij}^2 * |w_j|^2.  The earlier extra |w_j| came from forgetting the
   1/|w_j| factor produced by the co-area transform.  Numerically it
   cancels against the matching 1/|w_j| in f(t), so the sigma_1 solution
   itself was unchanged by that simplification — but the formula
   advertised by the code did not match the formula actually solved.

The combination of (1) and (2) makes A_code identically equal to the
rigorous quadratic coefficient of delta J / delta sigma_{1,ij}.

Note about B(t) (the "cross-term linear coefficient", NOT the boundary
prefactor B(x,y) — unfortunate notation overlap in the original paper):
the existing EL solver in el_solve.py still handles only the
quadratic A(t) and ignores the linear-in-sigma_{1,ij}' cross terms.
This is a separate block-diagonal approximation that is preserved here.
Adding cross terms to A(t) is incorrect — see the note at the bottom of
this docstring.

Why "A(t) with cross terms" was wrong
--------------------------------------
A previous iteration tried to "fix" A(t) by adding cross terms

    sum_{j' != j}  a_{ij} a_{ij'} (w_j . w_{j'})
                   * sigma_{2,i}'(z_i)^2
                   * sigma_{1,ij'}'(xi_{j'}(x_s, y_s))

inside the line integral.  This is incorrect because those cross terms
are LINEAR in sigma_{1,ij}'(t), not quadratic — they belong in B(t) (the
"linear coefficient" of the variational integral, NOT the boundary
prefactor), not A(t).  Including them in A(t) makes A(t) depend on the
unknown sigma_1' itself and frequently go negative, freezing many rows
of the tridiagonal solver.  Empirically this destroyed the bifurcation
sweep: production runs with the cross-term A(t) showed lambda peaking
at ~11.4 instead of the analytic ~6.81.

Numerically:
    *  the level segment {xi_j = t} clipped to [0,1]^2 is sampled by
       `level_curve_segment` (50 points, segment length L);
    *  z_i(x_s, y_s) is computed at every sample by the full nested
       forward over j' = 0..K-1, exactly as in BratuNet.forward;
    *  sigma_{2,i}'(z_i) is read off the FD-derivative grid of sigma_2 by
       linear interpolation in the t-grid argument;
    *  B(x_s, y_s)^2 = sin^2(pi*x_s) sin^2(pi*y_s) is computed at every
       sample directly;
    *  the line integral is approximated by trapezoid rule scaled by L,
       and the constant prefactor a_{ij}^2 * |w_j| is applied once
       outside.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch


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

eval_activation       = _acts.eval_activation
eval_activation_deriv = _acts.eval_activation_deriv
BratuNet              = _fwd.BratuNet
level_curve_segment   = _lc.level_curve_segment


# --------------------------------------------------------------------------
# A(t) on the activation t-grid
# --------------------------------------------------------------------------

def compute_A(
    i: int, j: int, net, t_grid: torch.Tensor, N_s: int = 50,
    level_curves: list | None = None,
) -> np.ndarray:
    """
    Evaluate A(t_k) for every knot t_k in t_grid (length N_GRID_T = 100).

    Block-diagonal quadratic coefficient (see module docstring):

        A(t) = a_{ij}^2 (w_{j,1}^2 + w_{j,2}^2)
               * integral_{xi_j = t} ( sigma_{2,i}'(z_i(x,y)) )^2 ds

    where z_i(x,y) is the full nested inner sum
        z_i = sum_{j'} a_{i,j'} sigma_{1,i,j'}(xi_{j'}) + d_i.

    Parameters
    ----------
    i, j        : indices of sigma_{1,ij}.
    net         : BratuNet (read-only here — torch.no_grad).
    t_grid      : (N_GRID_T,) tensor of activation knots.
    N_s         : samples per level curve (default 50; ignored when
                  `level_curves` is supplied).
    level_curves: optional list of (samples, length) precomputed for
                  direction j (one entry per knot in t_grid).

    Returns
    -------
    A : numpy ndarray (N_GRID_T,), zero where the level line does not
        intersect [0,1]^2.  Always non-negative.
    """
    K = net.K
    with torch.no_grad():
        # ---- direction-j line parameters ------------------------------------
        w1 = float(net.W[j, 0])
        w2 = float(net.W[j, 1])
        b  = float(net.b[j])

        # Constant prefactor: a_{ij}^2 * |w_j|  (pulled outside the integral).
        # The single |w_j| comes from the co-area transform on the straight
        # level segment xi_j = t: the (x,y)-integrand has |w_j|^2 from the
        # squared w_j in nabla(delta u), and the co-area divides by |w_j|.
        a_ij      = float(net.a[i, j])
        abs_w_j   = float(np.sqrt(w1 * w1 + w2 * w2))
        prefactor = (a_ij ** 2) * abs_w_j

        # FD derivative of sigma_{2,i} on its own knot grid.  We will
        # evaluate sigma_{2,i}'(z_i) by linear interpolation in t_grid.
        sigma2_i_grid       = net.sigma2[i].detach()
        sigma2_i_deriv_grid = eval_activation_deriv(sigma2_i_grid, t_grid)

    n_t       = t_grid.numel()
    A         = np.zeros(n_t, dtype=np.float64)
    t_grid_np = t_grid.detach().cpu().numpy()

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

            # ---- z_i(x_s, y_s) — full nested forward over j' = 0..K-1 -----
            z_i = torch.zeros_like(x_s)
            for jp in range(K):
                xi_jp  = net.W[jp, 0] * x_s + net.W[jp, 1] * y_s + net.b[jp]
                s1_val = eval_activation(net.sigma1[i * K + jp], t_grid, xi_jp)
                z_i    = z_i + net.a[i, jp] * s1_val
            z_i = z_i + net.d[i]

            # ---- sigma_{2,i}'(z_i) via FD-derivative grid + linear interp -
            sigma2_prime = eval_activation(sigma2_i_deriv_grid, t_grid, z_i).cpu().numpy()

            # ---- B(x_s, y_s)^2 = sin^2(pi*x_s) * sin^2(pi*y_s) ------------
            # The Dirichlet prefactor of the actual ansatz; carrying it in
            # the line-integral integrand is the only piece that distinguishes
            # the rigorous variational A(t) from the earlier "constant-B"
            # simplification (see module docstring).
            x_s_np = samples[:, 0]
            y_s_np = samples[:, 1]
            B_sq   = (np.sin(np.pi * x_s_np) * np.sin(np.pi * y_s_np)) ** 2

            integrand = B_sq * (sigma2_prime ** 2)

            # Trapezoid in the uniform s-parametrisation, then multiply by
            # the segment length L (physical arc length per parametric ds).
            ds = 1.0 / (N_s - 1)
            line_integral = length * (
                ds * (integrand[0] + integrand[-1]) * 0.5
                + ds * integrand[1:-1].sum()
            )
            A[k] = prefactor * line_integral

    return A


# --------------------------------------------------------------------------
# Smoke test:  compute and plot A(t) for (i, j) = (0, 0)
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    net = BratuNet(M=4, K=4)
    t_grid = net.t_grid

    i, j = 0, 0
    print(f"Computing A(t) for (i, j) = ({i}, {j})")
    print(f"  W[{j}] = ({net.W[j,0].item():+.4f}, {net.W[j,1].item():+.4f}),  "
          f"b[{j}] = {net.b[j].item():+.4f}")
    print(f"  a[{i},{j}] = {net.a[i,j].item():+.4f}")
    print(f"  t_grid: {t_grid.numel()} points in "
          f"[{t_grid[0].item():.2f}, {t_grid[-1].item():.2f}]")

    A = compute_A(i, j, net, t_grid)

    print(f"\nA(t) summary:")
    print(f"  shape         : {A.shape}")
    print(f"  A.min()       : {A.min():.6e}")
    print(f"  A.max()       : {A.max():.6e}")
    print(f"  nonzero count : {(A > 0).sum()} / {A.size}")
    print(f"  argmax t      : {t_grid[A.argmax()].item():+.4f}")

    # Quick sanity: the level line xi_0 = t intersects [0,1]^2 only when t is
    # roughly in [b, b + |w1| + |w2|].  We expect zeros outside this band.
    w1, w2, b = net.W[0,0].item(), net.W[0,1].item(), net.b[0].item()
    t_lo = min(b, b + w1, b + w2, b + w1 + w2)
    t_hi = max(b, b + w1, b + w2, b + w1 + w2)
    print(f"  expected support roughly: [{t_lo:+.4f}, {t_hi:+.4f}]")

    # ---- plot A(t) ----
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(t_grid.numpy(), A, "b-", lw=1.6)
    ax.fill_between(t_grid.numpy(), 0, A, alpha=0.25)
    ax.axvline(t_lo, color="k", ls="--", lw=0.8, alpha=0.5,
               label=f"support ~ [{t_lo:.2f}, {t_hi:.2f}]")
    ax.axvline(t_hi, color="k", ls="--", lw=0.8, alpha=0.5)
    ax.set_xlabel("t")
    ax.set_ylabel("A(t)")
    ax.set_title(rf"$A(t)$ for $(i,j)=({i},{j})$  "
                 rf"— $w_1={w1:+.3f},\;w_2={w2:+.3f},\;b={b:+.3f}$")
    ax.grid(alpha=0.4)
    ax.legend()
    plt.tight_layout()
    out_path = "05b_compute_A.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\nSaved plot -> {out_path}")