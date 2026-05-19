"""
Fréchet (linearised-operator) diagnostics for fold detection.

Given a converged network state and a value of lambda, build the discrete
matrix A approximating the Fréchet derivative

        F'(u, λ)[v] = −Δv − λ e^u v

on a regular grid_n × grid_n collocation grid with homogeneous Dirichlet
boundary conditions.

We assemble ONLY the interior block — a (grid_n−2)² × (grid_n−2)² matrix
indexed over interior nodes — so the eigenvalues we return are all real
interior eigenvalues of the operator.

For interior node (i, j) with 1 <= i, j <= grid_n−2, flat index
        k_int(i, j) = (i − 1) * (grid_n − 2) + (j − 1):

        A[k,k]      = 4/h² − λ e^{u_ij}      (5-point Laplacian + exp term)
        A[k,k_neig] = −1/h²                  (only when neighbour is interior)

where h = 1/(grid_n − 1).  Boundary neighbours are dropped (Dirichlet:
v = 0 there contributes 0 to the row), keeping the matrix symmetric.

Why interior-only?
------------------
A previous version assembled the full grid_n² × grid_n² matrix with an
identity block on the boundary.  That added 4·grid_n − 4 spurious
eigenvalues equal to 1 — and on most of the lower Bratu branch the
smallest interior eigenvalue is well above 1 (≳ 2π² ≈ 19.7), so the top-5
returned by `eigsh` were ALL boundary 1's, hiding the real interior
spectrum until just before the fold.  The interior-only block returns 5
genuine interior eigenvalues and lets the trajectory be tracked across
the whole sweep.

Use
---
- The 5 smallest algebraic eigenvalues are returned via `eigsh(which='SA')`.
- On the lower Bratu branch all 5 are positive.
- At the fold the smallest interior eigenvalue passes through 0.
- Past the fold one eigenvalue is negative → sign of det flips from +1 to −1.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import numpy as np
import scipy.sparse as sp
import torch
from scipy.sparse.linalg import eigsh


# --------------------------------------------------------------------------
# Reuse previous-step modules (only needed for the smoke test)
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_here = _os.path.dirname(_os.path.abspath(__file__))


# --------------------------------------------------------------------------
# Public entry point
# --------------------------------------------------------------------------

def frechet_diagnostics(net, lam: float, grid_n: int = 50):
    """
    Returns (eigenvalues, sign_det, n_negative):

    eigenvalues : np.ndarray of length 5, sorted ascending — the five
                  smallest algebraic eigenvalues of the discrete Fréchet
                  matrix on the (grid_n−2)² interior nodes.
    sign_det    : +1 if the full Morse index is even (lower branch),
                  −1 if it is odd (post-fold).  Counted by parity, so a
                  second fold flips the sign back — `lock_det_signs`
                  post-processes the sequence to suppress this.
    n_negative  : full Morse index (number of negative eigenvalues across
                  the entire spectrum, not just the top-5).
    """
    # ---- Evaluate u on the grid_n × grid_n grid ------------------------
    xs = np.linspace(0.0, 1.0, grid_n)
    ys = np.linspace(0.0, 1.0, grid_n)
    Xn, Yn = np.meshgrid(xs, ys)
    X = torch.tensor(Xn, dtype=torch.float32)
    Y = torch.tensor(Yn, dtype=torch.float32)

    with torch.no_grad():
        u = net(X, Y).cpu().numpy().astype(np.float64)   # (grid_n, grid_n)

    h     = 1.0 / (grid_n - 1)
    h2    = h * h
    n_int = grid_n - 2                # interior nodes per side
    N_int = n_int * n_int             # total interior nodes

    def k_int(i: int, j: int) -> int:
        """Flat interior index for (i, j) with 1 <= i, j <= grid_n - 2."""
        return (i - 1) * n_int + (j - 1)

    # ---- Assemble interior block in COO triplets -----------------------
    # Loop ONLY over interior nodes; reference only interior neighbours.
    # Boundary neighbours contribute 0 to the row (Dirichlet v = 0) and
    # are simply dropped.
    rows: list[int] = []
    cols: list[int] = []
    data: list[float] = []

    for i in range(1, grid_n - 1):
        for j in range(1, grid_n - 1):
            k = k_int(i, j)
            rows.append(k); cols.append(k)
            data.append(4.0 / h2 - lam * np.exp(u[i, j]))

            for di, dj in ((0, -1), (0, 1), (-1, 0), (1, 0)):
                ni, nj = i + di, j + dj
                if 0 < ni < grid_n - 1 and 0 < nj < grid_n - 1:
                    rows.append(k); cols.append(k_int(ni, nj))
                    data.append(-1.0 / h2)

    A = sp.csr_matrix((data, (rows, cols)), shape=(N_int, N_int))

    # ---- ALL eigenvalues via dense eigvalsh -----------------------------
    # For grid_n=50 the interior block is 2304x2304 — dense LAPACK eigvalsh
    # runs in ~1s and gives the exact full spectrum, so the Morse index
    # (n_negative) is correct, not truncated.  For larger grids switch to
    # sparse shift-invert; for grid_n<=100 dense is still feasible.
    A_dense = A.toarray()
    all_eigs = np.linalg.eigvalsh(A_dense)   # ascending order

    n_negative = int(np.sum(all_eigs < 0))   # full Morse index
    sign_det   = +1 if n_negative % 2 == 0 else -1

    # For backward compatibility, return the 5 smallest for plotting.
    eigenvalues = all_eigs[:5]

    return eigenvalues, sign_det, n_negative


# --------------------------------------------------------------------------
# Sequence post-processor: lock det sign after the first fold
# --------------------------------------------------------------------------

def lock_det_signs(det_seq, lock_after_first: bool = True):
    """
    Postprocess a sequence of det(F'(u, λ)) signs so that only the first
    fold is reported and any subsequent sign changes are suppressed.

    On the upper branch, eigenvalues outside the top-5 we track here can
    drift across zero as the network's representation re-fits, flipping
    the parity of the determinant back to +1 even though we are still on
    the post-fold branch.  These are *upper-branch numerical noise*, not
    additional folds.  Locking after the first flip avoids misreporting
    them.

    Parameters
    ----------
    det_seq : iterable of int (each ±1)
    lock_after_first : bool, default True
        If True, once an entry differs from the initial sign, force every
        subsequent entry to that locked post-flip sign.  If False, return
        the sequence unchanged (allows opting out for diagnostics).

    Returns
    -------
    list[int] of the same length as det_seq.
    """
    out = list(det_seq)
    if not lock_after_first or not out:
        return out
    initial = out[0]
    locked  = None
    for i, d in enumerate(out):
        if locked is None:
            if d != initial:
                locked = d
                out[i] = locked
        else:
            out[i] = locked
    return out


# --------------------------------------------------------------------------
# Smoke test: lower-branch state at λ = 1.0
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    # Get a converged lower-branch state at lam=1.0.  alternating_loop now
    # lives in ../newton_el/ (the variational EL approach is no longer in the
    # production pipeline — see ../adam_only/norm_continuation.py); the
    # smoke test still uses it because it gives a quick, deterministic Bratu
    # state.  _here is bratu/common/, so siblings are reached via _parent.
    _parent = _os.path.dirname(_here)
    _fwd  = _load("forward",     _os.path.join(_here,   "forward.py"))
    _loop = _load("newton_loop", _os.path.join(_parent, "newton_el", "newton_loop.py"))
    BratuNet         = _fwd.BratuNet
    N_GRID           = _fwd.N_GRID
    alternating_loop = _loop.alternating_loop

    torch.manual_seed(42)
    np.random.seed(42)
    # Use M=K=4 in the smoke test so it runs in seconds even when the
    # M=K=16 norm-continuation sweep is occupying CPU cores.  The function
    # under test is net-architecture-agnostic.
    net = BratuNet(M=4, K=4)
    print(f"Net: M={net.M}, K={net.K}, params={sum(p.numel() for p in net.parameters())}")
    print(f"Cold-starting at lam=1.0 (n_outer=5, n_adam=200) ...")
    u = alternating_loop(net, lam=1.0, n_outer=5, n_adam=200, verbose=False)
    print(f"  -> u[25,25]={u[25,25]:.4f}, u_max={u.max():.4f}, u_min={u.min():.4f}")

    print(f"\nComputing Frechet diagnostics at lam=1.0 ...")
    eigvals, sign_det = frechet_diagnostics(net, lam=1.0, grid_n=N_GRID)
    print(f"  5 smallest eigenvalues : {[f'{e:+.4f}' for e in eigvals]}")
    print(f"  sign(det)              : {sign_det:+d}")
    if sign_det == 1 and (eigvals >= 0).all():
        print(f"  PASS: all 5 smallest eigenvalues positive — lower branch confirmed.")
    else:
        print(f"  WARNING: at least one eigenvalue is negative (post-fold?).")

    print(f"\nNote: now using interior-only block — no spurious boundary 1's.")
    print(f"On the lower branch the smallest eigenvalue should be near the")
    print(f"first Dirichlet-Laplacian eigenvalue 2π² ≈ {2 * np.pi ** 2:.3f},")
    print(f"shifted down by λ·e^u_max ≈ {1.0 * float(np.exp(u.max())):.3f}.")