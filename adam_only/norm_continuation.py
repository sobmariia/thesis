"""
Norm continuation (PINN residual loss, pure-Adam baseline).

Instead of using lambda as the continuation parameter (which fails at the
fold and traps the loop in u=0 saddles for the variational formulation),
we prescribe the RMS norm s = ||u||_rms and let lambda be a learnable
scalar.  The thesis (§2.4.3) reports this as the most reliable of the
three continuation strategies.

Loss — PINN residual
--------------------
Important: the variational L = J + ... formulation the user originally
asked for is unbounded below in (lam, u) space (Adam can drive J → -∞ by
growing lam together with u, regardless of the norm penalty).  We follow
the thesis (and bratu/model_refactored.ipynb) and use the squared PDE
residual instead:

    L(theta, ell, sigma1, sigma2 ; s) =
        ∑_{interior} (u_xx + u_yy + λ e^u)² h²        [PINN residual]
        + α_bc ∑_{∂Ω} u² h                              [Dirichlet penalty]
        + β_norm (||u||_rms - s)²,                      [norm constraint]

with λ = exp(ell) and ||u||_rms = sqrt(mean(u²)).  This loss is bounded
below by 0 and minimised at the actual Bratu solution at norm s.

Per outer iteration:
    Single Adam phase on EVERYTHING — (theta, ell, sigma_1, sigma_2)
    minimising PINN residual + BC penalty + norm constraint together.

The σ_1 EL solver (el_solve.py) and σ_2 EL solver (solve_sigma2.py)
remain available for the thesis discussion as theoretically correct
level-set decompositions of the variational functional J = ½‖∇u‖² − λ∫eᵘ.
But the alternating Adam-on-PINN + Newton-on-EL scheme caps λ_peak below
the network's expressive capacity, because the two losses have different
critical-point sets off-criticality (see thesis discussion).  This
production driver therefore drops both EL phases and lets Adam descend
the single PINN-residual loss on every parameter at once.

Output (mirrors the Newton-EL driver, newton_sweep.py):
    - 4-panel bifurcation diagram: λ→u_mid, s→λ, smallest Fréchet
      eigenvalue μ_1, determinant sign step function.
    - 3D-surface snapshots of u(x,y) at every (integer-λ, branch)
      crossing along the path, saved under results/solutions/.
    - Per-step checkpoints so the snapshots can be re-rendered offline.
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from scipy.signal import savgol_filter


# --------------------------------------------------------------------------
# Reuse previous-step modules
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

_here    = _os.path.dirname(_os.path.abspath(__file__))   # bratu/adam_only/
_parent  = _os.path.dirname(_here)                        # bratu/
_common  = _os.path.join(_parent, "common")               # bratu/common/
_results = _os.path.join(_here,   "results")              # bratu/adam_only/results/

_fwd  = _load("forward",       _os.path.join(_common, "forward.py"))
_wu   = _load("weight_update", _os.path.join(_common, "weight_update.py"))
_fre  = _load("frechet",       _os.path.join(_common, "frechet_diagnostics.py"))

BratuNet            = _fwd.BratuNet
N_GRID              = _fwd.N_GRID
make_xy_leaf        = _wu.make_xy_leaf
frechet_diagnostics = _fre.frechet_diagnostics

device = torch.device("cpu")


# --------------------------------------------------------------------------
# Norm-constrained loss
# --------------------------------------------------------------------------

def norm_constrained_loss(
    net,
    xy:        torch.Tensor,
    X:         torch.Tensor,
    Y:         torch.Tensor,
    ell:       torch.Tensor,
    s_target:  float,
    alpha_bc:  float = 100.0,
    beta_norm: float = 100.0,
):
    """
    PINN residual + BC penalty + norm constraint.

    Returns (total, loss_pde, bc_term, norm_term, lam, u, u_rms).

    lam = exp(ell), so lam > 0 always.  ||u||_rms = sqrt(mean(u²)).

    With hard Dirichlet masking in BratuNet.forward (u = sin(πx)sin(πy) *
    u_θ), the bc_term is ≈ 0 by construction.  The α_bc * bc_term part of
    the loss is kept harmless so this same loss function works with both
    soft-BC and hard-BC versions of the network — turn α_bc up if you
    are using a soft-BC forward.
    """
    N = X.shape[0]
    h = 1.0 / (N - 1)
    area = h * h

    u = net(X, Y)

    u_xx_int = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (h * h)
    u_yy_int = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (h * h)
    u_int    = u[1:-1, 1:-1]

    lam = torch.exp(ell)

    # ---- PINN residual on interior nodes only -------------------------
    R = u_xx_int + u_yy_int + lam * torch.exp(u_int)
    loss_pde = (R ** 2).sum() * area

    # ---- Dirichlet BC penalty (boundary u → 0); ≈ 0 under hard masking
    bc_mask = torch.zeros_like(u)
    bc_mask[0,    :] = 1.0
    bc_mask[-1,   :] = 1.0
    bc_mask[:,    0] = 1.0
    bc_mask[:,   -1] = 1.0
    bc_term = (bc_mask * u ** 2).sum() * h

    # ---- Norm constraint ----------------------------------------------
    u_rms = torch.sqrt(torch.mean(u ** 2))
    norm_term = (u_rms - s_target) ** 2

    total = loss_pde + alpha_bc * bc_term + beta_norm * norm_term
    return total, loss_pde, bc_term, norm_term, lam, u, u_rms


# --------------------------------------------------------------------------
# Continuation driver
# --------------------------------------------------------------------------

def norm_continuation(
    net,
    s_values,
    beta_norm_init:  float = 100.0,
    beta_norm_min:   float = 100.0,
    beta_norm_max:   float = 10000.0,
    beta_grow:       float = 1.5,
    beta_shrink:     float = 1.2,
    grow_thresh:     float = 0.05,
    shrink_thresh:   float = 0.02,
    n_outer_max:     int   = 5,
    n_adam:          int   = 300,
    lr:              float = 1e-3,
    alpha_bc:        float = 100.0,
    A_thresh:        float = 1e-6,
    ell_init:        float = 0.0,
    norm_tol:        float = 0.05,
    grid_n:          int   = N_GRID,
    grid_n_frechet:  int   = 50,
    out_path:        str   = "07_norm_continuation.png",
    verbose:         bool  = False,
):
    """
    Sweep through s_values (target ||u||_rms), warm-starting the same net
    each step.

    Returns (s_arr, lam_arr, u_mid_arr, fold_s, fold_s_frechet,
             eig_arr, det_arr, n_neg_arr).

    Frechet operator size
    ---------------------
    The discrete Frechet operator F'(u, λ) = −Δ − λ e^u is assembled on a
    grid of size `grid_n_frechet` (default 50, regardless of the network's
    own grid_n).  This keeps the dense eigvalsh in frechet_diagnostics.py tractable
    — at grid_n=50 the interior block is 2304×2304 and eigvalsh takes a
    few seconds; at grid_n=70 it would be ~10× slower.

    Adaptive beta_norm
    ------------------
    The norm penalty coefficient is adapted within each s step:
        - reset to beta_norm_init at the start of every new s value;
        - after each outer iter, if |u_rms - s| > grow_thresh,
              beta_norm *= beta_grow   (capped at beta_norm_max);
        - if |u_rms - s| < shrink_thresh,
              beta_norm /= beta_shrink (floored at beta_norm_min).
    """
    xy, X, Y = make_xy_leaf(n_grid=grid_n)
    mid      = grid_n // 2

    ell = nn.Parameter(torch.tensor(ell_init, dtype=torch.float32, device=device))

    s_arr     = []
    lam_arr   = []
    u_mid_arr = []
    eig_arr   = []     # list of (5,) arrays — five smallest Fréchet eigvals
    det_arr   = []     # list of int — sign of det(F'(u, λ))
    n_neg_arr = []     # list of int — Morse index (number of negative eigvals)

    print("=" * 140)
    print(f"norm-continuation (pure-Adam baseline):  "
          f"{len(s_values)} target norms in "
          f"[{float(s_values[0]):.3f}, {float(s_values[-1]):.3f}]")
    print(f"  adaptive beta_norm: init={beta_norm_init}, "
          f"[{beta_norm_min}, {beta_norm_max}],  "
          f"grow×{beta_grow} if |Δrms|>{grow_thresh},  "
          f"shrink/{beta_shrink} if |Δrms|<{shrink_thresh}")
    print(f"  n_outer_max={n_outer_max}, n_adam={n_adam}, "
          f"lr={lr},  ell_init={ell_init:.3f}, norm_tol={norm_tol}")
    print(f"  network grid_n={grid_n}, Fréchet grid_n_frechet={grid_n_frechet}")
    print("=" * 140)
    print(f"{'k':>3}  {'s':>7}  {'lam':>10}  {'u_mid':>8}  {'u_rms':>8}  "
          f"{'|Δrms|':>8}  {'β_end':>9}  {'outers':>6}  "
          f"{'eig1':>9}  {'eig2':>9}  {'eig3':>9}  {'eig4':>9}  {'eig5':>9}  "
          f"{'det':>4}  {'n_neg':>5}  fold")
    print("-" * 140)

    fold_s_first    = None    # s where λ first decreases (3-in-a-row test)
    fold_s_frechet  = None    # s where det(F'(u,λ)) first flips +1 → −1
    prev_det_sign   = +1      # last seen sign — used to detect the flip
    first_fold_step = None    # k_step at first fold — locks branch label
    saved_snapshots = set()   # (int_lam, branch) combos already saved

    ckpt_dir = _os.path.join(_here, "checkpoints")
    _os.makedirs(ckpt_dir, exist_ok=True)
    _os.makedirs(_os.path.join(_results, "solutions"), exist_ok=True)

    for k_step, s_val in enumerate(s_values):
        s_target = float(s_val)
        n_outer_used = 0
        u_rms_now = float("nan")
        beta_norm = beta_norm_init     # reset adaptive penalty per s

        for outer in range(1, n_outer_max + 1):
            n_outer_used = outer
            # ---- Single Adam phase: everything trainable together ---------
            for p in list(net.sigma1) + list(net.sigma2):
                p.requires_grad = True
            for p in (net.W, net.b, net.a, net.d):
                p.requires_grad = True
            ell.requires_grad = True

            opt = optim.Adam(
                [net.W, net.b, net.a, net.d, ell]
                + list(net.sigma1) + list(net.sigma2),
                lr=lr,
            )
            for _ in range(n_adam):
                opt.zero_grad()
                total, loss_pde, bc, norm_t, lam, u, u_rms = norm_constrained_loss(
                    net, xy, X, Y, ell, s_target,
                    alpha_bc=alpha_bc, beta_norm=beta_norm,
                )
                total.backward()
                opt.step()

            # Per-outer convergence check on |u_rms - s|.
            _, _, _, _, _, u_post, u_rms_post = norm_constrained_loss(
                net, xy, X, Y, ell, s_target,
                alpha_bc=alpha_bc, beta_norm=beta_norm,
            )
            u_rms_now = float(u_rms_post.item())
            delta_rms = abs(u_rms_now - s_target)

            if delta_rms > grow_thresh:
                beta_norm = min(beta_norm * beta_grow, beta_norm_max)
            elif delta_rms < shrink_thresh:
                beta_norm = max(beta_norm / beta_shrink, beta_norm_min)

            if verbose:
                u_mid_now_v = float(u_post[mid, mid].item())
                print(f"      outer {outer}: lam={float(torch.exp(ell)):.3f}, "
                      f"u_mid={u_mid_now_v:.4f}, u_rms={u_rms_now:.4f}, "
                      f"|Δrms|={delta_rms:.4f},  β={beta_norm:.1f}")

            if delta_rms < norm_tol:
                break

        # Final values for this s
        total, loss_pde, bc, norm_t, lam, u, u_rms = norm_constrained_loss(
            net, xy, X, Y, ell, s_target,
            alpha_bc=alpha_bc, beta_norm=beta_norm,
        )
        u_mid_now = float(u[mid, mid].item())
        lam_now   = float(lam.item())
        u_rms_now = float(u_rms.item())

        # Fréchet diagnostics — eigenvalues, det sign, and full Morse index
        eigvals, det_sign, n_neg = frechet_diagnostics(
            net, lam_now, grid_n=grid_n_frechet,
        )

        # ---- λ-peak fold detection ----------------------------------------
        fold_arm  = 3.0
        peak_so_far = max(lam_arr) if len(lam_arr) > 0 else 0.0
        three_decreasing = (
            len(lam_arr) >= 3
            and lam_arr[-3] > lam_arr[-2]
            and lam_arr[-2] > lam_arr[-1]
            and lam_arr[-1] > lam_now
        )
        fold_str = ""
        if peak_so_far >= fold_arm and three_decreasing:
            if fold_s_first is None:
                fold_s_first = s_target
                fold_str = "  <-- FOLD (λ-peak)"
                print(f"\n*** λ-PEAK FOLD at s={s_target:.4f}:  "
                      f"λ trajectory {lam_arr[-3]:.3f} → {lam_arr[-2]:.3f} → "
                      f"{lam_arr[-1]:.3f} → {lam_now:.3f}  "
                      f"(peak λ={peak_so_far:.3f}) ***\n")
            elif fold_s_frechet is None:
                fold_str = "  (post λ-peak fold)"

        # ---- Fréchet sign-flip fold confirmation --------------------------
        if det_sign == -1 and prev_det_sign == +1:
            if fold_s_frechet is None:
                fold_s_frechet = s_target
                first_fold_step = k_step    # lock branch label here
            fold_str = (fold_str + "  <-- FOLD (det sign flip)").lstrip()
            print(f"\n*** FRÉCHET FOLD at s={s_target:.4f}:  "
                  f"det(F'(u,λ)) flipped +1 → −1, "
                  f"smallest eigenvalue = {eigvals[0]:+.4e}, λ={lam_now:.4f} ***\n")
        prev_det_sign = det_sign

        s_arr.append(s_target)
        lam_arr.append(lam_now)
        u_mid_arr.append(u_mid_now)
        eig_arr.append(eigvals)
        det_arr.append(det_sign)
        n_neg_arr.append(n_neg)

        print(f"{k_step:3d}  {s_target:7.4f}  {lam_now:10.4f}  "
              f"{u_mid_now:8.4f}  {u_rms_now:8.4f}  "
              f"{abs(u_rms_now - s_target):8.4f}  {beta_norm:9.1f}  "
              f"{n_outer_used:6d}  "
              f"{eigvals[0]:+9.3e}  {eigvals[1]:+9.3e}  {eigvals[2]:+9.3e}  "
              f"{eigvals[3]:+9.3e}  {eigvals[4]:+9.3e}  "
              f"{det_sign:+4d}  {n_neg:5d}{fold_str}")

        # ---- Save 4-panel bifurcation diagram (overwritten each step) ----
        _save_plot(s_arr, lam_arr, u_mid_arr, out_path,
                   fold_s=fold_s_first, fold_s_frechet=fold_s_frechet,
                   eig_arr=eig_arr, det_arr=det_arr)

        # ---- Per-step checkpoint -------------------------------------------
        torch.save(
            net.state_dict(),
            _os.path.join(ckpt_dir, f"adam_step_{k_step:03d}.pt"),
        )

        # ---- Integer-λ crossing snapshot (3D surface only) -----------------
        # Fold-locked branch label: once past the first fold, stay 'upper'.
        # Save-once: each (int_lam, branch) combo is written exactly once,
        # so later steps cannot overwrite earlier ones.
        int_lam_now = int(lam_now)
        branch = "lower" if first_fold_step is None else "upper"
        snapshot_key = (int_lam_now, branch)
        if snapshot_key not in saved_snapshots:
            saved_snapshots.add(snapshot_key)
            with torch.no_grad():
                u_np = u.detach().cpu().numpy()
                X_np = X.detach().cpu().numpy()
                Y_np = Y.detach().cpu().numpy()

            fig_h = plt.figure(figsize=(7, 5.5))
            ax_3d = fig_h.add_subplot(1, 1, 1, projection="3d")
            ax_3d.plot_surface(X_np, Y_np, u_np, cmap="hot",
                               rstride=1, cstride=1, edgecolor="none",
                               linewidth=0, antialiased=True)
            ax_3d.set_xlabel("x"); ax_3d.set_ylabel("y"); ax_3d.set_zlabel("u")
            ax_3d.set_title(
                rf"$u(x,y)$ at $\lambda \approx {lam_now:.2f}$, "
                rf"$s={s_target:.3f}$, {branch} branch",
                fontsize=12,
            )
            snap_path = _os.path.join(
                _results, "solutions",
                f"u_lam{int_lam_now:02d}_{branch}.png"
            )
            fig_h.tight_layout()
            fig_h.savefig(snap_path, dpi=150)
            plt.close(fig_h)

    return (
        np.asarray(s_arr),
        np.asarray(lam_arr),
        np.asarray(u_mid_arr),
        fold_s_first,
        fold_s_frechet,
        np.asarray(eig_arr),
        np.asarray(det_arr),
        np.asarray(n_neg_arr),
    )


# --------------------------------------------------------------------------
# Plot helper — four-panel diagram matching newton_sweep.py output
# --------------------------------------------------------------------------

def _save_plot(s_arr, lam_arr, u_mid_arr, out_path: str, fold_s=None,
               fold_s_frechet=None, eig_arr=None, det_arr=None,
               skip_first: int = 2, dpi: int = 300,
               lock_after_first: bool = True):
    """
    Four panels:
      [0] Bifurcation diagram λ → u_mid (smoothed λ, full data)
      [1] Continuation path s → λ (smoothed)
      [2] Smallest Fréchet eigenvalue μ_1 (symlog) — single curve, single
          zero crossing at the fold
      [3] Determinant sign step function along the path (with
          lock_det_signs to suppress upper-branch parity flips)

    λ post-processing for plot only — log keeps raw values:
      1. Savitzky–Golay smoothing (window=5, polyorder=2) — same window as
         the Newton-EL plot.
      2. Single-step outlier replacement.
    """
    LAM_ANALYTIC = 6.81
    LEFT_SKIP    = 0

    lam_np = np.asarray(lam_arr, dtype=float)
    if lam_np.size >= 5:
        lam_smooth = savgol_filter(lam_np, window_length=5, polyorder=2)
    else:
        lam_smooth = lam_np.copy()

    for k in range(1, lam_smooth.size - 1):
        if abs(lam_smooth[k] - lam_smooth[k - 1]) > 1.5:
            lam_smooth[k] = 0.5 * (lam_smooth[k - 1] + lam_smooth[k + 1])

    s_arr_np   = np.asarray(s_arr,    dtype=float)
    u_mid_np   = np.asarray(u_mid_arr, dtype=float)

    if det_arr is not None:
        det_arr = _fre.lock_det_signs(det_arr, lock_after_first=lock_after_first)

    fig, axes = plt.subplots(2, 2, figsize=(12.0, 10.0), constrained_layout=False)
    axes = axes.flatten()

    # ---- Panel 0: bifurcation diagram λ → u_mid (skip first 3) ------------
    if lam_np.size > LEFT_SKIP:
        lam_left   = lam_np[LEFT_SKIP:]      # raw λ, not smoothed
        u_mid_left = u_mid_np[LEFT_SKIP:]
    else:
        lam_left, u_mid_left = lam_np, u_mid_np
    axes[0].plot(lam_left, u_mid_left, "bo-", ms=4, lw=1.4)
    axes[0].set_xlabel(r"$\lambda$ (learned, smoothed)")
    axes[0].set_ylabel(r"$u(x^*)$,  $x^* = (0.5, 0.5)$")
    axes[0].set_title(r"Bratu bifurcation $\lambda \to u(x^*)$")
    axes[0].grid(alpha=0.4)

    # ---- Panel 1: continuation path s → λ (smoothed, full range) ----------
    axes[1].plot(s_arr_np, lam_smooth, "g.-", ms=4, lw=1.4,
                 label=r"learned $\lambda$ (Sav-Gol w=5)")
    axes[1].axhline(LAM_ANALYTIC, color="gray", ls="--", lw=1.4,
                    label=rf"analytic $\lambda^* = {LAM_ANALYTIC}$")
    if fold_s is not None:
        axes[1].axvline(fold_s, color="r", ls="--", lw=1.2,
                        label=rf"$\lambda$-peak fold ($s={fold_s:.3f}$)")
    if fold_s_frechet is not None:
        axes[1].axvline(fold_s_frechet, color="purple", ls=":", lw=1.5,
                        label=rf"Fréchet fold ($s={fold_s_frechet:.3f}$)")
    axes[1].set_xlabel(r"target norm $s = \|u\|_{\rm rms}$")
    axes[1].set_ylabel(r"learned $\lambda$")
    axes[1].set_title(r"Continuation path $s \to \lambda$")
    axes[1].grid(alpha=0.4)
    axes[1].legend(loc="best", fontsize=8)

    # ---- Panel 2: SMALLEST Fréchet eigenvalue μ_1 vs s --------------------
    panel2_drawn = False
    if eig_arr is not None:
        eig_np = np.asarray(eig_arr, dtype=float)
        if eig_np.ndim == 2 and eig_np.shape[1] >= 1 and eig_np.shape[0] >= 2:
            series = eig_np[:, 0]   # smallest eigenvalue μ_1
            axes[2].plot(s_arr_np, series, "-o", ms=2.5, lw=1.2,
                         color="tab:red", label=r"$\mu_1$ (smallest)")
            signs = np.sign(series)
            cross = np.where(np.diff(signs) != 0)[0]
            for ci in cross:
                s_a, s_b = s_arr_np[ci], s_arr_np[ci + 1]
                y_a, y_b = series[ci], series[ci + 1]
                if y_b - y_a != 0:
                    s_zero = s_a + (-y_a) * (s_b - s_a) / (y_b - y_a)
                else:
                    s_zero = 0.5 * (s_a + s_b)
                axes[2].plot(s_zero, 0.0, marker="X", ms=14,
                             mfc="white", mec="tab:red", mew=1.8,
                             zorder=6, label=rf"$\mu_1 = 0$ at $s={s_zero:.3f}$")
            axes[2].axhline(0.0, color="k", ls="--", lw=1.4, alpha=0.95,
                            zorder=4)
            if fold_s_frechet is not None:
                axes[2].axvline(fold_s_frechet, color="purple", ls=":", lw=1.5,
                                label=rf"Fréchet fold ($s={fold_s_frechet:.3f}$)")
            axes[2].set_xlabel(r"target norm $s = \|u\|_{\rm rms}$")
            axes[2].set_ylabel(r"smallest eigenvalue $\mu_1$")
            axes[2].set_yscale("symlog", linthresh=1.0)
            axes[2].set_title(r"Smallest Fréchet eigenvalue  $\mu_1$  (symlog)")
            axes[2].grid(alpha=0.4, which="both")
            axes[2].legend(fontsize=8, loc="best")
            panel2_drawn = True
    if not panel2_drawn:
        axes[2].set_visible(False)

    # ---- Panel 3: determinant sign step function --------------------------
    panel3_drawn = False
    if det_arr is not None:
        det_np = np.asarray(det_arr, dtype=float)
        if det_np.size >= 2:
            for k in range(len(s_arr_np) - 1):
                seg_color = "tab:red" if det_np[k] < 0 else "tab:blue"
                axes[3].plot([s_arr_np[k], s_arr_np[k + 1]],
                             [det_np[k], det_np[k]],
                             color=seg_color, lw=2.4)
                if det_np[k] != det_np[k + 1]:
                    axes[3].plot([s_arr_np[k + 1], s_arr_np[k + 1]],
                                 [det_np[k], det_np[k + 1]],
                                 color="k", lw=0.7, alpha=0.6)
            for k in range(len(s_arr_np)):
                pt_color = "tab:red" if det_np[k] < 0 else "tab:blue"
                axes[3].plot(s_arr_np[k], det_np[k], "o", color=pt_color, ms=4)
            axes[3].axhline(0.0, color="k", ls="--", lw=1.0, alpha=0.7)
            sign_changes = np.where(np.diff(det_np) != 0)[0]
            for n_fold, ci in enumerate(sign_changes, start=1):
                s_fold = float(s_arr_np[ci + 1])
                axes[3].axvline(s_fold, color="purple", ls=":", lw=1.2, alpha=0.7)
                axes[3].annotate(
                    f"fold {n_fold}\n$s={s_fold:.2f}$",
                    xy=(s_fold, det_np[ci + 1]),
                    xytext=(4, 8 if det_np[ci + 1] > 0 else -22),
                    textcoords="offset points",
                    fontsize=8, color="purple",
                )
            axes[3].set_xlabel(r"target norm $s = \|u\|_{\rm rms}$")
            axes[3].set_ylabel(r"$\mathrm{sgn}\,\det F'(u,\lambda)$")
            axes[3].set_title("Determinant sign along path  (+1 lower, −1 post-fold)")
            axes[3].set_yticks([-1, 0, 1])
            axes[3].set_ylim(-1.4, 1.4)
            axes[3].grid(alpha=0.4)
            panel3_drawn = True
    if not panel3_drawn:
        axes[3].set_visible(False)

    lam_peak = float(np.max(lam_np)) if lam_np.size > 0 else float("nan")
    fig.suptitle(
        rf"Bratu bifurcation: Adam-only norm continuation  "
        rf"($\lambda^* \approx {lam_peak:.1f}$, analytic $\lambda^* = {LAM_ANALYTIC}$)",
        fontsize=13,
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    plt.savefig(out_path, dpi=dpi)
    plt.close(fig)


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(42)
    np.random.seed(42)

    _os.makedirs(_os.path.join(_here, "checkpoints"), exist_ok=True)
    _os.makedirs(_results, exist_ok=True)

    net = BratuNet(M=16, K=16).to(device)
    print(f"Net: M={net.M}, K={net.K}, "
          f"params: {sum(p.numel() for p in net.parameters())}")

    # Same s range as the Newton-EL sweep so the two diagrams compare
    # apples-to-apples.  If you want a faster baseline, drop the upper
    # endpoint to ~3.5.
    s_values = np.linspace(0.05, 3.00, 30)
    out_png = _os.path.join(_results, "07_thesis_figure.png")

    (s_arr, lam_arr, u_mid_arr,
     fold_s, fold_s_frechet,
     eig_arr, det_arr, n_neg_arr) = norm_continuation(
        net, s_values,
        beta_norm_init=100.0,
        beta_norm_min=100.0,
        beta_norm_max=10000.0,
        beta_grow=1.5,
        beta_shrink=1.2,
        grow_thresh=0.05,
        shrink_thresh=0.02,
        n_outer_max=8, n_adam=500,
        lr=1e-3, alpha_bc=100.0, A_thresh=1e-6,
        ell_init=float(np.log(0.5)),
        norm_tol=0.05,
        grid_n=70,
        grid_n_frechet=50,
        out_path=out_png,
        verbose=False,
    )

    print()
    print("=" * 78)
    print(f"Norm continuation complete: {len(s_arr)} steps")
    print(f"  s range     : [{s_arr.min():.3f}, {s_arr.max():.3f}]")
    print(f"  lambda range: [{lam_arr.min():.3f}, {lam_arr.max():.3f}]")
    print(f"  u_mid range : [{u_mid_arr.min():.4f}, {u_mid_arr.max():.4f}]")
    print(f"  diagram     : {_os.path.basename(out_png)}")

    lam_max_idx     = int(np.argmax(lam_arr))
    s_at_lam_peak   = float(s_arr[lam_max_idx])
    print(f"  λ peaks at  : s={s_at_lam_peak:.3f},  λ*={lam_arr[lam_max_idx]:.3f}")
    if fold_s is not None:
        print(f"  λ-peak fold : s={fold_s:.3f}  (3 consecutive λ-decreases)")
    else:
        print(f"  λ-peak fold : not detected within s range")
    if fold_s_frechet is not None:
        print(f"  Fréchet fold: s={fold_s_frechet:.3f}  (det(F') flipped +1 → −1)")
    else:
        print(f"  Fréchet fold: not detected within s range")

    if fold_s is not None and fold_s_frechet is not None:
        agree = abs(fold_s - fold_s_frechet)
        print(f"  |Δs| between the two fold detectors = {agree:.3f}  "
              f"({'AGREE' if agree <= 2 * (s_arr[1] - s_arr[0]) else 'DISAGREE'} "
              f"within ≤ 2 grid steps)")

    state_path = _os.path.join(_results, "07_final_net.pt")
    torch.save(net.state_dict(), state_path)
    print(f"  state dict  : saved -> {_os.path.basename(state_path)}")