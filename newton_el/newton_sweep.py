"""
Norm continuation with the Newton-EL alternating loop.

Companion to bratu/adam_only/norm_continuation.py.  Same continuation
parameter (target RMS norm s) and same loss surface (PINN residual + BC +
norm constraint), but σ_{1,ij} are updated via the level-set Euler-Lagrange
Newton solve (el_solve.py) instead of Adam.

Per outer iteration:
    1. Adam on (theta, ell, σ_2) for n_adam steps,  σ_1 frozen.
       Loss = (u_xx + u_yy + λ e^u)² h² + α_bc · BC + β_norm · (||u||_rms − s)².
    2. For every (i, j): solve_EL_sigma1 (lambda = exp(ell)) and copy the
       result back with adaptive damping (||Δσ_1||_inf ≤ sigma1_damping_cap).
    3. Adapt β_norm against |u_rms − s|.

Why σ_2 is not updated by EL Newton in this driver:
    Earlier iterations included a Phase 2b that called solve_EL_sigma2 for
    every i.  That destabilised the continuation: σ_2 is global (each σ_{2,i}
    affects every neuron's output), so Newton-EL jumps for σ_2 broke the
    warm-start property between consecutive s-values, producing
    non-monotonic λ trajectories on the upper branch.  σ_2 in Adam preserves
    continuity by construction (small gradient steps).  The σ_2 EL formulation
    in solve_sigma2.py remains correct and is available as a verification
    tool at fixed (λ, network) — just not used in the continuation driver.

Why the Adam loss is the PINN residual, not the variational J:
    The σ_1 EL solver in el_solve.py is derived from J = ∫[½|∇u|² − λ e^u].  An earlier
    attempt used J as the Adam loss too, for consistency.  But J is unbounded
    below w.r.t. λ (∂J/∂λ = −∫e^u < 0 always), so Adam pushes ell → +∞ with
    no upper bound.  The squared PDE residual (u_xx + u_yy + λ e^u)² is
    bounded below at 0 and grows when λ is too large for the current u, so
    it bounds ell correctly.  Both losses share the same critical point
    (Bratu equation), so σ_1 EL and Adam still converge to the same
    solution; they just take different paths there.

Settings (M=K=12, 50×50 collocation, 60 s-values in [0.05, 6.00]) — Newton
phase: 144 σ_1 ODE solves per outer × n_outer × 60 s-values.  The bigger
M=K=12 network (~15.8k params vs 7.3k for M=K=8) has more capacity to
represent sharp upper-branch peaks where u_mid grows past ~4.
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

_here    = _os.path.dirname(_os.path.abspath(__file__))   # bratu/newton_el/
_parent  = _os.path.dirname(_here)                        # bratu/
_common  = _os.path.join(_parent, "common")               # bratu/common/
_results = _os.path.join(_here,   "results")              # bratu/newton_el/results/
_fwd    = _load("forward",        _os.path.join(_common, "forward.py"))
_wu     = _load("weight_update",  _os.path.join(_common, "weight_update.py"))
_fre    = _load("frechet",        _os.path.join(_common, "frechet_diagnostics.py"))
_els    = _load("els",            _os.path.join(_here,   "el_solve.py"))
_loop   = _load("newton_loop",    _os.path.join(_here,   "newton_loop.py"))

BratuNet            = _fwd.BratuNet
N_GRID              = _fwd.N_GRID
make_xy_leaf        = _wu.make_xy_leaf
frechet_diagnostics = _fre.frechet_diagnostics
solve_EL_sigma1     = _els.solve_EL_sigma1
_adaptive_damping   = _loop._adaptive_damping

device = torch.device("cpu")


# --------------------------------------------------------------------------
# Norm-constrained loss — PINN residual + BC penalty + norm constraint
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
    """PINN residual + BC penalty + norm constraint, λ = exp(ell).

    See module docstring "Why the Adam loss is the PINN residual, not the
    variational J".

    No structural masking on the network output — Dirichlet u = 0 on ∂Ω is
    enforced softly by α_bc · bc_loss, where bc_loss is the mean of u² on
    each of the four edges, summed.
    """
    N = X.shape[0]
    h = 1.0 / (N - 1)
    area = h * h

    u = net(X, Y)

    u_xx_int = (u[1:-1, 2:] - 2 * u[1:-1, 1:-1] + u[1:-1, :-2]) / (h * h)
    u_yy_int = (u[2:, 1:-1] - 2 * u[1:-1, 1:-1] + u[:-2, 1:-1]) / (h * h)
    u_int    = u[1:-1, 1:-1]

    lam = torch.exp(ell)

    R = u_xx_int + u_yy_int + lam * torch.exp(u_int)
    loss_pde = (R ** 2).sum() * area

    bc_term = (u[0,  :].pow(2).mean()
               + u[-1, :].pow(2).mean()
               + u[:,  0].pow(2).mean()
               + u[:, -1].pow(2).mean())

    u_rms = torch.sqrt(torch.mean(u ** 2))
    norm_term = (u_rms - s_target) ** 2

    total = loss_pde + alpha_bc * bc_term + beta_norm * norm_term
    return total, loss_pde, bc_term, norm_term, lam, u, u_rms


# --------------------------------------------------------------------------
# Newton-EL continuation driver
# --------------------------------------------------------------------------

def newton_norm_continuation(
    net,
    s_values,
    beta_norm_init:     float = 100.0,
    beta_norm_min:      float = 100.0,
    beta_norm_max:      float = 10000.0,
    beta_grow:          float = 1.5,
    beta_shrink:        float = 1.2,
    grow_thresh:        float = 0.05,
    shrink_thresh:      float = 0.02,
    n_outer:            int   = 5,
    n_adam:             int   = 200,
    lr:                 float = 1e-3,
    alpha_bc:           float = 100.0,
    A_thresh:           float = 1e-6,
    sigma1_damping_cap: float = 0.1,
    ell_init:           float = 0.0,
    grid_n:             int   = N_GRID,
    out_path:           str   = "11_newton_sweep.png",
    verbose:            bool  = False,
):
    """
    Sweep through s_values warm-starting `net`.  Each step runs `n_outer`
    rounds of (Adam on θ, ell, σ_2) → (Newton EL on every σ_{1,ij}).

    σ_1 update is damped via _adaptive_damping(delta, cap=sigma1_damping_cap):
    a per-(i,j) scalar is chosen so ||damp · Δσ_1||_inf ≤ sigma1_damping_cap.
    Without damping, the raw EL solve overshoots when A(t) is small.

    Returns (s_arr, lam_arr, u_mid_arr, eig_arr, det_arr, fold_s, fold_s_frechet).
    """
    xy, X, Y = make_xy_leaf(n_grid=grid_n)
    t_grid   = net.t_grid
    M, K     = net.M, net.K
    mid      = grid_n // 2

    ell = nn.Parameter(torch.tensor(ell_init, dtype=torch.float32, device=device))

    s_arr     = []
    lam_arr   = []
    u_mid_arr = []
    eig_arr   = []
    det_arr   = []

    print("=" * 140)
    print(f"newton-EL norm-continuation:  {len(s_values)} target norms in "
          f"[{float(s_values[0]):.3f}, {float(s_values[-1]):.3f}]")
    print(f"  per s: {n_outer} outer rounds × ({n_adam} Adam on θ,ell,σ₂  +  "
          f"M·K={M*K} σ₁ Newton solves)")
    print(f"  adaptive β_norm: init={beta_norm_init}, "
          f"[{beta_norm_min}, {beta_norm_max}],  "
          f"grow×{beta_grow} if |Δrms|>{grow_thresh},  "
          f"shrink/{beta_shrink} if |Δrms|<{shrink_thresh}")
    print(f"  σ₁ damping cap = {sigma1_damping_cap}, A_thresh = {A_thresh}, "
          f"ell_init = {ell_init:.3f}")
    print("=" * 140)
    print(f"{'k':>3}  {'s':>7}  {'lam':>10}  {'u_mid':>8}  {'u_rms':>8}  "
          f"{'|Δrms|':>8}  {'β_end':>9}  {'maxΔσ₁':>10}  "
          f"{'eig1':>9}  {'eig2':>9}  {'eig3':>9}  {'eig4':>9}  {'eig5':>9}  "
          f"{'det':>4}  {'n_neg':>5}  fold")
    print("-" * 140)

    fold_s_first   = None
    fold_s_frechet = None
    prev_det_sign  = +1
    first_fold_step = None    
    saved_snapshots = set()   

    ckpt_dir = _os.path.join(_here, "checkpoints")
    _os.makedirs(ckpt_dir, exist_ok=True)
    _os.makedirs(_os.path.join(_results, "solutions"), exist_ok=True)

    for k_step, s_val in enumerate(s_values):
        s_target  = float(s_val)
        beta_norm = beta_norm_init

        max_delta_s1 = 0.0

        for outer in range(1, n_outer + 1):
            # ---- Phase 1: Adam on (θ, ell, σ_2),  σ_1 frozen ----------------
            for p in net.sigma1:
                p.requires_grad = False
            for p in net.sigma2:
                p.requires_grad = True
            for p in (net.W, net.b, net.a, net.d):
                p.requires_grad = True
            ell.requires_grad = True

            opt = optim.Adam(
                [net.W, net.b, net.a, net.d, ell] + list(net.sigma2),
                lr=lr,
            )
            for _ in range(n_adam):
                opt.zero_grad()
                total, *_ = norm_constrained_loss(
                    net, xy, X, Y, ell, s_target,
                    alpha_bc=alpha_bc, beta_norm=beta_norm,
                )
                total.backward()
                opt.step()

            lam_now_t = torch.exp(ell).detach()
            lam_now_f = float(lam_now_t.item())

            # ---- Phase 2: Newton EL on every σ_{1,ij} -----------------------
            outer_max_delta_s1 = 0.0
            for i in range(M):
                for j in range(K):
                    sigma_old = net.sigma1[i * K + j].detach().cpu().numpy().copy().astype(np.float64)
                    sigma_raw = solve_EL_sigma1(
                        i, j, net, t_grid,
                        lam=lam_now_f, A_thresh=A_thresh, damping=1.0,
                    ).numpy().astype(np.float64)
                    delta = sigma_raw - sigma_old
                    damp  = _adaptive_damping(delta, cap=sigma1_damping_cap)
                    sigma_new = sigma_old + damp * delta
                    with torch.no_grad():
                        net.sigma1[i * K + j].data.copy_(
                            torch.from_numpy(sigma_new).to(t_grid.dtype)
                        )
                    d = float(np.abs(sigma_new - sigma_old).max())
                    if d > outer_max_delta_s1:
                        outer_max_delta_s1 = d
            if outer_max_delta_s1 > max_delta_s1:
                max_delta_s1 = outer_max_delta_s1

            # ---- Adaptive β_norm after this outer ---------------------------
            with torch.no_grad():
                _, _, _, _, _, _, u_rms_post = norm_constrained_loss(
                    net, xy, X, Y, ell, s_target,
                    alpha_bc=alpha_bc, beta_norm=beta_norm,
                )
            delta_rms = abs(float(u_rms_post.item()) - s_target)
            if delta_rms > grow_thresh:
                beta_norm = min(beta_norm * beta_grow, beta_norm_max)
            elif delta_rms < shrink_thresh:
                beta_norm = max(beta_norm / beta_shrink, beta_norm_min)

            if verbose:
                print(f"      outer {outer}: lam={lam_now_f:.3f}, "
                      f"u_rms={float(u_rms_post.item()):.4f}, "
                      f"|Δrms|={delta_rms:.4f}, max|Δσ₁|={outer_max_delta_s1:.3e}, "
                      f"β={beta_norm:.1f}")

        # ---- Final values for this s ---------------------------------------
        total, loss_pde, bc, norm_t, lam, u, u_rms = norm_constrained_loss(
            net, xy, X, Y, ell, s_target,
            alpha_bc=alpha_bc, beta_norm=beta_norm,
        )
        u_mid_now = float(u[mid, mid].item())
        lam_now   = float(lam.item())
        u_rms_now = float(u_rms.item())

        eigvals, det_sign, n_neg = frechet_diagnostics(net, lam_now, grid_n=50)

        fold_arm     = 3.0
        peak_so_far  = max(lam_arr) if len(lam_arr) > 0 else 0.0
        three_dec    = (
            len(lam_arr) >= 3
            and lam_arr[-3] > lam_arr[-2]
            and lam_arr[-2] > lam_arr[-1]
            and lam_arr[-1] > lam_now
        )
        fold_str = ""
        if peak_so_far >= fold_arm and three_dec and fold_s_first is None:
            fold_s_first = s_target
            fold_str = "  <-- FOLD (λ-peak)"
            print(f"\n*** λ-PEAK FOLD at s={s_target:.4f}:  "
                  f"λ trajectory {lam_arr[-3]:.3f} → {lam_arr[-2]:.3f} → "
                  f"{lam_arr[-1]:.3f} → {lam_now:.3f} ***\n")
        elif peak_so_far >= fold_arm and three_dec and fold_s_frechet is None:
            fold_str = "  (post λ-peak fold)"

        if det_sign == -1 and prev_det_sign == +1:
            if fold_s_frechet is None:
                fold_s_frechet = s_target
                first_fold_step = k_step        
            fold_str = (fold_str + "  <-- FOLD (det sign flip)").lstrip()
            print(f"\n*** FRÉCHET FOLD at s={s_target:.4f}:  "
                  f"smallest eig={eigvals[0]:+.4e}, λ={lam_now:.4f} ***\n")
        prev_det_sign = det_sign

        s_arr.append(s_target)
        lam_arr.append(lam_now)
        u_mid_arr.append(u_mid_now)
        eig_arr.append(eigvals)
        det_arr.append(det_sign)

        print(f"{k_step:3d}  {s_target:7.4f}  {lam_now:10.4f}  "
              f"{u_mid_now:8.4f}  {u_rms_now:8.4f}  "
              f"{abs(u_rms_now - s_target):8.4f}  {beta_norm:9.1f}  "
              f"{max_delta_s1:10.3e}  "
              f"{eigvals[0]:+9.3e}  {eigvals[1]:+9.3e}  {eigvals[2]:+9.3e}  "
              f"{eigvals[3]:+9.3e}  {eigvals[4]:+9.3e}  "
              f"{det_sign:+4d}  {n_neg:5d}{fold_str}")

        _save_plot(s_arr, lam_arr, u_mid_arr, out_path,
                   fold_s=fold_s_first, fold_s_frechet=fold_s_frechet,
                   eig_arr=eig_arr, det_arr=det_arr)

        # ---- Per-step checkpoint -------------------------------------------
        torch.save(
            net.state_dict(),
            _os.path.join(ckpt_dir, f"newton_step_{k_step:03d}.pt"),
        )

        # ---- Integer-λ crossing snapshot (3D surface only) -----------------
        # Fold-locked branch label: once past the first fold, stay 'upper'
        # (avoids parity-flip mislabelling on the deep upper branch).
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

    # ---- Return all collected arrays + fold markers ------------------------
    return (
        np.asarray(s_arr),
        np.asarray(lam_arr),
        np.asarray(u_mid_arr),
        np.asarray(eig_arr),
        np.asarray(det_arr),
        fold_s_first,
        fold_s_frechet,
    )


# --------------------------------------------------------------------------
# Plot helper (mirrors norm_continuation._save_plot)
# --------------------------------------------------------------------------

def _save_plot(s_arr, lam_arr, u_mid_arr, out_path: str, fold_s=None,
               fold_s_frechet=None, eig_arr=None, det_arr=None,
               skip_first: int = 2, dpi: int = 300,
               lock_after_first: bool = True):
    LAM_ANALYTIC = 6.81
    LEFT_SKIP    = 0  # cold-start steps dropped from panel 0 only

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
    if lam_smooth.size > LEFT_SKIP:
        lam_left   = lam_smooth[LEFT_SKIP:]
        u_mid_left = u_mid_np[LEFT_SKIP:]
    else:
        lam_left, u_mid_left = lam_smooth, u_mid_np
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
    # Only μ_1 is plotted now (was 5).  μ_1 crossing 0 is the fold; higher
    # eigenvalues crossing later are post-fold upper-branch dynamics, not
    # additional folds, and showing them creates visual noise.
    panel2_drawn = False
    if eig_arr is not None:
        eig_np = np.asarray(eig_arr, dtype=float)
        if eig_np.ndim == 2 and eig_np.shape[1] >= 1 and eig_np.shape[0] >= 2:
            series = eig_np[:, 0]   # smallest eigenvalue μ_1
            axes[2].plot(s_arr_np, series, "-o", ms=2.5, lw=1.2,
                         color="tab:red", label=r"$\mu_1$ (smallest)")
            # Mark the zero crossing (the fold)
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

    # ---- Panel 3: determinant sign step function (full range) -------------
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
        rf"Bratu bifurcation: Newton-EL norm continuation  "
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

    # Bigger network — M=K=12 gives 144 directions and ~15.8k params,
    # vs M=K=8 (64 dirs, 7.3k params).  More capacity for sharp upper-branch
    # peaks past u_mid ≈ 4.
    net = BratuNet(M=12, K=12).to(device)
    print(f"Net: M={net.M}, K={net.K}, "
          f"params: {sum(p.numel() for p in net.parameters())}")

    s_values = np.linspace(0.05, 6.00, 60)

    _os.makedirs(_results, exist_ok=True)
    out_png = _os.path.join(_results, "11_newton_bifurcation.png")

    (s_arr, lam_arr, u_mid_arr,
     eig_arr, det_arr,
     fold_s, fold_s_frechet) = newton_norm_continuation(
        net, s_values,
        beta_norm_init=500.0,
        beta_norm_min=500.0,
        beta_norm_max=50000.0,
        beta_grow=1.5,
        beta_shrink=1.2,
        grow_thresh=0.05,
        shrink_thresh=0.02,
        n_outer=1, n_adam=5000,
        lr=1e-3, alpha_bc=10000.0, A_thresh=1e-6,
        sigma1_damping_cap=0.05,
        ell_init=float(np.log(0.5)),
        grid_n=50,
        out_path=out_png,
        verbose=False,
    )

    print()
    print("=" * 78)
    print(f"Newton-EL norm continuation complete: {len(s_arr)} steps")
    print(f"  s range     : [{s_arr.min():.3f}, {s_arr.max():.3f}]")
    print(f"  lambda range: [{lam_arr.min():.3f}, {lam_arr.max():.3f}]")
    print(f"  u_mid range : [{u_mid_arr.min():.4f}, {u_mid_arr.max():.4f}]")
    print(f"  diagram     : {_os.path.basename(out_png)}")

    lam_max_idx   = int(np.argmax(lam_arr))
    s_at_lam_peak = float(s_arr[lam_max_idx])
    print(f"  λ peaks at  : s={s_at_lam_peak:.3f},  λ*={lam_arr[lam_max_idx]:.3f}")
    if fold_s is not None:
        print(f"  λ-peak fold : s={fold_s:.3f}")
    else:
        print(f"  λ-peak fold : not detected")
    if fold_s_frechet is not None:
        print(f"  Fréchet fold: s={fold_s_frechet:.3f}")
    else:
        print(f"  Fréchet fold: not detected")

    state_path = _os.path.join(_results, "11_newton_final_net.pt")
    torch.save(net.state_dict(), state_path)
    print(f"  state dict  : saved -> {_os.path.basename(state_path)}")