"""
Continuation drivers for ELODENet.

Two strategies live here:

* `lambda_continuation(net, lam_values, ...)`
      Natural λ-continuation with the variational Bratu loss
      J = ½∫|∇u|² − λ∫e^u.  Sweeps λ monotonically upward.  Captures
      the LOWER BRANCH and locates the fold, but cannot reach the upper
      branch (λ goes backwards on the upper sheet), and the variational
      loss is unbounded below past the fold so the post-fold state is
      unphysical.

* `norm_continuation(net, s_values, ...)`
      Norm continuation with the squared PDE-residual loss
      ‖Δu + λe^u‖²_L².  Sweeps the target norm s = ‖u‖_rms monotonically
      upward — that variable IS monotone along both branches of the S-curve.
      λ is added as a trainable scalar parameter on the net (it varies
      along the branch).  Captures the FULL S-curve, including the upper
      sheet, because (i) the parameterization can turn around in λ and
      (ii) the squared residual loss is bounded below by 0 so there is
      no unbounded-amplitude pathology.

Both drivers return result dicts with the same keys (lambdas, u_rms,
u_max, det_sign, det_value, J, fold_idx, checkpoints) so they share the
same `plot_bifurcation(...)` and the same checkpoint/replot machinery in
run.py.

Detect-the-fold conventions:
    * lambda_continuation : first sign flip of det(J_Fréchet)
    * norm_continuation   : peak of λ along the s-sweep, plus Fréchet
"""

from __future__ import annotations
import importlib.util as _ilu
import os as _os
import time

import numpy as np
import torch


# --------------------------------------------------------------------------
# Imports from bratu/common
# --------------------------------------------------------------------------

def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here    = _os.path.dirname(_os.path.abspath(__file__))      # bratu/el_ode/
_parent  = _os.path.dirname(_here)                            # bratu/
_common  = _os.path.join(_parent, "common")

_wup  = _load("weight_update", _os.path.join(_common, "weight_update.py"))
_fre  = _load("frechet",       _os.path.join(_common, "frechet_diagnostics.py"))

bratu_energy_loss = _wup.bratu_energy_loss
make_xy_leaf      = _wup.make_xy_leaf
frechet_diagnostics = _fre.frechet_diagnostics


# --------------------------------------------------------------------------
# Squared PDE-residual loss  ‖Δu + λ e^u‖²_L²
#
# This is the PINN-style loss.  Bounded below by 0 (the variational loss
# is unbounded below at large amplitude — the source of the post-fold
# blow-up the natural-λ driver runs into).  Used by norm_continuation.
# Requires the Laplacian Δu, which we compute via two autograd passes
# through the network forward.  Both σ_1 (tanh) and σ_2 (linear) in
# ELODENet are C^∞ so this works without surgery.
# --------------------------------------------------------------------------

def bratu_pde_residual_loss(
    net,
    xy:        torch.Tensor,
    X:         torch.Tensor,
    Y:         torch.Tensor,
    lam,                       # scalar tensor OR float
):
    """
    Returns (residual_l2, u, laplacian, exp_u).
    residual_l2 = mean_{(x,y) ∈ grid} (Δu + λ e^u)²
    """
    N  = X.shape[0]
    h  = 1.0 / (N - 1)

    # Forward and first derivatives
    u = net(X, Y)
    u_flat = u.reshape(-1)
    ones   = torch.ones_like(u_flat)
    g1 = torch.autograd.grad(u_flat, xy, grad_outputs=ones, create_graph=True)[0]
    u_x = g1[:, 0]
    u_y = g1[:, 1]

    # Second derivatives
    g_xx = torch.autograd.grad(u_x, xy, grad_outputs=torch.ones_like(u_x),
                               create_graph=True)[0]
    g_yy = torch.autograd.grad(u_y, xy, grad_outputs=torch.ones_like(u_y),
                               create_graph=True)[0]
    u_xx = g_xx[:, 0].view(N, N)
    u_yy = g_yy[:, 1].view(N, N)
    laplacian = u_xx + u_yy

    exp_u = torch.exp(u)
    if not isinstance(lam, torch.Tensor):
        lam = torch.tensor(float(lam), dtype=u.dtype, device=u.device)
    residual = laplacian + lam * exp_u

    # L^2 mean over the grid (Riemann sum on [0,1]²).
    res_l2 = (residual ** 2).mean()
    return res_l2, u, laplacian, exp_u


# --------------------------------------------------------------------------
# Single-lambda Adam training
# --------------------------------------------------------------------------

def train_one_lambda(net,
                     lam: float,
                     n_adam: int = 200,
                     lr: float = 5e-3,
                     alpha_bc: float = 100.0,
                     verbose: bool = False):
    """
    Train net at fixed lambda using Adam.  Warm-starts from the net's
    current state.  Returns the final (loss, u_rms, u_max, u_tensor).
    """
    xy, X, Y = make_xy_leaf()
    opt = torch.optim.Adam(net.parameters(), lr=lr)

    last_total = float("nan")
    u_final    = None
    for step in range(n_adam):
        opt.zero_grad()
        total, J, bc, u = bratu_energy_loss(net, xy, X, Y, lam, alpha_bc)
        total.backward()
        opt.step()
        last_total = float(total.item())
        u_final    = u
        if verbose and (step % max(1, n_adam // 5) == 0 or step == n_adam - 1):
            print(f"      step {step:4d}: J={J.item():+.4f}  bc={bc.item():+.2e}")

    with torch.no_grad():
        u_rms = float(torch.sqrt((u_final ** 2).mean()))
        u_max = float(u_final.abs().max())

    return last_total, u_rms, u_max, u_final.detach()


# --------------------------------------------------------------------------
# Main continuation loop
# --------------------------------------------------------------------------

def lambda_continuation(net,
                        lam_values: np.ndarray,
                        n_adam_per_step: int = 200,
                        lr: float = 5e-3,
                        alpha_bc: float = 100.0,
                        save_checkpoints: bool = True,
                        verbose: bool = True):
    """
    Run a natural lambda continuation.

    Parameters
    ----------
    net               : an ELODENet instance (or any net with the
                        forward(X, Y) -> u API).
    lam_values        : monotone array of lambda targets, e.g.
                        np.linspace(0.1, 8.0, 40).
    n_adam_per_step   : Adam steps at each lambda.
    lr                : Adam learning rate.
    alpha_bc          : BC penalty weight in bratu_energy_loss.
    save_checkpoints  : if True, store net state_dict at each step.
    verbose           : prints progress.

    Returns
    -------
    A dict with the trajectory arrays and (optionally) checkpoints.
    """
    lams      = np.asarray(lam_values, dtype=float)
    n_steps   = lams.shape[0]
    u_rms_arr = np.zeros(n_steps)
    u_max_arr = np.zeros(n_steps)
    J_arr     = np.zeros(n_steps)
    det_sign  = np.zeros(n_steps, dtype=int)
    det_val   = np.zeros(n_steps)
    ckpts     = []

    fold_idx  = None
    t_total   = time.time()

    for k, lam in enumerate(lams):
        t0 = time.time()
        total, u_rms, u_max, u = train_one_lambda(
            net, lam=lam,
            n_adam=n_adam_per_step,
            lr=lr,
            alpha_bc=alpha_bc,
            verbose=False,
        )
        u_rms_arr[k] = u_rms
        u_max_arr[k] = u_max
        J_arr[k]     = total

        # Frechet determinant sign for fold detection
        try:
            eigenvalues, sign_det, _ = frechet_diagnostics(net, lam=lam)
            det_sign[k] = int(sign_det)
            det_val[k]  = float(eigenvalues[0])    # smallest eigenvalue
        except Exception as e:
            if verbose:
                print(f"    Frechet failed at lam={lam:.4f}: {e}")
            det_sign[k] = 0
            det_val[k]  = float("nan")

        # First sign flip = fold
        if fold_idx is None and k > 0:
            if det_sign[k] != 0 and det_sign[k - 1] != 0 and det_sign[k] != det_sign[k - 1]:
                fold_idx = k

        if save_checkpoints:
            ckpts.append({k_: v.detach().clone() for k_, v in net.state_dict().items()})

        if verbose:
            dt = time.time() - t0
            mark = "  <-- FOLD" if fold_idx == k else ""
            print(f"  step {k:3d}/{n_steps}  lam={lam:6.3f}  u_rms={u_rms:.4f}  "
                  f"u_max={u_max:.4f}  det_sgn={det_sign[k]:+d}  "
                  f"J={total:+.4f}  ({dt:.1f}s){mark}")

    total_time = time.time() - t_total
    if verbose:
        print(f"\nTotal continuation time: {total_time:.1f}s")
        if fold_idx is not None:
            print(f"Fold detected between lam={lams[fold_idx-1]:.4f} "
                  f"and lam={lams[fold_idx]:.4f}")
        else:
            print("No fold detected on this lambda range.")

    return {
        "lambdas":   lams,
        "u_rms":     u_rms_arr,
        "u_max":     u_max_arr,
        "J":         J_arr,
        "det_sign":  det_sign,
        "det_value": det_val,
        "fold_idx":  fold_idx,
        "checkpoints": ckpts if save_checkpoints else None,
    }


# --------------------------------------------------------------------------
# Norm continuation — traces the full S-curve including upper branch
# --------------------------------------------------------------------------

def norm_continuation(net,
                      s_values:             np.ndarray,
                      n_adam_per_step:      int   = 300,
                      n_adam_scale_s:       int   = 0,
                      lr:                   float = 5e-3,
                      lr_ell:               float = 5e-3,
                      beta_norm:            float = 1e3,
                      alpha_pde:            float = 1.0,
                      lam_init:             float = 0.1,
                      save_checkpoints:     bool  = True,
                      verbose:              bool  = True):
    """
    Norm continuation: sweep the target norm s = ‖u‖_rms monotonically and
    let Adam jointly optimize the network parameters AND a trainable
    scalar λ that minimizes the squared-PDE-residual loss with a soft
    norm constraint:

        L(θ, λ) = α_pde · ‖Δu_θ + λ e^{u_θ}‖²_L²
                + β_norm · (‖u_θ‖_rms − s)²

    The fold appears as the peak of λ along the s-sweep:  for s < s_fold
    the iterate is on the LOWER branch and λ grows with s; for s > s_fold
    we are on the UPPER branch and λ DECREASES with s.

    Implementation note (the log-parameterisation, matching
    adam_only/norm_continuation.py): λ is stored on the net as

        λ = exp(net.ell_param)

    so it is guaranteed positive.  Without this, Adam finds an unphysical
    "mirror" branch where u → −|bump| and λ → −∞ (still satisfies the
    *symbolic* PDE Δu + λe^u = 0 with both terms negative, but is not on
    the physical Bratu sheet).  The log-parameterisation forbids the
    mirror branch and forces the iterate onto the positive-u sheet.

    Checkpoint snapshots include `ell_param`; the replot helper in
    run.py registers it on the freshly-built net before loading state.

    Returns a dict with the same keys as `lambda_continuation` so the
    same plot_bifurcation/checkpoint/replot machinery works:
        lambdas, u_rms, u_max, J, det_sign, det_value, fold_idx, checkpoints
    plus a 'pde_residual' and 's_targets' for the s-sweep specifically.
    """
    # Register ell = log(λ) as a trainable parameter so λ = exp(ell) > 0.
    if not hasattr(net, "ell_param") or not isinstance(net.ell_param, torch.nn.Parameter):
        net.ell_param = torch.nn.Parameter(
            torch.tensor(float(np.log(lam_init)),
                         dtype=next(net.parameters()).dtype,
                         device=next(net.parameters()).device)
        )

    s_arr      = np.asarray(s_values, dtype=float)
    n_steps    = s_arr.shape[0]
    lam_arr    = np.zeros(n_steps)
    u_rms_arr  = np.zeros(n_steps)
    u_max_arr  = np.zeros(n_steps)
    pde_arr    = np.zeros(n_steps)
    J_arr      = np.zeros(n_steps)
    det_sign   = np.zeros(n_steps, dtype=int)
    det_val    = np.zeros(n_steps)
    ckpts      = []
    fold_idx   = None

    # Two parameter groups: network params at `lr`, the log-λ scalar at `lr_ell`.
    net_params = [p for n, p in net.named_parameters() if n != "ell_param"]

    t_total = time.time()
    for k, s in enumerate(s_arr):
        t0 = time.time()
        xy, X, Y = make_xy_leaf()
        opt = torch.optim.Adam([
            {"params": net_params,         "lr": lr},
            {"params": [net.ell_param],    "lr": lr_ell},
        ])

        # On the upper branch the network has to deform faster per unit s
        # (the solution amplitude grows steeply while λ recedes), so 250
        # Adam steps from cold start can be insufficient and the PDE
        # residual drifts.  Linear growth in n_adam with s compensates.
        n_adam_eff = n_adam_per_step + int(n_adam_scale_s * float(s))

        for step in range(n_adam_eff):
            opt.zero_grad()
            lam_cur = torch.exp(net.ell_param)       # always positive
            res_l2, u, _, _ = bratu_pde_residual_loss(net, xy, X, Y, lam_cur)
            u_rms_tensor    = torch.sqrt((u ** 2).mean())
            norm_pen        = (u_rms_tensor - s) ** 2
            loss            = alpha_pde * res_l2 + beta_norm * norm_pen
            loss.backward()
            opt.step()

        with torch.no_grad():
            u_final         = net(X, Y)
            lam_arr[k]      = float(torch.exp(net.ell_param).item())
            u_rms_arr[k]    = float(torch.sqrt((u_final ** 2).mean()))
            u_max_arr[k]    = float(u_final.abs().max())
            pde_arr[k]      = float(res_l2.item())
            # Display proxy for "loss along the branch" — show the PDE
            # residual (which the optimizer actually minimizes here).
            J_arr[k]        = pde_arr[k]

        # Fréchet diagnostics
        try:
            eigenvalues, sign_det, _ = frechet_diagnostics(net, lam=float(lam_arr[k]))
            det_sign[k] = int(sign_det)
            det_val[k]  = float(eigenvalues[0])
        except Exception as e:
            if verbose:
                print(f"    Fréchet failed at s={s:.4f}: {e}")
            det_sign[k] = 0
            det_val[k]  = float("nan")

        # Fold = peak of λ.  Detect once when λ first turns over.
        if fold_idx is None and k >= 2:
            if lam_arr[k] < lam_arr[k - 1] and lam_arr[k - 1] > lam_arr[k - 2]:
                fold_idx = k - 1

        if save_checkpoints:
            ckpts.append({k_: v.detach().clone() for k_, v in net.state_dict().items()})

        if verbose:
            dt = time.time() - t0
            branch = "lower" if (fold_idx is None or k < fold_idx) else \
                     "fold "   if k == fold_idx else \
                     "upper"
            adam_note = (f"  n_adam={n_adam_eff}"
                         if n_adam_scale_s > 0 else "")
            print(f"  k={k:3d}/{n_steps}  s={s:6.3f}  λ={lam_arr[k]:7.4f}  "
                  f"u_rms={u_rms_arr[k]:7.4f}  u_max={u_max_arr[k]:7.4f}  "
                  f"PDE={pde_arr[k]:8.2e}  det={det_sign[k]:+d}  "
                  f"[{branch}]{adam_note} ({dt:.1f}s)")

    if verbose:
        print(f"\nTotal norm-continuation time: {time.time() - t_total:.1f}s")
        if fold_idx is not None:
            print(f"Fold at k={fold_idx}: λ_fold ≈ {lam_arr[fold_idx]:.4f}, "
                  f"s_fold ≈ {s_arr[fold_idx]:.4f}")
        else:
            print("No fold detected — try extending s_values further or "
                  "increasing beta_norm.")

    return {
        "lambdas":      lam_arr,
        "u_rms":        u_rms_arr,
        "u_max":        u_max_arr,
        "J":            J_arr,           # negative PDE residual (display only)
        "det_sign":     det_sign,
        "det_value":    det_val,
        "fold_idx":     fold_idx,
        "checkpoints":  ckpts if save_checkpoints else None,
        # Extras specific to the s-sweep:
        "s_targets":    s_arr,
        "pde_residual": pde_arr,
    }


# --------------------------------------------------------------------------
# Plotting (4-panel bifurcation diagram, matches existing code)
# --------------------------------------------------------------------------

def plot_bifurcation(result, savepath: str = None, title: str = None):
    """
    4-panel bifurcation diagram in the style of
    `bratu/adam_only/norm_continuation.py`:

        (0)  u(x*) vs learned λ          — Bratu bifurcation curve
        (1)  learned λ vs target s       — continuation path
        (2)  smallest Fréchet eigenvalue — μ_1(s), symlog
        (3)  sign det F'(u, λ) along s   — discrete fold indicator

    Lower branch points are blue, upper branch points are red.  The fold
    is marked by the Fréchet sign flip (vertical purple dotted line) and
    by the λ peak (vertical red dashed line); the two should coincide
    up to one s-step.
    """
    import matplotlib.pyplot as plt
    try:
        from scipy.signal import savgol_filter
        _have_savgol = True
    except Exception:
        _have_savgol = False

    lams     = np.asarray(result["lambdas"])
    u_max    = np.asarray(result["u_max"])
    det_sgn  = np.asarray(result["det_sign"])
    mu1      = np.asarray(result["det_value"])
    fold_idx = result["fold_idx"]
    s_arr    = np.asarray(result.get("s_targets",
                                     np.arange(len(lams), dtype=float)))

    # Sav-Gol smoothing on λ (small window so we still see the fold sharply)
    if _have_savgol and len(lams) >= 5:
        lam_smooth = savgol_filter(lams, window_length=5, polyorder=2)
    else:
        lam_smooth = lams.copy()

    # λ-peak fold index (independent of Fréchet)
    lam_peak_idx = int(np.argmax(lam_smooth))

    # Fréchet fold s value: where the sign of μ_1 (eigenvalue) flips.
    # We linearly interpolate between adjacent points across the sign change.
    s_frechet_fold = None
    for k in range(1, len(mu1)):
        if (not np.isnan(mu1[k])) and (not np.isnan(mu1[k - 1])) \
                and (mu1[k] * mu1[k - 1] < 0):
            x0, x1 = s_arr[k - 1], s_arr[k]
            y0, y1 = mu1[k - 1], mu1[k]
            s_frechet_fold = x0 - y0 * (x1 - x0) / (y1 - y0)
            break

    # λ-peak fold s value
    s_lampeak_fold = float(s_arr[lam_peak_idx])

    # Branch colour split (lower vs upper) by Fréchet sign flip index
    branch_split = fold_idx if fold_idx is not None else len(lams)
    lower = slice(0, branch_split)
    upper = slice(branch_split, len(lams))

    fig, axs = plt.subplots(2, 2, figsize=(12.0, 10.0))
    axs = axs.flatten()

    # ---------- Panel 0: Bratu bifurcation curve u(x*) vs λ ------------------
    ax = axs[0]
    ax.plot(lam_smooth, u_max, "o-", color="#1f4f9f", lw=1.4, markersize=4)
    ax.set_xlabel(r"$\lambda$ (learned, smoothed)")
    ax.set_ylabel(r"$u(x^*),\ x^*=(0.5,0.5)$")
    ax.set_title(r"Bratu bifurcation $\lambda \to u(x^*)$")
    ax.grid(alpha=0.3)

    # ---------- Panel 1: continuation path s -> λ ----------------------------
    ax = axs[1]
    ax.plot(s_arr, lam_smooth, "o-", color="#2ca02c", lw=1.4, markersize=4,
            label=r"learned $\lambda$ (Sav-Gol w=5)")
    ax.axhline(6.81, color="gray", linestyle="--", lw=1,
               label=r"analytic $\lambda^* = 6.81$")
    ax.axvline(s_lampeak_fold, color="red", linestyle="--", lw=1,
               label=fr"$\lambda$-peak fold ($s={s_lampeak_fold:.3f}$)")
    if s_frechet_fold is not None:
        ax.axvline(s_frechet_fold, color="purple", linestyle=":", lw=1.5,
                   label=fr"Fréchet fold ($s={s_frechet_fold:.3f}$)")
    ax.set_xlabel(r"target norm $s = \|u\|_{rms}$")
    ax.set_ylabel(r"learned $\lambda$")
    ax.set_title(r"Continuation path $s \to \lambda$")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3)

    # ---------- Panel 2: smallest Fréchet eigenvalue μ_1 (symlog) ------------
    ax = axs[2]
    ax.plot(s_arr, mu1, "o-", color="#c0303a", lw=1.4, markersize=4,
            label=r"$\mu_1$ (smallest)")
    ax.axhline(0, color="black", linestyle="--", lw=0.8)
    if s_frechet_fold is not None:
        ax.axvline(s_frechet_fold, color="purple", linestyle=":", lw=1.5,
                   label=fr"Fréchet fold ($s={s_frechet_fold:.3f}$)")
        # X marker at the interpolated zero crossing
        ax.plot([s_frechet_fold], [0.0], "x", color="red", markersize=14,
                markeredgewidth=3,
                label=fr"$\mu_1=0$ at $s={s_frechet_fold:.3f}$")
    ax.set_yscale("symlog", linthresh=1.0)
    ax.set_xlabel(r"target norm $s = \|u\|_{rms}$")
    ax.set_ylabel(r"smallest eigenvalue $\mu_1$")
    ax.set_title(r"Smallest Fréchet eigenvalue $\mu_1$ (symlog)")
    ax.legend(fontsize=8, loc="best")
    ax.grid(alpha=0.3, which="both")

    # ---------- Panel 3: determinant sign along the path ---------------------
    ax = axs[3]
    s_lower = s_arr[lower]; s_upper = s_arr[upper]
    d_lower = det_sgn[lower]; d_upper = det_sgn[upper]
    ax.plot(s_lower, d_lower, "o-", color="#1f4f9f", lw=1.4, markersize=4)
    if len(s_upper) > 0:
        ax.plot(s_upper, d_upper, "o-", color="#c0303a", lw=1.4, markersize=4)
    ax.axhline(0, color="black", linestyle="--", lw=0.8)
    if s_frechet_fold is not None:
        ax.axvline(s_frechet_fold, color="purple", linestyle=":", lw=1.5)
        ax.text(s_frechet_fold, -0.85,
                fr"fold 1$\ \,s={s_frechet_fold:.2f}$",
                color="purple", fontsize=8, ha="left", va="center")
    ax.set_xlabel(r"target norm $s = \|u\|_{rms}$")
    ax.set_ylabel(r"$\mathrm{sgn}\,\det F'(u,\lambda)$")
    ax.set_title(r"Determinant sign along path ($+1$ lower, $-1$ post-fold)")
    ax.set_ylim(-1.4, 1.4)
    ax.grid(alpha=0.3)

    if title is None:
        lam_peak = float(lam_smooth[lam_peak_idx])
        title = (r"Bratu bifurcation: ELODENet norm continuation"
                 fr"  ($\lambda^*\approx {lam_peak:.2f}$,"
                 r" analytic $\lambda^* = 6.81$)")
    fig.suptitle(title, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    if savepath:
        fig.savefig(savepath, dpi=120, bbox_inches="tight")
        print(f"  Saved {savepath}")
    return fig


# --------------------------------------------------------------------------
# Smoke test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    fwd = _load("fwd", _os.path.join(_here, "forward.py"))
    ELODENet = fwd.ELODENet

    torch.manual_seed(42); np.random.seed(42)
    net = ELODENet(M=4, K=4)

    print("Smoke continuation: 10 lambda steps, 100 Adam steps each")
    print("(small/fast — for a real run use M=K=16, ~40 lambdas, ~300-500 steps)\n")

    lams = np.linspace(0.1, 7.0, 10)
    result = lambda_continuation(net, lams,
                                  n_adam_per_step=100, lr=5e-3, alpha_bc=100.0,
                                  save_checkpoints=False, verbose=True)
    print()
    print(f"lambdas tried: {result['lambdas']}")
    print(f"u_rms        : {result['u_rms']}")
    print(f"det_sign     : {result['det_sign']}")