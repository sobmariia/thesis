"""
Main runner for the ELODENet Bratu bifurcation sweep + replot utility.

Two continuation modes — pick one with --mode:

    --mode norm   (DEFAULT)
        Norm continuation with the squared PDE-residual loss.
        Sweeps the target norm s = ||u||_rms through the fold and beyond.
        λ is a trainable scalar parameter on the net (it varies along the
        branch).  Captures the FULL S-curve including the upper branch.

    --mode lambda
        Natural λ-continuation with the variational Bratu loss
        J = ½∫|∇u|² − λ∫e^u.  Sweeps λ monotonically upward.  Captures
        only the lower branch + fold location; the post-fold state is
        unphysical (J is unbounded below at large amplitudes).  Kept for
        backward compatibility and quick fold-localisation runs.

(A) RUN the sweep and save everything
    python run.py                          # norm mode, full sweep (~10 min)
    python run.py --quick                  # M=K=4, ~1 min
    python run.py --mode lambda            # natural-λ instead

    Writes into bratu/el_ode/results/  (created if missing):
        el_ode_bifurcation.png      4-panel bifurcation diagram (S-curve)
        el_ode_u_lam<X>.png         u(x,y) at the fold (or final λ)
        el_ode_sweep.npz            trajectory arrays
        el_ode_checkpoints.pt       per-step state_dicts (for --replot)

(B) REPLOT from existing checkpoints, no sweep
    python run.py --replot                 # u(x,y) at the fold point
    python run.py --replot --all           # one PNG per step
    python run.py --replot --lam 6.7       # u at λ nearest 6.7
    python run.py --replot --k 30          # u at index 30
"""

from __future__ import annotations
import importlib.util as _ilu
import os as _os
import time

import numpy as np
import torch
import torch.nn as nn


def _load(name, path):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here = _os.path.dirname(_os.path.abspath(__file__))      # bratu/el_ode/

fwd = _load("forward",            _os.path.join(_here, "forward.py"))
cnt = _load("norm_continuation",  _os.path.join(_here, "norm_continuation.py"))

ELODENet             = fwd.ELODENet
lambda_continuation  = cnt.lambda_continuation
norm_continuation    = cnt.norm_continuation
plot_bifurcation     = cnt.plot_bifurcation


# --------------------------------------------------------------------------
# u(x,y) plotting — used both at the end of the sweep and in replot mode
# --------------------------------------------------------------------------

def plot_u_at(net: torch.nn.Module,
              lam_value: float,
              save_path: str,
              n_grid: int = 80) -> dict:
    """
    Render u(x, y) at the net's CURRENT state and save the 2-panel figure
    (contour + 3D surface).  Returns {'u_max', 'u_rms'}.
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D    # noqa: F401

    xs = np.linspace(0, 1, n_grid)
    ys = np.linspace(0, 1, n_grid)
    Xn, Yn = np.meshgrid(xs, ys)
    X = torch.tensor(Xn, dtype=torch.float32)
    Y = torch.tensor(Yn, dtype=torch.float32)
    with torch.no_grad():
        u = net(X, Y).cpu().numpy()
    u_max = float(u.max())
    u_rms = float(np.sqrt((u ** 2).mean()))

    fig = plt.figure(figsize=(10, 4))
    ax1 = fig.add_subplot(1, 2, 1)
    im  = ax1.contourf(Xn, Yn, u, levels=20, cmap="RdBu_r")
    ax1.set(xlabel="x", ylabel="y",
            title=fr"$u(x,y)$ at $\lambda = {lam_value:.3f}$")
    ax1.set_aspect("equal")
    plt.colorbar(im, ax=ax1, shrink=0.8)

    ax2 = fig.add_subplot(1, 2, 2, projection="3d")
    ax2.plot_surface(Xn, Yn, u, cmap="RdBu_r", linewidth=0, antialiased=True)
    ax2.set(xlabel="x", ylabel="y", zlabel="u",
            title=fr"$u_{{\max}} = {u_max:.3f}$, $u_{{rms}} = {u_rms:.3f}$")

    fig.tight_layout()
    fig.savefig(save_path, dpi=120, bbox_inches="tight")
    plt.close(fig)
    return {"u_max": u_max, "u_rms": u_rms}


# --------------------------------------------------------------------------
# Shared post-sweep machinery: save .npz, .pt, bifurcation diagram, u-plot
# --------------------------------------------------------------------------

def _persist_results(result, net, save_dir, save_checkpoints, save_plot,
                     mode_label, M, K):
    npz_path = _os.path.join(save_dir, "el_ode_sweep.npz")
    save_kwargs = dict(
        lambdas=result["lambdas"],
        u_rms=result["u_rms"],
        u_max=result["u_max"],
        J=result["J"],
        det_sign=result["det_sign"],
        det_value=result["det_value"],
        fold_idx=np.array([-1 if result["fold_idx"] is None
                           else result["fold_idx"]]),
    )
    if "s_targets" in result:
        save_kwargs["s_targets"] = result["s_targets"]
    if "pde_residual" in result:
        save_kwargs["pde_residual"] = result["pde_residual"]
    np.savez(npz_path, **save_kwargs)
    print(f"  Saved {npz_path}")

    if save_checkpoints and result["checkpoints"] is not None:
        ckpt_path = _os.path.join(save_dir, "el_ode_checkpoints.pt")
        torch.save({"mode":         mode_label,
                    "lambdas":      result["lambdas"],
                    "s_targets":    result.get("s_targets", None),
                    "fold_idx":     result["fold_idx"],
                    "M": M, "K": K,
                    "state_dicts":  result["checkpoints"]},
                   ckpt_path)
        print(f"  Saved {ckpt_path}  ({len(result['checkpoints'])} states)")

    if save_plot:
        diag_path = _os.path.join(save_dir, "el_ode_bifurcation.png")
        if mode_label == "norm":
            # let plot_bifurcation generate its adam_only-style title
            # "Bratu bifurcation: ELODENet norm continuation (λ* ≈ X,
            # analytic λ* = 6.81)"
            title = None
        else:
            title = (fr"ELODENet (M={M}, K={K}) — natural $\lambda$-"
                     fr"continuation, lower branch + fold")
        plot_bifurcation(result, savepath=diag_path, title=title)

        # u(x,y) at the most informative point: the fold for norm mode
        # (where both branches meet, highest physical amplitude),
        # the last pre-fold lambda for lambda mode.
        fold = result["fold_idx"]
        if fold is not None:
            k_show = fold if mode_label == "norm" else fold - 1
        else:
            k_show = len(result["lambdas"]) - 1
        lam_show = float(result["lambdas"][k_show])

        if save_checkpoints and result["checkpoints"] is not None:
            _load_state_with_lam(net, result["checkpoints"][k_show])
        u_path = _os.path.join(save_dir, f"el_ode_u_lam{lam_show:.3f}.png")
        info = plot_u_at(net, lam_show, u_path)
        marker = ("  (fold)"      if (fold is not None and k_show == fold) else
                  "  (pre-fold)"  if (fold is not None and k_show == fold - 1) else
                  "")
        print(f"  Saved {u_path}  "
              f"(u_max={info['u_max']:.3f}, u_rms={info['u_rms']:.3f}){marker}")

        # Integer-λ snapshots on BOTH branches.  For every integer λ value
        # reached on the lower branch we save u(x,y) at the closest stored
        # state, and similarly for the upper branch.  Useful for thesis
        # figures showing how the solution shape changes along the S-curve.
        if (save_checkpoints and result["checkpoints"] is not None
                and fold is not None and mode_label == "norm"):
            lams = np.asarray(result["lambdas"])
            INT_TOL = 0.5    # only save if the nearest stored λ is within 0.5
                             # of the integer target (otherwise the figure
                             # would be mislabelled as e.g. "λ=3" when the
                             # actual state is at λ=2.3).
            saved_idx = set()
            for branch_name, sl in (("lower", slice(0, fold)),
                                    ("upper", slice(fold, len(lams)))):
                lams_b = lams[sl]
                if len(lams_b) == 0:
                    continue
                lo, hi = int(np.ceil(lams_b.min())), int(np.floor(lams_b.max()))
                for target in range(lo, hi + 1):
                    k_rel = int(np.argmin(np.abs(lams_b - target)))
                    k_abs = sl.start + k_rel
                    if k_abs in saved_idx:
                        continue                    # already saved this state
                    if abs(lams[k_abs] - target) > INT_TOL:
                        continue                    # no checkpoint close enough
                    saved_idx.add(k_abs)
                    lam_k = float(lams[k_abs])
                    _load_state_with_lam(net, result["checkpoints"][k_abs])
                    out = _os.path.join(
                        save_dir,
                        f"el_ode_u_{branch_name}_lam{target:d}.png")
                    info = plot_u_at(net, lam_k, out)
                    print(f"  Saved {out}  "
                          f"(λ={lam_k:.3f}, u_max={info['u_max']:.3f}, "
                          f"u_rms={info['u_rms']:.3f})  [{branch_name}]")


def _load_state_with_lam(net, state_dict):
    """
    Load a state_dict that may contain `ell_param` (new norm-mode
    checkpoints) or legacy `lam_param`.  Register the corresponding
    Parameter on the net first so load_state_dict can populate it.
    """
    if "ell_param" in state_dict and not hasattr(net, "ell_param"):
        net.ell_param = nn.Parameter(
            torch.zeros((), dtype=next(net.parameters()).dtype)
        )
    if "lam_param" in state_dict and not hasattr(net, "lam_param"):
        net.lam_param = nn.Parameter(
            torch.zeros((), dtype=next(net.parameters()).dtype)
        )
    net.load_state_dict(state_dict)


# --------------------------------------------------------------------------
# Norm-continuation sweep (DEFAULT)
# --------------------------------------------------------------------------

def run_norm_sweep(M:                int   = 16,
                   K:                int   = 16,
                   s_start:          float = 0.05,
                   s_end:            float = 3.0,
                   n_s:              int   = 75,
                   n_adam_per_step:  int   = 250,
                   n_adam_scale_s:   int   = 500,
                   lr:               float = 5e-3,
                   lr_ell:           float = 5e-3,
                   beta_norm:        float = 1e3,
                   alpha_pde:        float = 1.0,
                   lam_init:         float = 0.1,
                   seed:             int   = 42,
                   save_dir:         str   = "results",
                   save_plot:        bool  = True,
                   save_checkpoints: bool  = True):
    """
    Run a full Bratu norm-continuation sweep with ELODENet.  The result is
    the full S-curve: lower branch, fold, upper branch.

    Loss minimised at each s:
        L(θ, λ; s) = α_pde · ‖Δu_θ + λ e^{u_θ}‖²_L²
                   + β_norm · (‖u_θ‖_rms − s)²

    λ is parameterised as λ = exp(ell) (matching adam_only/07) so it
    stays positive throughout the sweep.
    """
    if not _os.path.isabs(save_dir):
        save_dir = _os.path.join(_here, save_dir)
    _os.makedirs(save_dir, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)

    print("=== ELODENet Bratu NORM-continuation sweep ===")
    print(f"  Architecture           : M={M}, K={K}")
    n_act = 2 * (M * K + M)
    n_lin = M * K + 2 * K + K + M
    print(f"  Activation params      : {n_act} (was {100 * (M * K + M)} grid-based)")
    print(f"  Linear params          : {n_lin}  (+ 1 trainable ell, λ = exp(ell))")
    print(f"  Total                  : {n_act + n_lin + 1}")
    print(f"  s range                : [{s_start}, {s_end}], {n_s} points")
    if n_adam_scale_s > 0:
        max_n_adam = n_adam_per_step + int(n_adam_scale_s * s_end)
        print(f"  Adam steps per s       : {n_adam_per_step} + {n_adam_scale_s}·s  "
              f"(up to {max_n_adam} at s_end)")
    else:
        print(f"  Adam steps per s       : {n_adam_per_step}")
    print(f"  Adam lr (network/ell)  : {lr} / {lr_ell}")
    print(f"  β_norm penalty         : {beta_norm}")
    print(f"  λ initial value        : {lam_init}  (ell_init = {np.log(lam_init):.4f})")
    print(f"  Save dir               : {save_dir}")
    print(f"  Seed                   : {seed}\n")

    net = ELODENet(M=M, K=K)
    s_values = np.linspace(s_start, s_end, n_s)
    t0 = time.time()
    result = norm_continuation(
        net,
        s_values=s_values,
        n_adam_per_step=n_adam_per_step,
        n_adam_scale_s=n_adam_scale_s,
        lr=lr, lr_ell=lr_ell,
        beta_norm=beta_norm, alpha_pde=alpha_pde,
        lam_init=lam_init,
        save_checkpoints=save_checkpoints,
        verbose=True,
    )
    print(f"\nTotal sweep wall time: {time.time() - t0:.1f}s")

    _persist_results(result, net, save_dir, save_checkpoints, save_plot,
                     mode_label="norm", M=M, K=K)
    return result


# --------------------------------------------------------------------------
# Natural λ-continuation sweep (kept for backward compatibility)
# --------------------------------------------------------------------------

def run_lambda_sweep(M:                int   = 16,
                     K:                int   = 16,
                     lam_start:        float = 0.1,
                     lam_end:          float = 7.5,
                     n_lambdas:        int   = 40,
                     n_adam_per_step:  int   = 300,
                     lr:               float = 5e-3,
                     alpha_bc:         float = 100.0,
                     seed:             int   = 42,
                     save_dir:         str   = "results",
                     save_plot:        bool  = True,
                     save_checkpoints: bool  = True):
    """
    Run a natural-λ continuation sweep (lower branch + fold location only).
    Kept for reference; for the full S-curve, use run_norm_sweep instead.
    """
    if not _os.path.isabs(save_dir):
        save_dir = _os.path.join(_here, save_dir)
    _os.makedirs(save_dir, exist_ok=True)
    torch.manual_seed(seed); np.random.seed(seed)

    print("=== ELODENet Bratu λ-continuation sweep (lower branch only) ===")
    print(f"  Architecture           : M={M}, K={K}")
    print(f"  Lambda range           : [{lam_start}, {lam_end}], {n_lambdas} points")
    print(f"  Adam steps per λ       : {n_adam_per_step}")
    print(f"  Adam lr                : {lr}")
    print(f"  BC penalty             : {alpha_bc}")
    print(f"  Save dir               : {save_dir}")
    print(f"  Seed                   : {seed}\n")

    net = ELODENet(M=M, K=K)
    lam_values = np.linspace(lam_start, lam_end, n_lambdas)
    t0 = time.time()
    result = lambda_continuation(
        net,
        lam_values=lam_values,
        n_adam_per_step=n_adam_per_step,
        lr=lr, alpha_bc=alpha_bc,
        save_checkpoints=save_checkpoints,
        verbose=True,
    )
    print(f"\nTotal sweep wall time: {time.time() - t0:.1f}s")

    _persist_results(result, net, save_dir, save_checkpoints, save_plot,
                     mode_label="lambda", M=M, K=K)
    return result


# --------------------------------------------------------------------------
# Replot mode — load existing checkpoints, render u(x,y) at chosen indices
# --------------------------------------------------------------------------

def replot_from_checkpoints(ckpt_path: str,
                            save_dir:  str,
                            mode:      str   = "fold",
                            k:         int   = None,
                            lam:       float = None) -> None:
    """
    Render one or more u(x,y) plots from a saved el_ode_checkpoints.pt file.

    mode = 'fold'   : default; the fold point (or final state if no fold)
    mode = 'all'    : one PNG per saved state
    mode = 'index'  : use the integer `k`
    mode = 'lambda' : use the saved state with λ closest to `lam`
    """
    if not _os.path.isabs(ckpt_path):
        ckpt_path = _os.path.join(_here, ckpt_path)
    if not _os.path.isabs(save_dir):
        save_dir = _os.path.join(_here, save_dir)
    if not _os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"Checkpoint file not found at {ckpt_path}.\n"
            f"Run `python run.py` first — checkpoints are saved by default."
        )
    _os.makedirs(save_dir, exist_ok=True)

    bundle      = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    sweep_mode  = bundle.get("mode", "lambda")
    lambdas     = np.asarray(bundle["lambdas"])
    fold_idx    = bundle.get("fold_idx", None)
    M, K        = bundle["M"], bundle["K"]
    states      = bundle["state_dicts"]
    n_states    = len(states)

    print(f"Loaded {ckpt_path}")
    print(f"  Sweep mode  : {sweep_mode}")
    print(f"  Architecture: M={M}, K={K}")
    print(f"  n_states    : {n_states}   λ-range [{lambdas.min():.3f}, "
          f"{lambdas.max():.3f}]")
    if fold_idx is not None:
        print(f"  fold        : k={fold_idx}, λ_fold ≈ {lambdas[fold_idx]:.4f}")
    else:
        print(f"  fold        : not detected")

    net = ELODENet(M=M, K=K)

    # Pick indices to plot
    if mode == "all":
        indices = list(range(n_states))
    elif mode == "index":
        if k is None:
            raise ValueError("mode='index' requires k")
        indices = [int(k)]
    elif mode == "lambda":
        if lam is None:
            raise ValueError("mode='lambda' requires lam")
        indices = [int(np.argmin(np.abs(lambdas - lam)))]
    else:   # 'fold' (default)
        if fold_idx is not None:
            # For norm-mode show the fold; for λ-mode show the LAST pre-fold.
            indices = [fold_idx if sweep_mode == "norm" else fold_idx - 1]
        else:
            indices = [n_states - 1]

    for ki in indices:
        lam_ki = float(lambdas[ki])
        _load_state_with_lam(net, states[ki])
        out = _os.path.join(save_dir, f"el_ode_u_lam{lam_ki:.3f}.png")
        info = plot_u_at(net, lam_ki, out)
        if fold_idx is not None:
            if ki == fold_idx:
                tag = "  (fold)"
            elif ki == fold_idx - 1:
                tag = "  (last lower)"
            elif ki > fold_idx:
                tag = "  (upper branch)"
            else:
                tag = "  (lower branch)"
        else:
            tag = ""
        print(f"  k={ki:3d}  λ={lam_ki:6.3f}  u_max={info['u_max']:.3f}  "
              f"u_rms={info['u_rms']:.3f}  -> {out}{tag}")


# --------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(
        description="ELODENet Bratu sweep + replot.",
    )

    # --- Shared options ------------------------------------------------
    p.add_argument("--mode", choices=["norm", "lambda"], default="norm",
                   help="Continuation strategy. 'norm' (default) traces the "
                        "full S-curve including upper branch; 'lambda' is the "
                        "old natural-λ sweep — lower branch only.")
    p.add_argument("--M", type=int, default=16)
    p.add_argument("--K", type=int, default=16)
    p.add_argument("--n-adam",   type=int, default=250)
    p.add_argument("--lr",       type=float, default=5e-3)
    p.add_argument("--seed",     type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="Quick smoke run: M=K=4, n_steps=16, n_adam=120")
    p.add_argument("--no-checkpoints", action="store_true",
                   help="Skip saving the checkpoint file")
    p.add_argument("--save-dir", type=str, default="results",
                   help="Output folder (default: bratu/el_ode/results/).")

    # --- Norm-mode options ---------------------------------------------
    p.add_argument("--s-start",   type=float, default=0.05)
    p.add_argument("--s-end",     type=float, default=3.0)
    p.add_argument("--n-s",       type=int,   default=75)
    p.add_argument("--lr-ell",    type=float, default=5e-3,
                   help="Adam LR for the trainable ell = log(λ) scalar "
                        "(norm mode).  Smaller than the old --lr-lambda "
                        "default because Adam now moves λ multiplicatively.")
    p.add_argument("--n-adam-scale", type=int, default=500,
                   help="Add this many Adam steps per unit s (norm mode). "
                        "Default 500: spend 250 + 500·s steps at each s — "
                        "necessary for the upper-branch tail.  Set to 0 "
                        "for the fast lower-branch-only configuration.")
    p.add_argument("--beta-norm", type=float, default=1e3,
                   help="Soft norm-constraint penalty weight (norm mode)")
    p.add_argument("--lam-init",  type=float, default=0.1,
                   help="Initial value of trainable λ (norm mode)")

    # --- Lambda-mode options -------------------------------------------
    p.add_argument("--lam-start", type=float, default=0.1)
    p.add_argument("--lam-end",   type=float, default=7.5)
    p.add_argument("--n-lambdas", type=int,   default=40)
    p.add_argument("--alpha-bc",  type=float, default=100.0)

    # --- Replot options ------------------------------------------------
    p.add_argument("--replot", action="store_true",
                   help="Skip the sweep; render u(x,y) from a checkpoint file.")
    p.add_argument("--ckpt", type=str, default="results/el_ode_checkpoints.pt",
                   help="Checkpoint file to read in --replot mode")
    p.add_argument("--all", action="store_true",
                   help="In --replot mode, plot u(x,y) for every state")
    p.add_argument("--k",   type=int,   default=None,
                   help="In --replot mode, plot the k-th state (0-indexed)")
    p.add_argument("--lam", type=float, default=None,
                   help="In --replot mode, plot the state with λ nearest this")

    args = p.parse_args()

    if args.replot:
        if   args.all:                 mode = "all"
        elif args.k is not None:       mode = "index"
        elif args.lam is not None:     mode = "lambda"
        else:                          mode = "fold"
        replot_from_checkpoints(ckpt_path=args.ckpt,
                                save_dir=args.save_dir,
                                mode=mode, k=args.k, lam=args.lam)
    elif args.mode == "norm":
        if args.quick:
            args.M, args.K = 4, 4
            args.n_s, args.n_adam = 16, 120
            args.s_end = 1.5            # smaller range for the smoke run
            args.n_adam_scale = 0       # turn off scaling: keep ~60 s wall time
        run_norm_sweep(M=args.M, K=args.K,
                       s_start=args.s_start, s_end=args.s_end,
                       n_s=args.n_s,
                       n_adam_per_step=args.n_adam,
                       n_adam_scale_s=args.n_adam_scale,
                       lr=args.lr, lr_ell=args.lr_ell,
                       beta_norm=args.beta_norm, lam_init=args.lam_init,
                       seed=args.seed,
                       save_dir=args.save_dir,
                       save_checkpoints=not args.no_checkpoints)
    else:   # args.mode == "lambda"
        if args.quick:
            args.M, args.K = 4, 4
            args.n_lambdas, args.n_adam = 10, 100
        run_lambda_sweep(M=args.M, K=args.K,
                         lam_start=args.lam_start, lam_end=args.lam_end,
                         n_lambdas=args.n_lambdas,
                         n_adam_per_step=args.n_adam,
                         lr=args.lr, alpha_bc=args.alpha_bc,
                         seed=args.seed,
                         save_dir=args.save_dir,
                         save_checkpoints=not args.no_checkpoints)