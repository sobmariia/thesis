"""
Visualise learned activation functions for both methods (adam_only and
newton_el), MATCHED AT THE SAME λ VALUE.

Each method's continuation sweep produces a different λ trajectory along
the same s-grid, so to compare apples-to-apples we pick the *step* in
each method whose learned λ is closest to a target value, restricted to
the chosen side of the fold.

Configure at the top:
    TARGET_LAMBDA = 6.0     # which λ to compare at
    BRANCH        = "lower" # "lower" or "upper" side of the fold

Output:
    bratu/common/results/09_activations_compare_lam{LAM}_{BRANCH}.png

The script parses each method's run log to find the closest matching
step.  If a log is missing, the script falls back to a configurable
default step for that method.

Run the script after both sweeps have completed:
    python bratu/adam_only/norm_continuation.py    >  adam_only/results/07_norm_continuation.log 2>&1
    python bratu/newton_el/newton_sweep.py        >  newton_el/results/11_newton_sweep.log     2>&1
    python bratu/common/activations_compare.py
"""

from __future__ import annotations

import importlib.util as _ilu
import os as _os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch


# ==========================================================================
# Configuration
# ==========================================================================

TARGET_LAMBDA = 6.0          # λ value to compare activations at
BRANCH        = "lower"      # "lower" or "upper" side of the fold

# Fallback step (used per-method if its log file is missing)
FALLBACK_STEP = 6


# ==========================================================================
# Paths and BratuNet loader
# ==========================================================================

def _load(name: str, path: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here    = _os.path.dirname(_os.path.abspath(__file__))   # bratu/common/
_parent  = _os.path.dirname(_here)                        # bratu/

_fwd     = _load("forward", _os.path.join(_here, "forward.py"))
BratuNet = _fwd.BratuNet
T_MAX    = _fwd.T_MAX

# Each method: (display name, subdir, log filename, checkpoint prefix)
METHODS = [
    ("Adam-only", "adam_only", "07_norm_continuation.log", "adam_step_"),
    ("Newton-EL", "newton_el", "11_newton_sweep.log",       "newton_step_"),
]

_out_dir = _os.path.join(_here, "results")
_os.makedirs(_out_dir, exist_ok=True)


# ==========================================================================
# Log parsing + best-step search
# ==========================================================================

def parse_log(path: str) -> dict:
    """Return dict {k: (s, lam, det_sign)}.  Empty if log unreadable."""
    info = {}
    if not _os.path.exists(path):
        return info
    with open(path) as f:
        for line in f:
            m = re.match(r"^\s*(\d+)\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s+", line)
            if not m:
                continue
            k   = int(m.group(1))
            s   = float(m.group(2))
            lam = float(m.group(3))
            det_m = re.search(r"\s([+-]1)\s+\d+", line)
            det = int(det_m.group(1)) if det_m else +1
            info[k] = (s, lam, det)
    return info


def find_first_fold_step(log_info: dict):
    """First k where det_sign transitions from +1 to -1.  None if no fold."""
    prev = +1
    for k in sorted(log_info.keys()):
        det = log_info[k][2]
        if prev == +1 and det == -1:
            return k
        prev = det
    return None


def best_step_for_lambda(log_info: dict, target_lam: float,
                         branch: str) -> tuple:
    """Find step in log_info on the given branch whose λ is closest to
    target_lam.  Returns (k, s, lam) or None if no candidates."""
    if not log_info:
        return None
    first_fold = find_first_fold_step(log_info)
    ks = sorted(log_info.keys())
    if first_fold is None:
        candidates = ks
    elif branch == "lower":
        candidates = [k for k in ks if k < first_fold]
    else:  # upper
        candidates = [k for k in ks if k >= first_fold]
    if not candidates:
        return None
    best_k = min(candidates, key=lambda k: abs(log_info[k][1] - target_lam))
    s, lam, _ = log_info[best_k]
    return (best_k, s, lam)


# ==========================================================================
# Checkpoint loading + plotting
# ==========================================================================

def load_net_from_checkpoint(ckpt_path: str):
    """Return a BratuNet loaded from ckpt_path, or None if file missing."""
    if not _os.path.exists(ckpt_path):
        return None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    M, K  = state["a"].shape
    net   = BratuNet(M=int(M), K=int(K))
    net.load_state_dict(state)
    net.eval()
    return net


def plot_method_row(axes_row, net, header_text: str):
    """Plot σ_1 and σ_2 panels for one method into a row of two axes."""
    t_grid = net.t_grid.detach().cpu().numpy()
    sigma1 = [p.detach().cpu().numpy() for p in net.sigma1]
    sigma2 = [p.detach().cpu().numpy() for p in net.sigma2]
    tanh_ref   = np.tanh(t_grid)
    linear_ref = t_grid / T_MAX

    # σ_{1,ij}: many faint curves
    ax_s1 = axes_row[0]
    for s1 in sigma1:
        ax_s1.plot(t_grid, s1, color="tab:blue", lw=0.7, alpha=0.25)
    ax_s1.plot(t_grid, tanh_ref, "k--", lw=1.6, label=r"init: $\tanh(t)$")
    ax_s1.set_xlabel("t")
    ax_s1.set_ylabel(r"$\sigma_{1,ij}(t)$")
    ax_s1.set_title(rf"{header_text}: $\sigma_{{1,ij}}$  ({len(sigma1)} curves)")
    ax_s1.grid(alpha=0.4)
    ax_s1.legend(loc="best")

    # σ_{2,i}: M distinct curves
    ax_s2 = axes_row[1]
    cmap = plt.get_cmap("viridis", len(sigma2))
    for i, s2 in enumerate(sigma2):
        ax_s2.plot(t_grid, s2, lw=1.2, color=cmap(i), alpha=0.85,
                   label=f"$i={i}$" if len(sigma2) <= 8 else None)
    ax_s2.plot(t_grid, linear_ref, "k--", lw=1.6,
               label=rf"init: $t/T_{{\max}}$")
    ax_s2.set_xlabel("t")
    ax_s2.set_ylabel(r"$\sigma_{2,i}(t)$")
    ax_s2.set_title(rf"{header_text}: $\sigma_{{2,i}}$  ({len(sigma2)} curves)")
    ax_s2.grid(alpha=0.4)
    ax_s2.legend(loc="best", fontsize=8,
                 ncol=2 if len(sigma2) > 8 else 1)


# ==========================================================================
# Main
# ==========================================================================

def main():
    print(f"Comparing activations at λ ≈ {TARGET_LAMBDA}, {BRANCH} branch")
    print()

    rows = []   # list of (method_name, net, k_used, s_used, lam_used)

    for method_name, subdir, log_name, ckpt_prefix in METHODS:
        log_path  = _os.path.join(_parent, subdir, "results", log_name)
        ckpt_dir  = _os.path.join(_parent, subdir, "checkpoints")

        info = parse_log(log_path)
        if info:
            picked = best_step_for_lambda(info, TARGET_LAMBDA, BRANCH)
        else:
            picked = None

        if picked is None:
            k_used = FALLBACK_STEP
            s_used, lam_used = float("nan"), float("nan")
            print(f"  {method_name}: log not parsed, "
                  f"falling back to step k={k_used}")
        else:
            k_used, s_used, lam_used = picked
            print(f"  {method_name}: matched at k={k_used}, "
                  f"s={s_used:.4f}, λ={lam_used:.4f}")

        ckpt_path = _os.path.join(ckpt_dir, f"{ckpt_prefix}{k_used:03d}.pt")
        net = load_net_from_checkpoint(ckpt_path)
        if net is None:
            print(f"    skip {method_name}: checkpoint {ckpt_path} not found")
            continue
        print(f"    loaded {_os.path.basename(ckpt_path)}  "
              f"(M={net.M}, K={net.K})")
        rows.append((method_name, net, k_used, s_used, lam_used))

    if not rows:
        raise FileNotFoundError(
            "No checkpoints found.  Make sure both sweeps have been run "
            "and the per-step checkpoints exist in adam_only/checkpoints/ "
            "and newton_el/checkpoints/."
        )

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 5 * n_rows),
                             squeeze=False)

    print()
    for row_idx, (method_name, net, k_used, s_used, lam_used) in enumerate(rows):
        if not np.isnan(lam_used):
            header = rf"{method_name}  (k={k_used}, $s={s_used:.3f}$, $\lambda={lam_used:.3f}$)"
        else:
            header = rf"{method_name}  (k={k_used})"
        plot_method_row(axes[row_idx], net, header)

    fig.suptitle(
        rf"Activations matched at $\lambda \approx {TARGET_LAMBDA}$, "
        rf"{BRANCH} branch",
        fontsize=14,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.96))

    out_name = (f"09_activations_compare_lam{int(round(TARGET_LAMBDA)):02d}"
                f"_{BRANCH}.png")
    out_path = _os.path.join(_out_dir, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved → {out_path}  (300 dpi)")


if __name__ == "__main__":
    main()