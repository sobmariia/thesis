"""
Activations on BOTH branches at matched λ.

Variant of activations_compare.py that shows lower-branch (before
critical point) and upper-branch (after critical point) activations for
each available method, all in one figure.

For the question "how do activations look before vs after the fold?":
run this once and you get all four (method × branch) panels side by side.

Configure at the top:
    TARGET_LAMBDA = 6.0   # λ value matched in both branches

Output:
    bratu/common/results/09_activations_branches_lam{LAM}.png

Run after both sweeps have completed and produced their log files.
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

TARGET_LAMBDA = 6.0           # λ value to match across both branches

# Fallback steps if logs missing (one per branch)
FALLBACK_STEP_LOWER = 6
FALLBACK_STEP_UPPER = 12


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
    prev = +1
    for k in sorted(log_info.keys()):
        det = log_info[k][2]
        if prev == +1 and det == -1:
            return k
        prev = det
    return None


def best_step_for_lambda(log_info, target_lam, branch):
    if not log_info:
        return None
    first_fold = find_first_fold_step(log_info)
    ks = sorted(log_info.keys())
    if first_fold is None:
        candidates = ks
    elif branch == "lower":
        candidates = [k for k in ks if k < first_fold]
    else:
        candidates = [k for k in ks if k >= first_fold]
    if not candidates:
        return None
    best_k = min(candidates, key=lambda k: abs(log_info[k][1] - target_lam))
    s, lam, _ = log_info[best_k]
    return (best_k, s, lam)


# ==========================================================================
# Plotting
# ==========================================================================

def load_net_from_checkpoint(ckpt_path: str):
    if not _os.path.exists(ckpt_path):
        return None
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    M, K  = state["a"].shape
    net   = BratuNet(M=int(M), K=int(K))
    net.load_state_dict(state)
    net.eval()
    return net


def plot_method_row(axes_row, net, header_text: str):
    t_grid = net.t_grid.detach().cpu().numpy()
    sigma1 = [p.detach().cpu().numpy() for p in net.sigma1]
    sigma2 = [p.detach().cpu().numpy() for p in net.sigma2]
    tanh_ref   = np.tanh(t_grid)
    linear_ref = t_grid / T_MAX

    ax_s1 = axes_row[0]
    for s1 in sigma1:
        ax_s1.plot(t_grid, s1, color="tab:blue", lw=0.7, alpha=0.25)
    ax_s1.plot(t_grid, tanh_ref, "k--", lw=1.6, label=r"init: $\tanh(t)$")
    ax_s1.set_xlabel("t")
    ax_s1.set_ylabel(r"$\sigma_{1,ij}(t)$")
    ax_s1.set_title(rf"{header_text}: $\sigma_{{1,ij}}$ "
                    rf"({len(sigma1)} curves)")
    ax_s1.grid(alpha=0.4)
    ax_s1.legend(loc="best", fontsize=8)

    ax_s2 = axes_row[1]
    cmap = plt.get_cmap("viridis", len(sigma2))
    for i, s2 in enumerate(sigma2):
        ax_s2.plot(t_grid, s2, lw=1.2, color=cmap(i), alpha=0.85)
    ax_s2.plot(t_grid, linear_ref, "k--", lw=1.6,
               label=r"init: $t/T_{\max}$")
    ax_s2.set_xlabel("t")
    ax_s2.set_ylabel(r"$\sigma_{2,i}(t)$")
    ax_s2.set_title(rf"{header_text}: $\sigma_{{2,i}}$ "
                    rf"({len(sigma2)} curves)")
    ax_s2.grid(alpha=0.4)
    ax_s2.legend(loc="best", fontsize=8)


# ==========================================================================
# Main
# ==========================================================================

def main():
    print(f"Comparing activations on BOTH branches at λ ≈ {TARGET_LAMBDA}")
    print()

    rows = []
    for method_name, subdir, log_name, ckpt_prefix in METHODS:
        log_path = _os.path.join(_parent, subdir, "results", log_name)
        ckpt_dir = _os.path.join(_parent, subdir, "checkpoints")
        info     = parse_log(log_path)

        for branch in ["lower", "upper"]:
            picked = (best_step_for_lambda(info, TARGET_LAMBDA, branch)
                      if info else None)
            if picked is None:
                k_used = (FALLBACK_STEP_LOWER if branch == "lower"
                          else FALLBACK_STEP_UPPER)
                s_used, lam_used = float("nan"), float("nan")
                print(f"  {method_name} {branch}: log missing, "
                      f"fallback k={k_used}")
            else:
                k_used, s_used, lam_used = picked
                print(f"  {method_name} {branch}: k={k_used}, "
                      f"s={s_used:.4f}, λ={lam_used:.4f}")

            ckpt_path = _os.path.join(ckpt_dir,
                                      f"{ckpt_prefix}{k_used:03d}.pt")
            net = load_net_from_checkpoint(ckpt_path)
            if net is None:
                print(f"    skip {method_name} {branch}: "
                      f"checkpoint not found at {ckpt_path}")
                continue
            rows.append((method_name, branch, net,
                         k_used, s_used, lam_used))

    if not rows:
        raise FileNotFoundError(
            "No checkpoints found.  Make sure both sweeps have produced "
            "per-step checkpoints in adam_only/checkpoints/ and "
            "newton_el/checkpoints/."
        )

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 2, figsize=(13, 4.5 * n_rows),
                             squeeze=False)

    print()
    for i, (method_name, branch, net,
            k_used, s_used, lam_used) in enumerate(rows):
        if not np.isnan(lam_used):
            header = (rf"{method_name} ({branch}):  k={k_used}, "
                      rf"$s={s_used:.3f}$, $\lambda={lam_used:.3f}$")
        else:
            header = rf"{method_name} ({branch}):  k={k_used}"
        plot_method_row(axes[i], net, header)

    fig.suptitle(
        rf"Activations before vs after the critical point  "
        rf"(matched at $\lambda \approx {TARGET_LAMBDA}$)",
        fontsize=14,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.97))

    out_name = (f"09_activations_branches_"
                f"lam{int(round(TARGET_LAMBDA)):02d}.png")
    out_path = _os.path.join(_out_dir, out_name)
    plt.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved → {out_path}")


if __name__ == "__main__":
    main()