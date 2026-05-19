"""
CLI: visualise u_θ(x, y) for a saved BratuNet checkpoint.

Works for both methods (adam_only and newton_el).

Usage
-----
    python bratu/common/plot_u.py \\
        --checkpoint bratu/adam_only/checkpoints/net_step_010.pt \\
        --M 16 --K 16 --grid 70 --lam 2.5 --s 0.8

    python bratu/common/plot_u.py \\
        --checkpoint bratu/newton_el/checkpoints/newton_step_010.pt \\
        --M 8 --K 8 --grid 50 --lam 2.5 --s 0.8

Output
------
A single PNG saved next to the checkpoint as `{checkpoint}_u_plot.png`,
with three panels:
    1. 2-D heatmap of u_θ(x, y),
    2. 3-D surface of u_θ(x, y),
    3. mid-line cross-sections u_θ(0.5, y) and u_θ(x, 0.5).

The figure title is "{method}, λ=…, s=…, u_mid=…", with `method` inferred
from the checkpoint path (`adam_only` or `newton_el`).
"""

from __future__ import annotations

import argparse
import importlib.util as _ilu
import os as _os

import matplotlib.pyplot as plt
import numpy as np
import torch
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401  (registers 3d projection)


def _load(name: str, path: str):
    spec = _ilu.spec_from_file_location(name, path)
    mod  = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_here = _os.path.dirname(_os.path.abspath(__file__))                # bratu/common/
_fwd  = _load("forward", _os.path.join(_here, "forward.py"))
BratuNet = _fwd.BratuNet


def _infer_method_name(checkpoint_path: str) -> str:
    """
    Recover a human-readable method label from the checkpoint path.

    Looks for "/adam_only/" or "/newton_el/" in the absolute, normalised
    path; falls back to the immediate parent directory name otherwise.
    """
    abs_norm = _os.path.normpath(_os.path.abspath(checkpoint_path))
    parts    = abs_norm.split(_os.sep)
    if "adam_only" in parts:
        return "adam_only"
    if "newton_el" in parts:
        return "newton_el"
    return _os.path.basename(_os.path.dirname(abs_norm))


def make_figure(u: np.ndarray,
                xs: np.ndarray,
                ys: np.ndarray,
                title: str) -> plt.Figure:
    """Build the 3-panel figure (heatmap / 3-D surface / midline cross-sections)."""
    Xn, Yn = np.meshgrid(xs, ys)
    mid_idx = u.shape[0] // 2

    fig = plt.figure(figsize=(15, 4.8))
    fig.suptitle(title, fontsize=12)

    # ---- Panel 1: 2-D heatmap -----------------------------------------
    ax0 = fig.add_subplot(1, 3, 1)
    im  = ax0.imshow(
        u, origin="lower", extent=(0.0, 1.0, 0.0, 1.0),
        cmap="viridis", aspect="equal",
    )
    ax0.set_xlabel("x"); ax0.set_ylabel("y")
    ax0.set_title(r"$u_\theta(x, y)$  heatmap")
    fig.colorbar(im, ax=ax0, fraction=0.046, pad=0.04)

    # ---- Panel 2: 3-D surface -----------------------------------------
    ax1 = fig.add_subplot(1, 3, 2, projection="3d")
    ax1.plot_surface(Xn, Yn, u, cmap="viridis",
                     rstride=1, cstride=1, edgecolor="none", alpha=0.92)
    ax1.set_xlabel("x"); ax1.set_ylabel("y"); ax1.set_zlabel(r"$u$")
    ax1.set_title(r"$u_\theta(x, y)$  surface")

    # ---- Panel 3: mid-line cross sections -----------------------------
    ax2 = fig.add_subplot(1, 3, 3)
    ax2.plot(ys, u[:, mid_idx], "b-",  lw=1.7, label=r"$u_\theta(0.5,\, y)$")
    ax2.plot(xs, u[mid_idx, :], "r--", lw=1.7, label=r"$u_\theta(x,\, 0.5)$")
    ax2.set_xlabel(r"position along cross-section")
    ax2.set_ylabel(r"$u_\theta$")
    ax2.set_title("midline cross sections")
    ax2.grid(alpha=0.4)
    ax2.legend(loc="best")

    plt.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    return fig


def main():
    p = argparse.ArgumentParser(
        description="Plot u_θ(x,y) from a BratuNet checkpoint."
    )
    p.add_argument("--checkpoint", required=True,
                   help="Path to a torch state_dict .pt file")
    p.add_argument("--M",    type=int,   required=True, help="number of outer neurons")
    p.add_argument("--K",    type=int,   required=True, help="number of inner directions")
    p.add_argument("--grid", type=int,   required=True, help="evaluation grid size N")
    p.add_argument("--lam",  type=float, required=True, help="λ value (for the title)")
    p.add_argument("--s",    type=float, required=True, help="target norm s (for the title)")
    args = p.parse_args()

    if not _os.path.exists(args.checkpoint):
        raise FileNotFoundError(args.checkpoint)

    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    net   = BratuNet(M=args.M, K=args.K)
    net.load_state_dict(state)
    net.eval()

    xs = np.linspace(0.0, 1.0, args.grid)
    ys = np.linspace(0.0, 1.0, args.grid)
    Xn, Yn = np.meshgrid(xs, ys)
    X = torch.tensor(Xn, dtype=torch.float32)
    Y = torch.tensor(Yn, dtype=torch.float32)
    with torch.no_grad():
        u = net(X, Y).cpu().numpy()

    mid_idx = args.grid // 2
    u_mid   = float(u[mid_idx, mid_idx])

    method = _infer_method_name(args.checkpoint)
    title  = (
        f"{method},  "
        rf"$\lambda={args.lam:g}$,  "
        rf"$s={args.s:g}$,  "
        rf"$u_{{\rm mid}}={u_mid:.4f}$"
    )

    fig = make_figure(u, xs, ys, title)

    out_path = f"{args.checkpoint}_u_plot.png"
    fig.savefig(out_path, dpi=200)
    plt.close(fig)

    print(f"Saved -> {out_path}")
    print(f"  method = {method}")
    print(f"  λ      = {args.lam}    s      = {args.s}    u_mid  = {u_mid:.4f}")
    print(f"  u range = [{u.min():.4f}, {u.max():.4f}]")


if __name__ == "__main__":
    main()
