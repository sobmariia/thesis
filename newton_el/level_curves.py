"""
Clip a level line of xi(x,y) = w1*x + w2*y + b = t against [0,1]^2.

The level set of xi inside the unit square is either empty, a single point
(corner-tangent — degenerate), or a straight segment.  We need it as
N_s uniformly-sampled (x, y) points along the segment, plus the segment
length, so that subsequent steps can integrate

        A(t) = integral_{xi = t inside Omega}
                ( c1^2 [sigma_2'(x)]^2 + c2^2 [sigma_1'(y)]^2 ) ds

via the trapezoid rule.

This file does ONLY the clipping + sampling.  No PyTorch, no activations.
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np

# Numerical tolerance for "inside [0,1]" and "duplicate point" tests.
_EPS = 1e-9


def level_curve_segment(
    w1: float,
    w2: float,
    b:  float,
    t:  float,
    N_s: int = 50,
) -> Tuple[Optional[np.ndarray], float]:
    """
    Find the segment of the line  w1*x + w2*y + b = t  inside [0,1]^2 and
    return N_s uniformly sampled (x, y) points on it together with its
    length.  If the line does not intersect the unit square (or grazes it
    at a single point) return  (None, 0.0).

    Returns
    -------
    samples : (N_s, 2) ndarray of (x, y) coordinates, or None.
    length  : segment length L >= 0.
    """
    rhs = t - b   # line equation: w1*x + w2*y = rhs

    # Fully degenerate line (both direction weights zero).
    if abs(w1) < _EPS and abs(w2) < _EPS:
        return None, 0.0

    # Collect every intersection with the four edges that lies inside the
    # closed unit square (with tolerance).  Coordinates are clamped into
    # [0, 1] to undo round-off if a hit lands at e.g. y = -1e-16.
    hits = []

    if abs(w2) > _EPS:
        # x = 0 edge:  w2*y = rhs   -> y = rhs / w2
        y = rhs / w2
        if -_EPS <= y <= 1.0 + _EPS:
            hits.append((0.0, max(0.0, min(1.0, y))))
        # x = 1 edge:  w2*y = rhs - w1   -> y = (rhs - w1) / w2
        y = (rhs - w1) / w2
        if -_EPS <= y <= 1.0 + _EPS:
            hits.append((1.0, max(0.0, min(1.0, y))))

    if abs(w1) > _EPS:
        # y = 0 edge:  w1*x = rhs   -> x = rhs / w1
        x = rhs / w1
        if -_EPS <= x <= 1.0 + _EPS:
            hits.append((max(0.0, min(1.0, x)), 0.0))
        # y = 1 edge:  w1*x = rhs - w2   -> x = (rhs - w2) / w1
        x = (rhs - w2) / w1
        if -_EPS <= x <= 1.0 + _EPS:
            hits.append((max(0.0, min(1.0, x)), 1.0))

    # Deduplicate (a corner gives the same hit on two edges; a line tangent
    # at a corner gives a single unique hit and so cannot form a segment).
    unique = []
    for h in hits:
        ph = np.asarray(h, dtype=np.float64)
        if all(np.linalg.norm(ph - np.asarray(u)) > 1e-7 for u in unique):
            unique.append(h)

    if len(unique) < 2:
        return None, 0.0

    # If somehow >2 unique hits (shouldn't happen for a single line segment),
    # take the two most-distant ones.
    if len(unique) > 2:
        max_d, p_a, p_b = -1.0, None, None
        for i in range(len(unique)):
            for j in range(i + 1, len(unique)):
                d = np.linalg.norm(np.asarray(unique[i]) - np.asarray(unique[j]))
                if d > max_d:
                    max_d, p_a, p_b = d, unique[i], unique[j]
        endpoints = [p_a, p_b]
    else:
        endpoints = unique

    p0 = np.asarray(endpoints[0], dtype=np.float64)
    p1 = np.asarray(endpoints[1], dtype=np.float64)
    length = float(np.linalg.norm(p1 - p0))
    if length < _EPS:
        return None, 0.0

    s = np.linspace(0.0, 1.0, N_s)[:, None]                # (N_s, 1)
    samples = (1.0 - s) * p0[None, :] + s * p1[None, :]    # (N_s, 2)
    return samples, length


# --------------------------------------------------------------------------
# Visual test
# --------------------------------------------------------------------------

if __name__ == "__main__":
    w1, w2, b = 1.0, 1.0, 0.0
    test_ts   = [0.5, 1.0, 1.5]
    expected  = {                # geometric expectations for the visual check
        0.5: ("(0, 0.5) -> (0.5, 0)",  np.sqrt(0.5)),
        1.0: ("(0, 1)   -> (1, 0)",    np.sqrt(2.0)),
        1.5: ("(0.5, 1) -> (1, 0.5)",  np.sqrt(0.5)),
    }

    fig, ax = plt.subplots(figsize=(6, 6))
    # Unit square outline
    sq = plt.Rectangle((0, 0), 1, 1, fill=False, edgecolor="k", lw=1.5)
    ax.add_patch(sq)

    print(f"{'t':>4}  {'len':>7}  {'expected':>26}  {'L_meas - L_exp':>14}")
    print("-" * 60)
    colors = ["tab:blue", "tab:orange", "tab:green"]
    for t, color in zip(test_ts, colors):
        samples, length = level_curve_segment(w1, w2, b, t, N_s=50)
        descr, L_exp = expected[t]
        if samples is None:
            print(f"{t:4.2f}    None      {'(no intersection)':>26}")
            continue
        ax.plot(samples[:, 0], samples[:, 1], "o-",
                color=color, ms=3, lw=1.6,
                label=f"t={t}: {descr}, L={length:.4f}")
        # Mark endpoints
        ax.plot([samples[0, 0], samples[-1, 0]],
                [samples[0, 1], samples[-1, 1]],
                "s", color=color, ms=8, mfc="none", mew=1.5)
        print(f"{t:4.2f}  {length:7.4f}  {descr:>26}  {length-L_exp:+14.2e}")

    # Sanity: lines outside the square -> None
    for t_out in (-0.5, 2.5):
        samples, length = level_curve_segment(w1, w2, b, t_out, N_s=50)
        assert samples is None and length == 0.0, (
            f"Expected no intersection for t={t_out}, got length={length}"
        )
    print(f"\nLines at t=-0.5 and t=2.5 correctly returned (None, 0.0)")

    # Sanity: axis-aligned line  w1=0, w2=1, b=0, t=0.3  ->  y=0.3, length 1
    samp, L = level_curve_segment(0.0, 1.0, 0.0, 0.3, N_s=50)
    assert samp is not None and abs(L - 1.0) < 1e-9, "Horizontal line case failed"
    print(f"Axis-aligned y=0.3 line:  length={L:.4f} (expected 1.0)")

    # Sanity: corner-tangent  x+y=0  ->  only (0,0), no segment
    samp, L = level_curve_segment(1.0, 1.0, 0.0, 0.0, N_s=50)
    assert samp is None and L == 0.0, "Corner-tangent line should give None"
    print(f"Corner-tangent line x+y=0: returned (None, 0.0) ✓")

    ax.set_xlim(-0.1, 1.1); ax.set_ylim(-0.1, 1.1)
    ax.set_aspect("equal")
    ax.grid(alpha=0.4)
    ax.set_xlabel("x"); ax.set_ylabel("y")
    ax.set_title(r"Level curves of $\xi=x+y$ clipped to $[0,1]^2$")
    ax.legend(fontsize=9, loc="upper right")
    plt.tight_layout()
    out_path = "05a_level_curves.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\nSaved visual test plot -> {out_path}")
