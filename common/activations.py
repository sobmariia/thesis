"""
Discrete activation-function representation.

Each activation sigma_{1,ij}, sigma_{2,i} is stored as the values it takes on
a fixed uniform grid of N_GRID_T points in [T_MIN, T_MAX].  Only the values
are trainable (nn.Parameter); the knot positions t_grid are a plain tensor.

Public API:

    eval_activation(sigma_grid, t_grid, t)
        Linear interpolation; t may be any shape (e.g. (N, N) from the
        collocation grid, or a 1D linspace for plotting).

    eval_activation_deriv(sigma_grid, t_grid)
        Returns sigma'(t_k) at each knot via central FD, with one-sided
        differences at the endpoints.
"""

from __future__ import annotations

import matplotlib.pyplot as plt
import torch
import torch.nn as nn

torch.manual_seed(42)

# Activation-grid configuration (shared by every sigma_{1,ij} and sigma_{2,i})
N_GRID_T = 100
T_MIN    = -5.0
T_MAX    =  5.0


def make_t_grid(n: int = N_GRID_T,
                t_min: float = T_MIN,
                t_max: float = T_MAX,
                dtype=torch.float32) -> torch.Tensor:
    """Uniform t-grid; plain tensor (not trained)."""
    return torch.linspace(t_min, t_max, n, dtype=dtype)


def make_sigma_grid_sigmoid(t_grid: torch.Tensor) -> nn.Parameter:
    """Initial values: standard sigmoid sigma(t_k) = 1 / (1 + exp(-t_k))."""
    return nn.Parameter(torch.sigmoid(t_grid).clone())


def make_sigma_grid_linear(t_grid: torch.Tensor,
                           t_max: float = T_MAX) -> nn.Parameter:
    """
    Identity-like initialisation: sigma(t) = t / t_max,  range [-1, 1].

    Used for sigma_{2,i} so the outer activation does NOT saturate — Adam
    can push the slope past 1/T_MAX freely, letting u reach the amplitudes
    needed near the Bratu fold (u_mid ≈ 1.4 at λ ≈ 6.81 on the unit square)
    instead of being clipped at the sigmoid-init ceiling of 1.
    """
    return nn.Parameter((t_grid / t_max).clone())


def make_sigma_grid_tanh(t_grid: torch.Tensor) -> nn.Parameter:
    """Initial values: sigma(t_k) = tanh(t_k), range [-1, 1] (anti-symmetric)."""
    return nn.Parameter(torch.tanh(t_grid).clone())


# --------------------------------------------------------------------------
# Evaluation by linear interpolation
# --------------------------------------------------------------------------

def eval_activation(sigma_grid: torch.Tensor,
                    t_grid:     torch.Tensor,
                    t:          torch.Tensor) -> torch.Tensor:
    """
    Piecewise-linear interpolation of sigma at arbitrary inputs t.

    Parameters
    ----------
    sigma_grid : (N_GRID_T,) values sigma(t_k).  Trainable.
    t_grid     : (N_GRID_T,) uniform knot positions.  NOT trainable.
    t          : tensor of any shape (..., ).  Inputs at which to evaluate.

    Returns
    -------
    sigma(t) : same shape as t.

    Notes
    -----
    *  Inputs falling outside [t_grid[0], t_grid[-1]] are clamped to the
       boundary, so the activation extends as a piecewise-constant tail.
    *  The dt step is read once from the first two knots — assumes a uniform
       grid (which it is, by construction in make_t_grid).
    """
    n_grid = t_grid.numel()
    t_min  = t_grid[0]
    t_max  = t_grid[-1]
    dt     = t_grid[1] - t_grid[0]

    t_eff   = t.clamp(t_min, t_max)
    idx_f   = (t_eff - t_min) / dt
    idx_l   = idx_f.floor().long().clamp(0, n_grid - 2)
    frac    = idx_f - idx_l.to(idx_f.dtype)

    v_l = sigma_grid[idx_l]
    v_h = sigma_grid[idx_l + 1]
    return v_l + frac * (v_h - v_l)


def eval_activation_deriv(sigma_grid: torch.Tensor,
                          t_grid:     torch.Tensor) -> torch.Tensor:
    """
    Derivative sigma'(t_k) at every knot.

    Central differences in the interior:
        sigma'(t_k) = (sigma_{k+1} - sigma_{k-1}) / (2*dt)
    One-sided (forward / backward) at the endpoints:
        sigma'(t_0)     = (sigma_1     - sigma_0)     / dt
        sigma'(t_{N-1}) = (sigma_{N-1} - sigma_{N-2}) / dt

    Returns
    -------
    sigma_deriv : same shape as sigma_grid.
    """
    if sigma_grid.shape != t_grid.shape:
        raise ValueError(
            f"sigma_grid {tuple(sigma_grid.shape)} and t_grid"
            f" {tuple(t_grid.shape)} must match"
        )

    dt   = t_grid[1] - t_grid[0]
    out  = torch.empty_like(sigma_grid)
    out[1:-1] = (sigma_grid[2:] - sigma_grid[:-2]) / (2.0 * dt)   # central
    out[0]    = (sigma_grid[1]  - sigma_grid[0])    / dt           # forward
    out[-1]   = (sigma_grid[-1] - sigma_grid[-2])   / dt           # backward
    return out


# --------------------------------------------------------------------------
# Verification plot
# --------------------------------------------------------------------------

if __name__ == "__main__":
    t_grid     = make_t_grid()
    sigma_grid = make_sigma_grid_sigmoid(t_grid)

    print(f"t_grid     : shape={tuple(t_grid.shape)},     "
          f"range=[{t_grid[0].item():.1f}, {t_grid[-1].item():.1f}],  "
          f"dt={(t_grid[1]-t_grid[0]).item():.4f}")
    print(f"sigma_grid : shape={tuple(sigma_grid.shape)},  "
          f"is Parameter? {isinstance(sigma_grid, nn.Parameter)}")
    print(f"             values at t=0: {eval_activation(sigma_grid, t_grid, torch.tensor(0.0)).item():.4f}"
          f"  (expected 0.5)")
    print(f"             values at t=5: {eval_activation(sigma_grid, t_grid, torch.tensor(5.0)).item():.4f}"
          f"  (expected sigmoid(5) = {torch.sigmoid(torch.tensor(5.0)).item():.4f})")

    # Test 2D-input case (mimic the (N, N) collocation grid evaluation).
    test_2d = torch.linspace(-3, 3, 50).reshape(-1, 1).expand(50, 50)
    out_2d  = eval_activation(sigma_grid, t_grid, test_2d)
    print(f"             2D input shape {tuple(test_2d.shape)} -> output shape "
          f"{tuple(out_2d.shape)}  (matches input ✓)")

    # ---- Plot sigma and sigma' on a 200-point linspace ----
    t_dense = torch.linspace(T_MIN, T_MAX, 200)
    with torch.no_grad():
        sig_vals_dense = eval_activation(sigma_grid, t_grid, t_dense)
        sig_deriv_grid = eval_activation_deriv(sigma_grid, t_grid)
        # Reference (analytic) sigmoid + its derivative for visual comparison.
        sig_ref        = torch.sigmoid(t_dense)
        sig_deriv_ref  = sig_ref * (1 - sig_ref)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))

    axes[0].plot(t_dense.numpy(), sig_vals_dense.numpy(),
                 "b-",  lw=2, label="eval_activation (interp)")
    axes[0].plot(t_dense.numpy(), sig_ref.numpy(),
                 "k--", lw=1, alpha=0.7, label="sigmoid (analytic)")
    axes[0].set_xlabel("t"); axes[0].set_ylabel(r"$\sigma(t)$")
    axes[0].set_title(r"Initial $\sigma(t)$ — sigmoid"); axes[0].grid(alpha=0.4); axes[0].legend()

    axes[1].plot(t_grid.numpy(), sig_deriv_grid.numpy(),
                 "ro-", ms=3, lw=1.2, label=r"$\sigma'$ FD on knots")
    axes[1].plot(t_dense.numpy(), sig_deriv_ref.numpy(),
                 "k--", lw=1, alpha=0.7, label=r"$\sigma(1-\sigma)$ analytic")
    axes[1].set_xlabel("t"); axes[1].set_ylabel(r"$\sigma'(t)$")
    axes[1].set_title("Initial derivative (central FD + one-sided ends)")
    axes[1].grid(alpha=0.4); axes[1].legend()

    plt.tight_layout()
    out_path = "02_activations_init.png"
    plt.savefig(out_path, dpi=110)
    plt.close(fig)
    print(f"\nSaved verification plot to: {out_path}")

    # Quantitative sanity: max |interp - analytic|, max |FD' - analytic'|.
    err_val = (sig_vals_dense - sig_ref).abs().max().item()
    # Compare FD-on-knots against analytic-on-knots:
    sig_deriv_ref_knots = torch.sigmoid(t_grid) * (1 - torch.sigmoid(t_grid))
    err_drv = (sig_deriv_grid - sig_deriv_ref_knots).abs().max().item()
    print(f"Max |interp(t)  - sigmoid(t)|      = {err_val:.2e}")
    print(f"Max |FD-deriv   - analytic-deriv|  = {err_drv:.2e}")
