"""
IVP integrator for the Euler-Lagrange ODE
==========================================

Given coefficient functions A(t), f(t) tabulated on a uniform t-grid and
midpoint initial conditions (alpha, beta), integrate

        d/dt [A(t) * sigma'(t)] = f(t)

as an initial-value problem from the midpoint x*.

Why not solve d^2sigma/dt^2 = (f - A' sigma') / A directly?
-----------------------------------------------------------
The once-integrated form

        A(t) sigma'(t) = A(x*) beta + integral_{x*}^t f(tau) dtau         (*)

is more numerically stable near zeros of A (we divide once, not iterate),
trivially vectorizes over many activations, and the entire computation is
two nested trapezoidal cumulative sums — both fully tensor operations,
so PyTorch backprops gradients of sigma w.r.t. (alpha, beta) "for free"
without needing torchdiffeq's adjoint solver.

Algorithm
---------
1. Compute  F(t_k) = A(x*) * beta + integral_{x*}^{t_k} f dτ
   via trapezoidal cumulative integral. (vectorized)
2. sigma'(t_k) = F(t_k) / A(t_k).  Where A < A_thresh the ODE is
   singular — we mask sigma' to zero there (sigma stays flat
   outside the support of A).
3. sigma(t_k) = alpha + integral_{x*}^{t_k} sigma'(tau) dtau
   via the same cumulative-integral routine.

Output (sigma, sigma') at every knot, batched over leading dims.
"""

from __future__ import annotations
import torch


def cumulative_integral(g: torch.Tensor,
                        x_star_idx: int,
                        dt: float) -> torch.Tensor:
    """
    Compute I(t_k) = integral_{x*}^{t_k} g(tau) dtau for k = 0..N_T-1
    via the trapezoidal rule.

    Parameters
    ----------
    g           : (..., N_T) tensor — values at uniform t-knots
    x_star_idx  : int — index of midpoint x* in the t-grid
    dt          : float — uniform knot spacing

    Returns
    -------
    I : (..., N_T) tensor with I(t_{x*}) = 0 by construction.
        I(t_k) is positive for k > x* (if g > 0) and negative for k < x*.

    Vectorized over all leading dimensions.
    """
    # Trapezoidal step between consecutive knots:
    # s[..., m] = 0.5 * (g[m] + g[m+1]) * dt   for m = 0..N_T-2
    s = 0.5 * (g[..., :-1] + g[..., 1:]) * dt

    # Cumulative sum, zero-padded at the start so cumsum_pad[..., k]
    # = sum_{m < k} s[..., m].  Then I(t_k) = cumsum_pad[k] - cumsum_pad[x*].
    leading_shape = g.shape[:-1]
    zeros = torch.zeros(*leading_shape, 1, dtype=g.dtype, device=g.device)
    cumsum_pad = torch.cat([zeros, torch.cumsum(s, dim=-1)], dim=-1)

    return cumsum_pad - cumsum_pad[..., x_star_idx:x_star_idx + 1]


def integrate_el_ivp(A: torch.Tensor,
                     f: torch.Tensor,
                     alpha: torch.Tensor,
                     beta: torch.Tensor,
                     x_star_idx: int,
                     dt: float,
                     A_thresh: float = 1e-6):
    """
    Solve (A * sigma')' = f as an IVP from midpoint ICs.

    Parameters
    ----------
    A           : (..., N_T) — coefficient on the t-grid (>= 0 expected)
    f           : (..., N_T) — forcing on the t-grid
    alpha       : (...,)     — sigma(x*) IC value     (learnable scalar(s))
    beta        : (...,)     — sigma'(x*) IC slope    (learnable scalar(s))
    x_star_idx  : int        — index of x* in t-grid
    dt          : float      — knot spacing
    A_thresh    : float      — below this A is treated as "outside support";
                               sigma' is zeroed there to keep sigma stable.

    Returns
    -------
    sigma       : (..., N_T) — integrated activation on the t-grid
    sigma_prime : (..., N_T) — first derivative on the t-grid

    Both tensors carry gradients with respect to (alpha, beta) (and through A
    and f if they were built with gradients, though in our pipeline they are
    detached).
    """
    # ---- Step 1: F(t) = A(x*) * beta + ∫_{x*}^t f dτ -----------------
    A_at_star = A[..., x_star_idx:x_star_idx + 1]                  # (..., 1)
    F = A_at_star * beta.unsqueeze(-1) + cumulative_integral(f, x_star_idx, dt)

    # ---- Step 2: sigma'(t) = F(t) / A(t), masked outside support -----
    A_safe = torch.clamp(A, min=A_thresh)
    A_mask = (A >= A_thresh).to(A.dtype)
    sigma_prime = (F / A_safe) * A_mask

    # ---- Step 3: sigma(t) = alpha + ∫_{x*}^t sigma' dτ ----------------
    sigma = alpha.unsqueeze(-1) + cumulative_integral(sigma_prime, x_star_idx, dt)

    return sigma, sigma_prime


# --------------------------------------------------------------------------
# Smoke test:  integrate (sigma')' = f = -(pi/T)^2 sin(pi t / T) from x*=0,
# with alpha=0, beta=pi/T.  Exact solution: sigma(t) = sin(pi t / T).
# --------------------------------------------------------------------------

if __name__ == "__main__":
    import numpy as np

    N_T = 101
    T = 5.0
    t_grid = torch.linspace(-T, T, N_T, dtype=torch.float64)
    dt = float(t_grid[1] - t_grid[0])
    x_star_idx = N_T // 2                                   # t_grid[50] = 0

    # ODE:  sigma'' = -(pi/T)^2 sin(pi t / T)
    # Cast as (A sigma')' = f with A ≡ 1, f = -(pi/T)^2 sin(pi t / T).
    A = torch.ones(N_T, dtype=torch.float64)
    f = -(torch.pi / T) ** 2 * torch.sin(torch.pi * t_grid / T)

    alpha = torch.tensor(0.0, dtype=torch.float64)
    beta  = torch.tensor(torch.pi / T, dtype=torch.float64)

    sigma, sigma_prime = integrate_el_ivp(A, f, alpha, beta, x_star_idx, dt)

    sigma_exact = torch.sin(torch.pi * t_grid / T)
    err_sigma   = (sigma - sigma_exact).abs().max().item()
    err_prime   = (sigma_prime - (torch.pi / T) * torch.cos(torch.pi * t_grid / T)).abs().max().item()
    print(f"IVP integration smoke test:")
    print(f"  max |sigma_num - sin(pi t / T)|      = {err_sigma:.4e}")
    print(f"  max |sigma'_num - (pi/T) cos(pi t/T)| = {err_prime:.4e}")
    print(f"  sigma at boundaries: t=-T -> {sigma[0].item():+.6f} "
          f"(exact {sigma_exact[0].item():+.6f})")
    print(f"                      t=+T -> {sigma[-1].item():+.6f} "
          f"(exact {sigma_exact[-1].item():+.6f})")

    # Verify autograd: gradient of sigma[end] w.r.t. (alpha, beta)
    alpha_g = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    beta_g  = torch.tensor(torch.pi / T, dtype=torch.float64, requires_grad=True)
    sigma_g, _ = integrate_el_ivp(A, f, alpha_g, beta_g, x_star_idx, dt)
    loss = sigma_g[-1] ** 2
    loss.backward()
    print(f"\nAutograd check:")
    print(f"  d sigma(t=T)^2 / d alpha = {alpha_g.grad.item():+.6f}   (expected 2*sin(pi) = 0)")
    print(f"  d sigma(t=T)^2 / d beta  = {beta_g.grad.item():+.6f}")

    # Batched test: integrate 5 ODEs in parallel
    A_batch = torch.ones(5, N_T, dtype=torch.float64)
    f_batch = f.unsqueeze(0).expand(5, N_T).contiguous()
    alpha_batch = torch.zeros(5, dtype=torch.float64)
    beta_batch  = torch.full((5,), float(torch.pi / T), dtype=torch.float64)
    sigma_batch, _ = integrate_el_ivp(A_batch, f_batch, alpha_batch, beta_batch,
                                       x_star_idx, dt)
    err_batch = (sigma_batch - sigma_exact.unsqueeze(0)).abs().max().item()
    print(f"\nBatched (5 parallel ODEs) max err: {err_batch:.4e}  (same as single)")
    # Trapezoidal cumulative integration has O(dt^2) error; with N_T=101 on
    # [-5, 5] (dt=0.1) and two nested integrations we expect ~1e-3 — that is
    # the smoke threshold.  For higher accuracy use a denser t-grid.
    print("PASS." if err_sigma < 5e-3 and err_batch < 5e-3 else "FAIL.")