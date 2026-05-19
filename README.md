# `bratu/` — Bratu equation as a bifurcation testbed

Three neural-network approaches to the 2D Bratu problem,

$$-\Delta u \;=\; \lambda\, e^{u} \quad \text{on } [0,1]^2, \qquad u\big|_{\partial\Omega} = 0,$$

all built on the Maiorov–Pinkus ansatz

$$u_\theta(x,y) \;=\; \sum_{i=1}^{M} \sigma_{2,i}\!\left( \sum_{j=1}^{K} a_{ij}\, \sigma_{1,ij}(\xi_j(x,y)) \;+\; d_i \right), \qquad \xi_j(x,y) = w_{j,1}x + w_{j,2}y + b_j.$$

The Bratu problem has an analytic saddle-node bifurcation at **λ\* ≈ 6.81**:
two physical solution branches (lower and upper) coalesce at the fold. The
goal is to recover this S-curve and locate the fold purely from training,
without any closed-form solver.

---

## Three methods, three folders

| folder            | continuation parameter | σ₁ update       | σ₁ representation       | what you get                       |
|-------------------|------------------------|-----------------|-------------------------|------------------------------------|
| `adam_only/`      | norm `s = ‖u‖_rms`     | Adam (PINN res.)| grid (100 knots)        | full S-curve, fastest baseline     |
| `newton_el/`      | norm `s = ‖u‖_rms`     | Newton on EL ODE| grid (100 knots)        | full S-curve, theoretical bridge   |
| `el_ode/`         | norm or natural λ      | Adam (PINN res.)| **2 scalars `(α, β)`**  | full S-curve, **32× fewer params** |

All three share the **same loss** in norm mode — the squared PDE residual
plus a soft norm constraint:

$$\mathcal{L}(\theta, \lambda;\ s) \;=\; \underbrace{\|\Delta u_\theta + \lambda e^{u_\theta}\|^2_{L^2}}_{\text{PINN residual}} \;+\; \alpha_{\rm bc}\!\cdot\!\text{BC penalty} \;+\; \beta_{\rm norm}\,(\|u_\theta\|_{\rm rms} - s)^2.$$

λ is stored on the network as `λ = exp(ell)` so it stays positive throughout
the sweep. Sweeping `s` monotonically upward traces the lower branch, hits
the fold (where `λ` peaks), then continues onto the upper branch.

### When to use which

- **`adam_only/`** is the production baseline. Fastest wall-clock; the
  three-strategies thesis (§2.4.3) reports it as the most reliable.
- **`newton_el/`** uses the level-set Euler–Lagrange ODE for `σ_{1,ij}`
  updates instead of Adam. Companion to `adam_only/` — same loss surface,
  different optimizer for the activation grids. Slower per step
  (M·K Newton solves per outer iteration), but theoretically motivated by
  the variational structure.
- **`el_ode/`** replaces the grid-based `σ` representation with the
  2-parameter `(α, β)` midpoint-IC family. At M=K=16 this is **849
  trainable parameters** vs ~27 500 grid-based — a 32× reduction with
  no loss of bifurcation-recovery quality.

---

## Layout

```
bratu/
├── common/                Shared building blocks (no method-specific code)
│   ├── weight_init.py            Linear theta = {a, W, b, d} (BratuWeights)
│   ├── activations.py            Grid-based σ: eval, derivatives, init helpers
│   ├── forward.py                BratuNet: grid-σ forward pass
│   ├── weight_update.py          Bratu energy loss, FD grid helpers
│   ├── frechet_diagnostics.py    Discrete Fréchet operator + fold detection
│   ├── plot_u.py                 CLI: render u(x,y) from a saved checkpoint
│   ├── activations_compare.py    Cross-method σ comparison at matched λ
│   ├── compare_act_fold.py       σ comparison: lower-branch vs upper-branch
│   └── check_convergence.py      Log-parser convergence audit
│
├── adam_only/
│   └── norm_continuation.py      Main sweep (pure-Adam on PINN residual)
│
├── newton_el/
│   ├── newton_sweep.py           Main sweep (Adam + Newton-EL alternation)
│   ├── newton_loop.py            Per-λ alternating loop
│   ├── el_solve.py               Solve EL ODE for σ_{1,ij}
│   ├── solve_sigma2.py           Solve EL ODE for σ_{2,i}
│   ├── compute_A.py              Level-set quadratic coefficient A(t)
│   └── level_curves.py           Line/segment clipping inside [0,1]²
│
└── el_ode/
    ├── run.py                    Main runner (CLI)
    ├── norm_continuation.py      Continuation drivers (norm + λ modes)
    ├── forward.py                ELODENet: (α, β) IC-parameterised σ
    └── ode_integrator.py         Reference IVP integrator (not used by sweeps)
```

---

## Quick start

Each method writes its diagnostics under `<method>/results/`.

### Adam-only (recommended baseline)

```bash
python bratu/adam_only/norm_continuation.py
```

Produces a 4-panel bifurcation diagram, per-step checkpoints, and per-(λ,
branch) 3D snapshots.

### Newton-EL

```bash
python bratu/newton_el/newton_sweep.py
```

Same outputs. Slower per step because each `s`-value triggers M·K σ₁ Newton
solves on top of the Adam phase.

### EL-ODE (parametric activations, 32× lighter)

```bash
python bratu/el_ode/run.py             # full S-curve, ~10 min
python bratu/el_ode/run.py --quick     # M=K=4 smoke, ~1 min
python bratu/el_ode/run.py --mode lambda   # natural-λ instead of norm
```

Supports replotting from saved checkpoints without re-running the sweep:

```bash
python bratu/el_ode/run.py --replot --lam 4.3   # u(x,y) at λ ≈ 4.3
python bratu/el_ode/run.py --replot --all       # one PNG per step
```

---

## Cross-method analysis

After both `adam_only/` and `newton_el/` have produced their logs and
checkpoints, the scripts in `common/` compare their σ-shapes:

```bash
python bratu/common/activations_compare.py     # σ at one matched λ
python bratu/common/compare_act_fold.py        # σ on both sides of the fold
```

Both write to `bratu/common/results/`.

---

## What "fold detection" means here

Two independent signals fire at the saddle-node bifurcation:

1. **λ-peak.** Along the `s`-sweep, learned `λ` rises on the lower branch,
   peaks at the fold, then decreases on the upper branch. The peak
   localises `λ*`.
2. **Fréchet sign flip.** The discrete Fréchet operator $F'(u, \lambda) = -\Delta - \lambda e^u$
   has all-positive eigenvalues on the lower branch and gains a negative
   one past the fold. `sign(det F')` flips +1 → −1 at the same `s` as the
   λ-peak.

The two should agree to within one `s`-step on every method. Disagreement
is a red flag that the converged states aren't on a physical branch.

---

## Common pitfalls

- **Variational loss past the fold is unbounded below.** `J = ½∫|∇u|² − λ∫eᵘ`
  diverges to −∞ as `u → +∞`, so any Adam continuation that uses the
  variational loss across the fold collapses to an unphysical state. All
  three methods use the squared PDE residual instead in norm mode.
- **Cold-starting each `s`-value loses warm-start gradient information.**
  `el_ode/run.py` exposes `--n-adam-scale` to grow Adam steps with `s`,
  necessary for the upper-branch tail.
- **Fold-arm thresholds.** `newton_el/newton_sweep.py` requires the
  λ-peak detector to see at least one λ ≥ `fold_arm` before declaring a
  fold — protects against false positives at small `s`.
