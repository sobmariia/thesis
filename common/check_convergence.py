"""
Check per-step convergence of the continuation sweep from its log file.

For the Adam-only sweep (norm_continuation.py), each s-step runs up to
`n_outer_max` outer iterations and breaks early once |u_rms - s| < norm_tol.
This script reads the log and classifies each step as:

    - "early"     : outers < n_outer_max  -> broke early on norm_tol
    - "max OK"    : outers == n_outer_max, but |Δrms| < norm_tol
    - "MAX BAD"   : outers == n_outer_max AND |Δrms| ≥ norm_tol -> not converged

For the Newton-EL sweep (newton_sweep.py), n_outer is fixed at 1, so the
"outers" column does not exist.  In that case the only meaningful check is
|Δrms| < norm_tol per step.

The Adam-only and Newton-EL log formats are auto-detected by header line.

Usage:
    python check_convergence.py <path/to/sweep.log> [n_outer_max] [norm_tol]

Defaults:
    n_outer_max = 8
    norm_tol    = 0.05
"""

from __future__ import annotations

import re
import sys
from pathlib import Path


# Defaults (match the production sweeps)
N_OUTER_MAX_DEFAULT = 8
NORM_TOL_DEFAULT    = 0.05


def parse_log(path: str):
    """Auto-detect format (adam-only / newton-el) and parse step rows."""
    records  = []
    is_adam  = None    # True for adam_only (has 'outers'), False for newton_el

    with open(path) as f:
        for line in f:
            # Detect format from header line (only needed once)
            if is_adam is None:
                if "outers" in line and "eig1" in line:
                    is_adam = True
                    continue
                if "maxΔσ₁" in line and "eig1" in line:
                    is_adam = False
                    continue

            # Match data rows of either format.  Common prefix:
            #   k  s  lam  u_mid  u_rms  |Δrms|  β_end
            # then adam has int 'outers', newton has float 'maxΔσ₁'.
            base = re.match(
                r"^\s*(\d+)\s+"             # k
                r"(-?\d+\.\d+)\s+"          # s
                r"(-?\d+\.\d+)\s+"          # lam
                r"(-?\d+\.\d+)\s+"          # u_mid
                r"(-?\d+\.\d+)\s+"          # u_rms
                r"(-?\d+\.\d+)\s+"          # |Δrms|
                r"(-?\d+\.\d+)\s+"          # β_end
                r"(\S+)",                   # next column: outers OR maxΔσ₁
                line,
            )
            if not base:
                continue

            rec = {
                "k":         int(base.group(1)),
                "s":         float(base.group(2)),
                "lam":       float(base.group(3)),
                "delta_rms": float(base.group(6)),
            }

            # Parse the 8th column conditionally
            col8 = base.group(8)
            if is_adam:
                try:
                    rec["outers"] = int(col8)
                except ValueError:
                    continue
            else:
                rec["outers"] = 1   # newton_el always uses one outer
            records.append(rec)

    return records, is_adam


def analyze(records, n_outer_max: int, norm_tol: float):
    """Classify each record."""
    early    = []
    max_ok   = []
    max_bad  = []
    for r in records:
        if r["outers"] < n_outer_max:
            early.append(r)
        elif r["delta_rms"] < norm_tol:
            max_ok.append(r)
        else:
            max_bad.append(r)
    return early, max_ok, max_bad


def main():
    if len(sys.argv) < 2:
        print("Usage: python check_convergence.py <log_file> "
              "[n_outer_max] [norm_tol]")
        sys.exit(1)

    log_path    = sys.argv[1]
    n_outer_max = int(sys.argv[2])   if len(sys.argv) > 2 else N_OUTER_MAX_DEFAULT
    norm_tol    = float(sys.argv[3]) if len(sys.argv) > 3 else NORM_TOL_DEFAULT

    records, is_adam = parse_log(log_path)
    if not records:
        print(f"Could not parse any step rows from {log_path}.")
        sys.exit(1)

    label = "Adam-only" if is_adam else "Newton-EL"
    print(f"{label} sweep: {Path(log_path).name}")
    print(f"  parsed {len(records)} step rows")
    if not is_adam:
        print("  (n_outer is always 1, so the 'early' bucket is empty)")
    print(f"  n_outer_max = {n_outer_max},  norm_tol = {norm_tol}")
    print()

    early, max_ok, max_bad = analyze(records, n_outer_max, norm_tol)
    n = len(records)
    print(f"Summary:")
    print(f"  converged early (outers < max):      "
          f"{len(early):3d} / {n}  ({100*len(early)/n:.1f}%)")
    print(f"  hit max but |Δrms| < norm_tol:        "
          f"{len(max_ok):3d} / {n}  ({100*len(max_ok)/n:.1f}%)")
    print(f"  hit max AND |Δrms| ≥ norm_tol:        "
          f"{len(max_bad):3d} / {n}  ({100*len(max_bad)/n:.1f}%)  "
          f"← NOT converged")

    if max_bad:
        print()
        print("Steps that did not converge (norm constraint violated):")
        print(f"  {'k':>3}  {'s':>7}  {'λ':>9}  {'|Δrms|':>8}  {'outers':>6}")
        print("  " + "-" * 41)
        for r in max_bad:
            print(f"  {r['k']:3d}  {r['s']:7.4f}  {r['lam']:9.4f}  "
                  f"{r['delta_rms']:8.4f}  {r['outers']:6d}")
    else:
        print()
        print("All steps satisfied the norm constraint.")


if __name__ == "__main__":
    main()