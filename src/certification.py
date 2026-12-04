from __future__ import annotations

import pandas as pd

from .statistics import clopper_pearson_lower, clopper_pearson_upper


def certify(
    results: pd.DataFrame,
    family_alpha: float = 0.05,
    n_constraints: int = 3,
    max_far: float = 0.01,
    min_coverage: float = 0.95,
) -> dict[str, float | bool]:
    alpha = family_alpha / n_constraints
    authentic = results[results["y"] == 0]
    nonreal = results[results["y"] == 1]
    covered_0 = authentic[authentic["covered"]]
    covered_1 = nonreal[nonreal["covered"]]
    n0, n1 = len(authentic), len(nonreal)
    m0, m1 = len(covered_0), len(covered_1)
    k = int((covered_1["decision"] == 0).sum())
    far_ucb = clopper_pearson_upper(k, m1, alpha)
    cov0_lcb = clopper_pearson_lower(m0, n0, alpha)
    cov1_lcb = clopper_pearson_lower(m1, n1, alpha)
    frr = float((covered_0["decision"] == 1).mean()) if m0 else 1.0
    return {
        "n0": n0,
        "n1": n1,
        "m0": m0,
        "m1": m1,
        "false_accepts_k": k,
        "per_constraint_alpha": alpha,
        "far_sel_ucb": far_ucb,
        "cov0_lcb": cov0_lcb,
        "cov1_lcb": cov1_lcb,
        "frr_sel": frr,
        "expected_tau": float(results["tau"].mean()),
        "max_far_target": float(max_far),
        "min_coverage_target": float(min_coverage),
        "feasible": bool(far_ucb <= max_far and cov0_lcb >= min_coverage and cov1_lcb >= min_coverage),
    }
