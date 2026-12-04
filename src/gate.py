from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .fisher import FisherProfiles, estimate_fisher_profiles, monotonic_deviation
from .statistics import (
    auc_score,
    clopper_pearson_upper,
    fit_logistic,
    normal_quantile,
    predict_logistic,
)


@dataclass
class GateDecision:
    degradation_type: str
    admitted: bool
    d_mono: float
    r_q: float
    abs_rho: float
    r_rho: float
    probe_auc_ucb: float
    type_error_ucb: float
    state_error_bound: float
    monotonicity_pass: bool
    decorrelation_pass: bool
    leakage_pass: bool
    type_error_pass: bool
    state_error_pass: bool

    def to_dict(self) -> dict:
        return asdict(self)


def _sequence_probe_table(frame: pd.DataFrame, degradation_types: list[str]) -> tuple[pd.DataFrame, np.ndarray]:
    rows: list[list[float]] = []
    labels: list[int] = []
    for _, seq in frame.groupby("sequence_id", sort=False):
        state = seq["s_hat"].to_numpy(dtype=float)
        confidence = seq["type_confidence"].to_numpy(dtype=float)
        features = [
            float(state.mean()),
            float(state.std()),
            float(np.mean(state**2)),
            float(np.mean(np.sin(2 * np.pi * state))),
            float(np.mean(np.cos(2 * np.pi * state))),
            float(confidence.mean()),
        ]
        type_values = seq["type_hat"].astype(str)
        features.extend(float((type_values == kind).mean()) for kind in degradation_types)
        rows.append(features)
        labels.append(int(seq["y"].iloc[0]))
    return pd.DataFrame(rows), np.asarray(labels, dtype=int)


def _probe_auc_ucb(
    frame: pd.DataFrame,
    degradation_types: list[str],
    alpha: float,
    seed: int,
    n_folds: int = 5,
) -> float:
    x_frame, y = _sequence_probe_table(frame, degradation_types)
    x = x_frame.to_numpy(dtype=float)
    rng = np.random.default_rng(seed)
    folds = np.full(len(y), -1, dtype=int)
    n_folds = max(2, min(int(n_folds), int(min((y == 0).sum(), (y == 1).sum()))))
    for label in (0, 1):
        indices = np.flatnonzero(y == label)
        rng.shuffle(indices)
        folds[indices] = np.arange(len(indices)) % n_folds
    probability = np.empty(len(y), dtype=float)
    for fold in range(n_folds):
        test = folds == fold
        train = ~test
        model = fit_logistic(x[train], y[train], steps=700, learning_rate=0.03, l2=0.003)
        probability[test] = predict_logistic(model, x[test])
    raw_auc = auc_score(y, probability)
    estimate = max(raw_auc, 1.0 - raw_auc)
    n_pos = max(int((y == 1).sum()), 1)
    n_neg = max(int((y == 0).sum()), 1)
    q1 = estimate / max(2.0 - estimate, 1e-9)
    q2 = 2.0 * estimate**2 / max(1.0 + estimate, 1e-9)
    variance = (
        estimate * (1.0 - estimate)
        + (n_pos - 1) * (q1 - estimate**2)
        + (n_neg - 1) * (q2 - estimate**2)
    ) / (n_pos * n_neg)
    radius = normal_quantile(1.0 - alpha) * np.sqrt(max(variance, 0.0))
    return float(min(1.0, estimate + radius))


def _within_class_correlation(frame: pd.DataFrame, n_state_bins: int) -> float:
    work = frame.copy()
    work["state_bin"] = np.minimum((work["s_true"].to_numpy() * n_state_bins).astype(int), n_state_bins - 1)
    groups = [work["y"], work["state_bin"]]
    centered_s = work["x_semantic"] - work.groupby(groups)["x_semantic"].transform("mean")
    centered_g = work["x_geometry"] - work.groupby(groups)["x_geometry"].transform("mean")
    if len(frame) < 4:
        return 1.0
    rho = float(np.corrcoef(centered_s, centered_g)[0, 1])
    return rho if np.isfinite(rho) else 1.0


def _bootstrap_r_q(
    frame: pd.DataFrame,
    base: FisherProfiles,
    degradation_types: list[str],
    gate_cfg: dict,
    alpha: float,
    seed: int,
) -> dict[str, float]:
    repetitions = int(gate_cfg["bootstrap_repetitions"])
    rng = np.random.default_rng(seed)
    base_q = {
        kind: base.table[base.table["degradation_type"] == kind]["q"].to_numpy(dtype=float)
        for kind in degradation_types
    }
    deviations = {kind: [] for kind in degradation_types}
    work = frame.copy()
    n_bins = int(gate_cfg["n_state_bins"])
    work["state_bin"] = np.minimum((work["s_true"].to_numpy() * n_bins).astype(int), n_bins - 1)
    blocks: dict[tuple[str, int], list[np.ndarray]] = {}
    for key, group in work.groupby(["degradation_type", "y"]):
        blocks[key] = [
            seq[["state_bin", "x_semantic", "x_geometry"]].to_numpy(dtype=float)
            for _, seq in group.groupby("sequence_id", sort=False)
        ]
    for _ in range(repetitions):
        for kind in degradation_types:
            sampled_by_label: dict[int, np.ndarray] = {}
            for label in (0, 1):
                candidates = blocks.get((kind, label), [])
                if not candidates:
                    deviations[kind].append(float("inf"))
                    break
                chosen = rng.integers(0, len(candidates), size=len(candidates))
                sampled_by_label[label] = np.concatenate([candidates[index] for index in chosen], axis=0)
            if len(sampled_by_label) != 2:
                continue
            q = np.full(n_bins, np.nan, dtype=float)
            for state_bin in range(n_bins):
                fisher_values = []
                for column in (1, 2):
                    authentic = sampled_by_label[0][sampled_by_label[0][:, 0] == state_bin, column]
                    nonreal = sampled_by_label[1][sampled_by_label[1][:, 0] == state_bin, column]
                    if min(len(authentic), len(nonreal)) < int(gate_cfg["min_bin_count"]):
                        fisher_values.append(np.nan)
                    else:
                        delta = abs(float(nonreal.mean() - authentic.mean()))
                        variance = 0.5 * (authentic.var(ddof=1) + nonreal.var(ddof=1))
                        fisher_values.append(delta / max(float(variance), 1e-8))
                if np.isfinite(fisher_values).all() and fisher_values[0] >= float(gate_cfg["j_min"]):
                    q[state_bin] = fisher_values[1] / fisher_values[0]
            good = np.flatnonzero(np.isfinite(q))
            q = np.ones_like(q) if len(good) == 0 else np.interp(np.arange(n_bins), good, q[good])
            deviations[kind].append(float(np.max(np.abs(q - base_q[kind]))))
    return {kind: float(np.quantile(values, 1.0 - alpha)) for kind, values in deviations.items()}


def run_structure_gate(
    calibration: pd.DataFrame,
    degradation_types: list[str],
    gate_cfg: dict,
    seed: int,
) -> tuple[FisherProfiles, dict[str, GateDecision]]:
    # Family-wise control spans every diagnostic in every degradation family.
    alpha_component = float(gate_cfg["alpha_gate"]) / (5.0 * max(len(degradation_types), 1))
    profile = estimate_fisher_profiles(
        calibration,
        degradation_types,
        int(gate_cfg["n_state_bins"]),
        int(gate_cfg["min_bin_count"]),
        float(gate_cfg["j_min"]),
    )
    r_q = _bootstrap_r_q(calibration, profile, degradation_types, gate_cfg, alpha_component, seed + 101)
    probe_auc_ucb = _probe_auc_ucb(
        calibration,
        degradation_types,
        alpha_component,
        seed + 211,
        int(gate_cfg.get("probe_folds", 5)),
    )
    decisions: dict[str, GateDecision] = {}
    for kind in degradation_types:
        typed = calibration[calibration["degradation_type"] == kind]
        q = profile.table[profile.table["degradation_type"] == kind]["q"].to_numpy(dtype=float)
        d_mono, _ = monotonic_deviation(q)
        rho = _within_class_correlation(typed, int(gate_cfg["n_state_bins"]))
        n_effective = max(4, typed["sequence_id"].nunique())
        z_radius = normal_quantile(1.0 - alpha_component) / np.sqrt(max(n_effective - 3, 1))
        z_center = np.arctanh(np.clip(rho, -0.999999, 0.999999))
        abs_rho_ucb = max(abs(np.tanh(z_center - z_radius)), abs(np.tanh(z_center + z_radius)))
        rho_radius = float(max(0.0, abs_rho_ucb - abs(rho)))
        seq_type = typed.groupby("sequence_id", sort=False).agg(
            degradation_type=("degradation_type", "first"),
            type_hat=("type_hat", lambda values: values.astype(str).mode().iloc[0]),
        )
        errors = int((seq_type["type_hat"].astype(str) != seq_type["degradation_type"].astype(str)).sum())
        type_error_ucb = clopper_pearson_upper(errors, len(seq_type), alpha_component)
        state_errors = typed.assign(_error=np.abs(typed["s_hat"] - typed["s_true"]))
        trajectory_errors = state_errors.groupby("sequence_id")["_error"].max().to_numpy(dtype=float)
        state_error_bound = float(np.quantile(trajectory_errors, float(gate_cfg["state_error_quantile"])))
        monotonicity_pass = d_mono + 2.0 * r_q[kind] <= float(gate_cfg["epsilon_q"])
        decorrelation_pass = abs(rho) + rho_radius <= float(gate_cfg["epsilon_rho"])
        leakage_pass = probe_auc_ucb - 0.5 <= float(gate_cfg["epsilon_leak"])
        type_error_pass = type_error_ucb <= float(gate_cfg["eta_type_error"])
        state_error_pass = state_error_bound <= float(gate_cfg["max_state_error"])
        admitted = monotonicity_pass and decorrelation_pass and leakage_pass and type_error_pass and state_error_pass
        decisions[kind] = GateDecision(
            degradation_type=kind,
            admitted=bool(admitted),
            d_mono=d_mono,
            r_q=r_q[kind],
            abs_rho=abs(rho),
            r_rho=rho_radius,
            probe_auc_ucb=probe_auc_ucb,
            type_error_ucb=type_error_ucb,
            state_error_bound=state_error_bound,
            monotonicity_pass=bool(monotonicity_pass),
            decorrelation_pass=bool(decorrelation_pass),
            leakage_pass=bool(leakage_pass),
            type_error_pass=bool(type_error_pass),
            state_error_pass=bool(state_error_pass),
        )
    return profile, decisions
