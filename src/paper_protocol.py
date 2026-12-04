"""Protocol-aligned controlled experiment for the English manuscript.

This module implements the disclosed statistical policy, but it deliberately
uses simulated branch scores.  Its outputs are mechanism checks, not FF++ or
Jetson measurements and must not be presented as paper results.
"""
from __future__ import annotations

from dataclasses import dataclass
from copy import deepcopy
from time import perf_counter_ns

import numpy as np
import pandas as pd

from .certification import certify
from .statistics import fit_logistic


NOMINAL_DEGRADATIONS = ("H.264", "Gaussian blur", "Combined")
MODES = (
    "full", "no_admission", "no_consensus", "dynamic_soft",
    "fixed_monotone", "hard_score", "forced_global",
)


@dataclass(frozen=True)
class Trajectories:
    split: str
    sequence_id: np.ndarray
    source_id: np.ndarray
    y: np.ndarray
    state: np.ndarray
    degradation: np.ndarray
    probabilities: np.ndarray
    qp: np.ndarray
    blur_sigma: np.ndarray
    semantic: np.ndarray
    geometric: np.ndarray

    @property
    def n(self) -> int:
        return len(self.y)

    @property
    def frames(self) -> int:
        return self.state.shape[1]


@dataclass(frozen=True)
class AdmissionResult:
    table: pd.DataFrame
    weights: np.ndarray
    admitted: np.ndarray


@dataclass(frozen=True)
class FrozenPolicy:
    admission: AdmissionResult
    conformal_quantile: float
    evidence_weights: np.ndarray
    evidence_mean: np.ndarray
    evidence_scale: np.ndarray


def _true_weight_map(n_states: int) -> np.ndarray:
    state = np.arange(n_states)[:, None]
    degradation = np.arange(3)[None, :]
    weights = 0.28 + 0.055 * state + 0.07 * degradation
    weights = np.clip(weights, 0.18, 0.82)
    weights[0, 0] = 0.03
    weights[2, 1] = 0.96
    weights[5, 2] = 0.04
    weights[7, 0] = 0.97
    return weights


def generate_split(name: str, n: int, frames: int, n_states: int, seed: int) -> Trajectories:
    rng = np.random.default_rng(seed)
    y = np.arange(n, dtype=int) % 2
    rng.shuffle(y)
    states = rng.integers(0, n_states, size=(n, frames))
    if name == "ood":
        degradation = np.full((n, frames), 3, dtype=int)
    else:
        initial = rng.integers(0, 3, size=n)
        degradation = np.repeat(initial[:, None], frames, axis=1)
        switches = rng.random((n, frames)) < 0.08
        alternatives = rng.integers(0, 3, size=(n, frames))
        degradation = np.where(switches, alternatives, degradation)
    qp = np.where(np.isin(degradation, [0, 2]), rng.choice([23, 28, 32, 37, 42], size=(n, frames)), 23)
    blur_sigma = np.where(np.isin(degradation, [1, 2]), rng.choice([0.5, 1.0, 1.5, 2.0, 2.5], size=(n, frames)), 0.5)

    probabilities = np.empty((n, frames, 3), dtype=float)
    if name == "ood":
        raw = rng.gamma(7.0, 1.0, size=(n, frames, 3))
        probabilities[:] = raw / raw.sum(axis=2, keepdims=True)
    else:
        # Moderate ambiguity makes the conformal candidate set nontrivial and
        # exposes the consensus-tolerance trade-off in controlled tests.
        confidence = np.clip(rng.beta(10.0, 5.0, size=(n, frames)), 0.28, 0.97)
        other = rng.random((n, frames, 2))
        other /= other.sum(axis=2, keepdims=True)
        for i in range(n):
            for t in range(frames):
                d = degradation[i, t]
                probabilities[i, t, d] = confidence[i, t]
                probabilities[i, t, [j for j in range(3) if j != d]] = (1.0 - confidence[i, t]) * other[i, t]

    weights = _true_weight_map(n_states)
    nominal_d = np.minimum(degradation, 2)
    optimal = weights[states, nominal_d]
    total_separation = 4.5 - 0.10 * states + 0.15 * nominal_d
    semantic_delta = total_separation * (1.0 - optimal)
    geometric_delta = total_separation * optimal
    # One cell has reversed geometric direction; two boundary cells collapse
    # naturally through their optimal weights.
    geometric_delta[(states == 6) & (nominal_d == 1)] *= -0.55
    sign = (2 * y - 1)[:, None]
    shared = rng.normal(0.0, 0.25, size=(n, frames))
    compression_severity = np.where(np.isin(nominal_d, [0, 2]), (qp - 23.0) / 19.0, 0.0)
    blur_severity = np.where(np.isin(nominal_d, [1, 2]), (blur_sigma - 0.5) / 2.0, 0.0)
    physical_severity = np.maximum(compression_severity, blur_severity)
    geometric_factor = 1.0 - 0.22 * physical_severity
    geometric_noise = np.sqrt(1.0 + 0.47 * physical_severity)
    semantic = sign * semantic_delta / 2 + shared + rng.normal(0.0, 0.90, size=(n, frames))
    geometric = sign * geometric_delta * geometric_factor / 2 + shared + rng.normal(0.0, 0.90, size=(n, frames)) * geometric_noise
    if name == "ood":
        semantic = rng.normal(0.0, 1.15, size=(n, frames)) + 0.15 * sign
        geometric = rng.normal(0.0, 1.25, size=(n, frames)) + 0.10 * sign

    if name == "certification":
        source_id = np.array([f"cert-source-{i:03d}" for i in rng.integers(0, 150, size=n)])
    else:
        source_count = {
            "train": 500, "admission": 100, "conformal": 200,
            "threshold": 50, "ood": 500, "cert2": 150,
        }[name]
        source_id = np.array([f"{name}-source-{i % source_count:04d}" for i in range(n)])
        rng.shuffle(source_id)
    sequence_id = np.array([f"{name}-{i:06d}" for i in range(n)])
    return Trajectories(name, sequence_id, source_id, y, states, degradation, probabilities, qp, blur_sigma, semantic, geometric)


def generate_all(config: dict) -> dict[str, Trajectories]:
    data = config["data"]
    if data["mode"] == "csv":
        return load_all_csv(data["csv_path"], int(data["frames_per_trajectory"]))
    if data["mode"] != "synthetic_preview":
        raise ValueError("data.mode must be synthetic_preview or csv")
    seed = int(config["experiments"]["seed"])
    frames, states = int(data["frames_per_trajectory"]), int(data["n_states"])
    sizes = {
        "train": int(data["n_train"]), "admission": int(data["n_admission"]),
        "conformal": int(data["n_conformal"]), "threshold": int(data["n_threshold"]),
        "certification": int(data["n_certification"]), "ood": int(data["n_ood"]),
        "cert2": int(data.get("n_cert2", data["n_threshold"])),
    }
    return {name: generate_split(name, n, frames, states, seed + 1009 * i) for i, (name, n) in enumerate(sizes.items())}


def load_all_csv(path: str, frames: int) -> dict[str, Trajectories]:
    """Load frozen real-data scores without training or future-frame leakage."""
    frame = pd.read_csv(path)
    required = {
        "sequence_id", "source_id", "split", "frame_idx", "y", "state", "degradation",
        "p_deg_0", "p_deg_1", "p_deg_2", "qp", "blur_sigma", "s_semantic", "s_geometry",
    }
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"missing paper-protocol columns: {sorted(missing)}")
    if frame.duplicated(["sequence_id", "frame_idx"]).any():
        raise ValueError("duplicate (sequence_id, frame_idx) rows")
    for column in ("source_id", "split", "y"):
        if (frame.groupby("sequence_id")[column].nunique(dropna=False) > 1).any():
            raise ValueError(f"{column} must be constant within a trajectory")
    if (frame.groupby("source_id")["split"].nunique() > 1).any():
        raise ValueError("source IDs must be disjoint across splits")
    expected = {"train", "admission", "conformal", "threshold", "certification", "ood"}
    available = set(frame.split.unique())
    if not expected.issubset(available) or available - expected - {"cert2"}:
        raise ValueError(f"CSV splits must contain {sorted(expected)} and may additionally contain cert2")
    result = {}
    for split in sorted(available):
        work = frame.loc[frame.split.eq(split)].sort_values(["sequence_id", "frame_idx"])
        counts = work.groupby("sequence_id").size()
        if not counts.eq(frames).all():
            raise ValueError(f"every {split} trajectory must have exactly {frames} causal prefixes")
        ids = counts.index.to_numpy()
        first = work.groupby("sequence_id", sort=True).first().loc[ids]
        shape = (len(ids), frames)
        probabilities = work[["p_deg_0", "p_deg_1", "p_deg_2"]].to_numpy(float).reshape(*shape, 3)
        if not np.allclose(probabilities.sum(axis=2), 1.0, atol=1e-5) or (probabilities < 0).any():
            raise ValueError("degradation probabilities must be nonnegative and sum to one")
        result[split] = Trajectories(
            split, ids, first.source_id.to_numpy(), first.y.to_numpy(int),
            work.state.to_numpy(int).reshape(shape), work.degradation.to_numpy(int).reshape(shape),
            probabilities, work.qp.to_numpy(int).reshape(shape), work.blur_sigma.to_numpy(float).reshape(shape),
            work.s_semantic.to_numpy(float).reshape(shape), work.s_geometry.to_numpy(float).reshape(shape),
        )
    return result


def fit_standardizer(train: Trajectories) -> tuple[np.ndarray, np.ndarray]:
    scores = np.column_stack([train.semantic.ravel(), train.geometric.ravel()])
    return scores.mean(axis=0), np.maximum(scores.std(axis=0), 1e-8)


def standardize(data: Trajectories, location: np.ndarray, scale: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return (data.semantic - location[0]) / scale[0], (data.geometric - location[1]) / scale[1]


def _fisher_optimum(semantic: np.ndarray, geometric: np.ndarray, y: np.ndarray, grid: np.ndarray) -> tuple[float, float, float]:
    x = np.column_stack([semantic, geometric])
    x0, x1 = x[y == 0], x[y == 1]
    if min(len(x0), len(x1)) < 2:
        return np.nan, np.nan, np.nan
    delta = x1.mean(axis=0) - x0.mean(axis=0)
    covariance = np.cov(x0, rowvar=False) + np.cov(x1, rowvar=False)
    a = np.column_stack([1.0 - grid, grid])
    denominator = np.einsum("ij,jk,ik->i", a, covariance, a)
    values = (a @ delta) ** 2 / np.maximum(denominator, 1e-12)
    winner = int(np.flatnonzero(values == values.max())[0])
    direction = float(a[winner] @ delta)
    return float(grid[winner]), direction, float(np.linalg.eigvalsh(covariance).min())


def fit_admission(data: Trajectories, semantic: np.ndarray, geometric: np.ndarray, config: dict) -> AdmissionResult:
    cfg = config["admission"]
    n_states, n_degradations = int(config["data"]["n_states"]), 3
    grid = np.linspace(0.0, 1.0, int(cfg["weight_grid_size"]))
    repetitions, rng = int(cfg["bootstrap_repetitions"]), np.random.default_rng(int(config["experiments"]["seed"]) + 77)
    rows, weights, admitted = [], np.full((n_states, n_degradations), 0.5), np.zeros((n_states, n_degradations), dtype=bool)
    corrected_tail = float(cfg["alpha"]) / (2.0 * n_states * n_degradations)
    for state in range(n_states):
        for degradation in range(n_degradations):
            mask = (data.state == state) & (data.degradation == degradation)
            trajectory_index, frame_index = np.nonzero(mask)
            source = data.source_id[trajectory_index]
            sequence = data.sequence_id[trajectory_index]
            labels = data.y[trajectory_index]
            sem, geo = semantic[trajectory_index, frame_index], geometric[trajectory_index, frame_index]
            clusters = np.unique(source)
            optimum, direction, min_eigenvalue = _fisher_optimum(sem, geo, labels, grid)
            boot = []
            if len(clusters) >= int(cfg["min_source_clusters"]):
                cluster_rows = {cluster: np.flatnonzero(source == cluster) for cluster in clusters}
                for _ in range(repetitions):
                    sampled = rng.choice(clusters, len(clusters), replace=True)
                    indices = np.concatenate([cluster_rows[item] for item in sampled])
                    value, _, _ = _fisher_optimum(sem[indices], geo[indices], labels[indices], grid)
                    if np.isfinite(value):
                        boot.append(value)
            low, high = (np.quantile(boot, [corrected_tail, 1.0 - corrected_tail]) if boot else (0.0, 1.0))
            median = float(np.median(boot)) if boot else (float(optimum) if np.isfinite(optimum) else 0.5)
            passes = bool(
                len(clusters) >= int(cfg["min_source_clusters"])
                and min_eigenvalue > float(cfg["min_eigenvalue"])
                and low >= float(cfg["gamma"]) and high <= 1.0 - float(cfg["gamma"])
                and direction > 0.0
            )
            weights[state, degradation], admitted[state, degradation] = median, passes
            rows.append({
                "state": state, "degradation": NOMINAL_DEGRADATIONS[degradation],
                "n_source_clusters": len(clusters), "w_hat": optimum, "w_median": median,
                "n0_trajectories": len(np.unique(sequence[labels == 0])),
                "n1_trajectories": len(np.unique(sequence[labels == 1])),
                "n0_source_clusters": len(np.unique(source[labels == 0])),
                "n1_source_clusters": len(np.unique(source[labels == 1])),
                "ci_low": float(low), "ci_high": float(high), "direction": direction,
                "min_eigenvalue": min_eigenvalue, "admitted": passes,
            })
    return AdmissionResult(pd.DataFrame(rows), weights, admitted)


def conformal_quantile(data: Trajectories, alpha: float) -> float:
    true_probability = np.take_along_axis(data.probabilities, data.degradation[..., None], axis=2)[..., 0]
    scores = (1.0 - true_probability).max(axis=1)
    rank = int(np.ceil((len(scores) + 1) * (1.0 - alpha)))
    return float(np.inf if rank > len(scores) else np.sort(scores)[rank - 1])


def _candidate_policy(data: Trajectories, admission: AdmissionResult, quantile: float, tolerance: float, mode: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidates = (1.0 - data.probabilities) <= quantile
    states = data.state
    cell_weights = admission.weights[states]
    cell_admitted = admission.admitted[states]
    top = data.probabilities.argmax(axis=2)
    if mode == "full":
        count = candidates.sum(axis=2)
        minimum = np.min(np.where(candidates, cell_weights, np.inf), axis=2)
        maximum = np.max(np.where(candidates, cell_weights, -np.inf), axis=2)
        all_admitted = np.all(np.where(candidates, cell_admitted, True), axis=2)
        gate = (count > 0) & all_admitted & ((maximum - minimum) <= tolerance)
        ordered = np.sort(np.where(candidates, cell_weights, np.inf), axis=2)
        weight = np.where(count == 0, 0.5, np.where(count == 1, ordered[..., 0], np.where(count == 2, 0.5 * (ordered[..., 0] + ordered[..., 1]), ordered[..., 1])))
    elif mode == "no_admission":
        count = candidates.sum(axis=2)
        minimum = np.min(np.where(candidates, cell_weights, np.inf), axis=2)
        maximum = np.max(np.where(candidates, cell_weights, -np.inf), axis=2)
        gate = (count > 0) & ((maximum - minimum) <= tolerance)
        ordered = np.sort(np.where(candidates, cell_weights, np.inf), axis=2)
        weight = np.where(count == 0, 0.5, np.where(count == 1, ordered[..., 0], np.where(count == 2, 0.5 * (ordered[..., 0] + ordered[..., 1]), ordered[..., 1])))
    elif mode == "no_consensus":
        weight = np.take_along_axis(cell_weights, top[..., None], axis=2)[..., 0]
        gate = np.take_along_axis(cell_admitted, top[..., None], axis=2)[..., 0]
    elif mode == "dynamic_soft":
        weight = (data.probabilities * cell_weights).sum(axis=2)
        gate = np.ones_like(weight, dtype=bool)
    elif mode == "fixed_monotone" or mode == "forced_global":
        weight = np.full(states.shape, 0.5)
        gate = np.ones(states.shape, dtype=bool)
    elif mode == "hard_score":
        weight = np.take_along_axis(cell_weights, top[..., None], axis=2)[..., 0]
        gate = (data.probabilities.max(axis=2) >= 0.90) & np.take_along_axis(cell_admitted, top[..., None], axis=2)[..., 0]
    else:
        raise ValueError(mode)
    weight = np.nan_to_num(weight, nan=0.5)
    return weight, gate, candidates.sum(axis=2)


def _evidence_features(fused: np.ndarray, state: np.ndarray, n_states: int) -> np.ndarray:
    one_hot = np.eye(n_states, dtype=float)[state.ravel()]
    return np.column_stack([fused.ravel(), one_hot])


def fit_policy(datasets: dict[str, Trajectories], config: dict) -> tuple[FrozenPolicy, tuple[np.ndarray, np.ndarray]]:
    location, scale = fit_standardizer(datasets["train"])
    adm_sem, adm_geo = standardize(datasets["admission"], location, scale)
    admission = fit_admission(datasets["admission"], adm_sem, adm_geo, config)
    quantile = conformal_quantile(datasets["conformal"], float(config["conformal"]["alpha"]))
    train = datasets["train"]
    sem, geo = standardize(train, location, scale)
    fused = 0.5 * sem + 0.5 * geo
    model = fit_logistic(_evidence_features(fused, train.state, int(config["data"]["n_states"])), np.repeat(train.y, train.frames), steps=500)
    return FrozenPolicy(admission, quantile, *model), (location, scale)


def evaluate(data: Trajectories, policy: FrozenPolicy, standardizer: tuple[np.ndarray, np.ndarray], config: dict, mode: str, *, tolerance: float | None = None, gamma: float | None = None) -> tuple[pd.DataFrame, dict]:
    sem, geo = standardize(data, *standardizer)
    admission = policy.admission
    if gamma is not None:
        table = admission.table
        flags = (table.ci_low.to_numpy() >= gamma) & (table.ci_high.to_numpy() <= 1.0 - gamma) & (table.direction.to_numpy() > 0) & (table.min_eigenvalue.to_numpy() > float(config["admission"]["min_eigenvalue"]))
        admission = AdmissionResult(table, admission.weights, flags.reshape(admission.admitted.shape))
    weight, gate, candidate_size = _candidate_policy(data, admission, policy.conformal_quantile, float(tolerance if tolerance is not None else config["conformal"]["consensus_tolerance"]), mode)
    fused = (1.0 - weight) * sem + weight * geo
    features = _evidence_features(fused, data.state, int(config["data"]["n_states"]))
    z = (features - policy.evidence_mean) / policy.evidence_scale
    logits = np.column_stack([np.ones(len(z)), z]) @ policy.evidence_weights
    evidence = logits.reshape(data.n, data.frames) * gate
    cumulative = np.cumsum(evidence, axis=1)
    lower, upper = float(config["sequential"]["lower_threshold"]), float(config["sequential"]["upper_threshold"])
    crossed = (cumulative <= lower) | (cumulative >= upper)
    any_cross = crossed.any(axis=1)
    first = np.where(any_cross, crossed.argmax(axis=1), data.frames - 1)
    final = cumulative[np.arange(data.n), first]
    decision = np.where(any_cross, (final >= upper).astype(int), -1)
    if mode == "forced_global":
        decision = np.where(any_cross, decision, (cumulative[:, -1] >= 0).astype(int))
    covered = decision >= 0
    result = pd.DataFrame({
        "sequence_id": data.sequence_id, "source_id": data.source_id, "y": data.y,
        "decision": decision, "covered": covered, "tau": first + 1,
        "stopping_evidence": final, "horizon_evidence": cumulative[:, -1],
        "gate_activation": gate.mean(axis=1), "candidate_set_size": candidate_size.mean(axis=1),
    })
    cert = certify(result, family_alpha=float(config["certification"]["family_alpha"]), n_constraints=int(config["certification"]["n_constraints"]), max_far=float(config["certification"]["max_far"]), min_coverage=float(config["certification"]["min_coverage"]))
    cert.update({
        "mode": mode, "coverage": float(covered.mean()),
        "gate_activation": float(gate.mean()), "mean_candidate_set_size": float(candidate_size.mean()),
        "average_decision_latency_ms_at_30fps": float((first + 1).mean() * 1000.0 / 30.0),
    })
    return result, cert


def benchmark_policy(data: Trajectories, policy: FrozenPolicy, standardizer: tuple[np.ndarray, np.ndarray], config: dict) -> dict:
    repetitions = int(config["experiments"]["latency_repetitions"])
    samples = []
    for _ in range(repetitions):
        start = perf_counter_ns()
        evaluate(data, policy, standardizer, config, "full")
        samples.append((perf_counter_ns() - start) / (data.n * data.frames * 1e6))
    return {
        "device": "current CPU", "scope": "fusion/gating/statistics only; excludes video decode and backbones",
        "mean_ms_per_frame": float(np.mean(samples)), "p99_ms_per_frame": float(np.quantile(samples, 0.99)),
        "repetitions": repetitions,
    }


def qp_mechanism(data: Trajectories, standardizer: tuple[np.ndarray, np.ndarray]) -> pd.DataFrame:
    """Compare controlled H.264 QP=23 and QP=42 branch statistics."""
    semantic, geometric = standardize(data, *standardizer)
    rows = []
    for qp in (23, 42):
        mask = (data.degradation == 0) & (data.qp == qp)
        trajectory, frame = np.nonzero(mask)
        y = data.y[trajectory]
        sem, geo = semantic[trajectory, frame], geometric[trajectory, frame]
        geo_var = 0.5 * (geo[y == 0].var(ddof=1) + geo[y == 1].var(ddof=1))
        geo_sep = geo[y == 1].mean() - geo[y == 0].mean()
        fused = 0.5 * (sem + geo)
        fused_var = 0.5 * (fused[y == 0].var(ddof=1) + fused[y == 1].var(ddof=1))
        fisher = (fused[y == 1].mean() - fused[y == 0].mean()) ** 2 / max(fused_var, 1e-12)
        rows.append({"qp": qp, "n_frames": len(y), "geometric_within_class_variance": geo_var, "geometric_mean_separation": geo_sep, "fisher_w_0_5": fisher})
    result = pd.DataFrame(rows)
    base, high = result.iloc[0], result.iloc[1]
    result.attrs["relative_change_qp42_vs_qp23"] = {
        "geometric_within_class_variance_pct": 100.0 * (high.geometric_within_class_variance / base.geometric_within_class_variance - 1.0),
        "geometric_mean_separation_pct": 100.0 * (high.geometric_mean_separation / base.geometric_mean_separation - 1.0),
        "fisher_w_0_5_pct": 100.0 * (high.fisher_w_0_5 / base.fisher_w_0_5 - 1.0),
    }
    return result


def risk_coverage_sweep(
    data: Trajectories,
    policy: FrozenPolicy,
    standardizer: tuple[np.ndarray, np.ndarray],
    config: dict,
    modes: tuple[str, ...] = ("full", "dynamic_soft", "fixed_monotone", "hard_score"),
) -> pd.DataFrame:
    """Sweep only prespecified stopping-boundary scales on D_thr."""
    rows = []
    for scale in np.unique(np.r_[np.geomspace(0.20, 4.0, 35), 1.0]):
        tuned = deepcopy(config)
        tuned["sequential"]["lower_threshold"] = float(config["sequential"]["lower_threshold"]) * float(scale)
        tuned["sequential"]["upper_threshold"] = float(config["sequential"]["upper_threshold"]) * float(scale)
        for mode in modes:
            _, summary = evaluate(data, policy, standardizer, tuned, mode)
            rows.append({
                "mode": mode, "threshold_scale": float(scale),
                "cov0": summary["m0"] / max(summary["n0"], 1),
                "cov1": summary["m1"] / max(summary["n1"], 1),
                "min_coverage": min(summary["m0"] / max(summary["n0"], 1), summary["m1"] / max(summary["n1"], 1)),
                "frr_sel": summary["frr_sel"],
                "far_sel": summary["false_accepts_k"] / max(summary["m1"], 1),
                "expected_tau": summary["expected_tau"],
            })
    return pd.DataFrame(rows)


def trajectory_trace(
    data: Trajectories,
    policy: FrozenPolicy,
    standardizer: tuple[np.ndarray, np.ndarray],
    config: dict,
) -> pd.DataFrame:
    """Return one deterministic D_thr trajectory with informative gate changes."""
    semantic, geometric = standardize(data, *standardizer)
    weight, gate, candidate_size = _candidate_policy(
        data, policy.admission, policy.conformal_quantile,
        float(config["conformal"]["consensus_tolerance"]), "full",
    )
    fused = (1.0 - weight) * semantic + weight * geometric
    features = _evidence_features(fused, data.state, int(config["data"]["n_states"]))
    z = (features - policy.evidence_mean) / policy.evidence_scale
    logits = (np.column_stack([np.ones(len(z)), z]) @ policy.evidence_weights).reshape(data.n, data.frames)
    evidence = logits * gate
    cumulative = np.cumsum(evidence, axis=1)
    changes = np.sum(gate[:, 1:] != gate[:, :-1], axis=1)
    degradation_changes = np.sum(data.degradation[:, 1:] != data.degradation[:, :-1], axis=1)
    lower, upper = float(config["sequential"]["lower_threshold"]), float(config["sequential"]["upper_threshold"])
    crossed = (cumulative <= lower) | (cumulative >= upper)
    tau = np.where(crossed.any(axis=1), crossed.argmax(axis=1), data.frames - 1)
    index = int(np.argmax(3 * degradation_changes + changes + np.minimum(tau, data.frames // 2)))
    stopped_evidence = evidence[index].copy()
    stopped_evidence[tau[index] + 1:] = 0.0
    stopped_cumulative = np.cumsum(stopped_evidence)
    return pd.DataFrame({
        "sequence_id": data.sequence_id[index], "frame_idx": np.arange(data.frames),
        "degradation": data.degradation[index], "qp": data.qp[index],
        "semantic_score": semantic[index], "geometric_score": geometric[index],
        "candidate_weight": weight[index], "candidate_set_size": candidate_size[index],
        "gate": gate[index].astype(int), "local_evidence": stopped_evidence,
        "cumulative_evidence": stopped_cumulative, "stopping_time": int(tau[index]),
        "boundary_crossed": bool(crossed[index].any()),
        "lower_threshold": lower, "upper_threshold": upper,
    })


def severity_admission_analysis(
    data: Trajectories,
    standardizer: tuple[np.ndarray, np.ndarray],
    config: dict,
    bootstrap_repetitions: int = 300,
) -> pd.DataFrame:
    """Estimate pooled severity-wise optima with context-stratified intervals.

    At each severity, the point estimand is the pooled Fisher optimum.  Each
    bootstrap replicate resamples source clusters separately inside every
    context-by-severity stratum, preserving context composition and preventing
    resampling-induced Simpson reversals.
    """
    semantic, geometric = standardize(data, *standardizer)
    grid = np.linspace(0.0, 1.0, int(config["admission"]["weight_grid_size"]))
    rng = np.random.default_rng(int(config["experiments"]["seed"]) + 991)
    rows = []
    specifications = [
        (0, "H.264 compression", "QP", np.array([23, 28, 32, 37, 42], dtype=float), data.qp.astype(float)),
        (1, "Gaussian blur", "sigma", np.array([0.5, 1.0, 1.5, 2.0, 2.5]), data.blur_sigma),
    ]
    for degradation, name, parameter, levels, observed in specifications:
        for severity_index, level in enumerate(levels):
            mask = (data.degradation == degradation) & np.isclose(observed, level)
            trajectory, frame = np.nonzero(mask)
            source, y = data.source_id[trajectory], data.y[trajectory]
            context = data.state[trajectory, frame]
            sem, geo = semantic[trajectory, frame], geometric[trajectory, frame]
            optimum, direction, eigenvalue = _fisher_optimum(sem, geo, y, grid)
            clusters = np.unique(source)
            strata = []
            for context_value in np.unique(context):
                stratum_rows = np.flatnonzero(context == context_value)
                stratum_sources = np.unique(source[stratum_rows])
                grouped = {
                    cluster: stratum_rows[source[stratum_rows] == cluster]
                    for cluster in stratum_sources
                }
                strata.append((stratum_sources, grouped))
            def fisher_at_sample(
                sem_values: np.ndarray,
                geo_values: np.ndarray,
                labels: np.ndarray,
                weight: float,
            ) -> float:
                x = np.column_stack([sem_values, geo_values])
                x0, x1 = x[labels == 0], x[labels == 1]
                delta = x1.mean(axis=0) - x0.mean(axis=0)
                covariance = np.cov(x0, rowvar=False) + np.cov(x1, rowvar=False)
                a = np.array([1.0 - weight, weight])
                return float((a @ delta) ** 2 / max(a @ covariance @ a, 1e-12))

            boot = []
            loss_boot = []
            for _ in range(bootstrap_repetitions):
                sampled_strata = []
                for stratum_sources, grouped in strata:
                    sampled = rng.choice(stratum_sources, len(stratum_sources), replace=True)
                    sampled_strata.append(np.concatenate([grouped[item] for item in sampled]))
                index = np.concatenate(sampled_strata)
                value, _, _ = _fisher_optimum(sem[index], geo[index], y[index], grid)
                if np.isfinite(value):
                    boot.append(value)
                    fisher_optimum_boot = fisher_at_sample(
                        sem[index], geo[index], y[index], float(value)
                    )
                    fisher_fixed_boot = fisher_at_sample(
                        sem[index], geo[index], y[index], 0.5
                    )
                    loss_boot.append(
                        100.0
                        * (fisher_optimum_boot - fisher_fixed_boot)
                        / max(fisher_optimum_boot, 1e-12)
                    )
            ci_low, ci_high = np.quantile(boot, [0.025, 0.975])
            loss_ci_low, loss_ci_high = np.quantile(loss_boot, [0.025, 0.975])
            x = np.column_stack([sem, geo]); x0, x1 = x[y == 0], x[y == 1]
            delta = x1.mean(axis=0) - x0.mean(axis=0)
            covariance = np.cov(x0, rowvar=False) + np.cov(x1, rowvar=False)
            def fisher_at(weight: float) -> float:
                a = np.array([1.0 - weight, weight])
                return float((a @ delta) ** 2 / max(a @ covariance @ a, 1e-12))

            fisher_semantic = fisher_at(0.0)
            fisher_geometry = fisher_at(1.0)
            fisher_best_single = max(fisher_semantic, fisher_geometry)
            fisher_fusion = fisher_at(float(optimum))
            fisher_gap = fisher_fusion - fisher_best_single
            fisher_half = fisher_at(0.5)
            fisher_loss_pct = 100.0 * (fisher_fusion - fisher_half) / max(fisher_fusion, 1e-12)
            rows.append({
                "degradation": name, "parameter": parameter, "severity": float(level),
                "normalized_severity": severity_index / (len(levels) - 1),
                "n_frames": len(y), "n_source_clusters": len(clusters),
                "n_context_strata": len(strata),
                "bootstrap_scheme": "context_x_severity_stratified_source_cluster",
                "w_hat": optimum, "ci_low": float(ci_low), "ci_high": float(ci_high),
                "direction": direction, "min_eigenvalue": eigenvalue,
                "fisher_semantic_only": fisher_semantic,
                "fisher_geometry_only": fisher_geometry,
                "fisher_best_single": fisher_best_single,
                "fisher_optimal_fusion": fisher_fusion,
                "fisher_gap": fisher_gap,
                "fisher_gap_pct_vs_best_single": 100.0 * fisher_gap / max(fisher_best_single, 1e-12),
                "fisher_w_0_5": fisher_half,
                "fisher_loss_pct": fisher_loss_pct,
                "loss_ci_low": float(loss_ci_low),
                "loss_ci_high": float(loss_ci_high),
            })
    result = pd.DataFrame(rows)
    result["relative_fisher_pct"] = result.groupby("degradation")["fisher_w_0_5"].transform(lambda values: 100.0 * values / values.iloc[0])
    result["relative_optimal_fisher_pct"] = result.groupby("degradation")["fisher_optimal_fusion"].transform(lambda values: 100.0 * values / values.iloc[0])
    return result


def matched_marginal_weight_drift(
    data: Trajectories,
    standardizer: tuple[np.ndarray, np.ndarray],
    config: dict,
    severity_table: pd.DataFrame,
) -> pd.DataFrame:
    """Construct a static/time-varying H.264 comparison with the same QP marginal.

    In the static condition, trajectories are assigned one fixed QP and the
    population mixture is unchanged at every time step.  In the time-varying
    condition, every trajectory traverses the same five QP levels in two-frame
    blocks.  Both conditions therefore contain each QP for exactly 20% of all
    trajectory frames; only their temporal organization differs.
    """
    semantic, geometric = standardize(data, *standardizer)
    mask = data.degradation == 0
    trajectory, frame = np.nonzero(mask)
    grid = np.linspace(0.0, 1.0, int(config["admission"]["weight_grid_size"]))
    pooled_weight, _, _ = _fisher_optimum(
        semantic[trajectory, frame], geometric[trajectory, frame], data.y[trajectory], grid,
    )
    h264 = severity_table.loc[severity_table.degradation.eq("H.264 compression")].sort_values("severity")
    levels = h264.severity.to_numpy(float)
    weights = h264.w_hat.to_numpy(float)
    schedule_levels = np.repeat(levels, 2)
    schedule_weights = np.repeat(weights, 2)
    return pd.DataFrame({
        "time_step": np.arange(1, len(schedule_levels) + 1),
        "qp": schedule_levels,
        "static_w_star": np.full(len(schedule_levels), pooled_weight),
        "time_varying_w_star": schedule_weights,
        "marginal_probability": np.full(len(schedule_levels), 1.0 / len(levels)),
    })


def generate_matched_qp_order_pair(
    config: dict,
    n_pairs: int = 1000,
) -> tuple[Trajectories, Trajectories]:
    """Generate paired length-10 trajectories with an identical QP multiset.

    The first member of every pair follows increasing QP order and the second
    applies a random permutation to the exact same frame-level observations.
    Thus labels, sources, context, scores, and the per-trajectory QP multiset
    are matched; temporal order is the only manipulated variable.
    """
    frames = int(config["sequential"]["max_frames"])
    qp_multiset = np.array([23, 23, 28, 28, 32, 32, 37, 37, 42, 42], dtype=int)
    if frames != len(qp_multiset):
        raise ValueError("matched QP-order experiment requires max_frames=10")
    n_states = int(config["data"]["n_states"])
    rng = np.random.default_rng(int(config["experiments"]["seed"]) + 17011)

    y = np.arange(n_pairs, dtype=int) % 2
    rng.shuffle(y)
    context = rng.integers(0, n_states, size=n_pairs)
    state = np.repeat(context[:, None], frames, axis=1)
    degradation = np.zeros((n_pairs, frames), dtype=int)
    qp = np.repeat(qp_multiset[None, :], n_pairs, axis=0)
    blur_sigma = np.full((n_pairs, frames), 0.5)
    probabilities = np.zeros((n_pairs, frames, 3), dtype=float)
    probabilities[:, :, 0] = 1.0

    true_weights = _true_weight_map(n_states)[state, degradation]
    total_separation = 4.5 - 0.10 * state
    semantic_delta = total_separation * (1.0 - true_weights)
    geometric_delta = total_separation * true_weights
    sign = (2 * y - 1)[:, None]
    shared = rng.normal(0.0, 0.25, size=(n_pairs, frames))
    severity = (qp - 23.0) / 19.0
    geometric_factor = 1.0 - 0.22 * severity
    geometric_noise = np.sqrt(1.0 + 0.47 * severity)
    semantic = sign * semantic_delta / 2 + shared + rng.normal(0.0, 0.90, size=(n_pairs, frames))
    geometric = (
        sign * geometric_delta * geometric_factor / 2
        + shared
        + rng.normal(0.0, 0.90, size=(n_pairs, frames)) * geometric_noise
    )

    sequence_id = np.array([f"matched-qp-{i:05d}" for i in range(n_pairs)])
    source_id = np.array([f"matched-source-{i % 50:03d}" for i in range(n_pairs)])
    rng.shuffle(source_id)
    ordered = Trajectories(
        "matched_qp_ordered", sequence_id, source_id, y, state, degradation,
        probabilities, qp, blur_sigma, semantic, geometric,
    )

    permutations = np.vstack([rng.permutation(frames) for _ in range(n_pairs)])

    def permute_rows(values: np.ndarray) -> np.ndarray:
        if values.ndim == 2:
            return np.take_along_axis(values, permutations, axis=1)
        return np.take_along_axis(values, permutations[:, :, None], axis=1)

    permuted = Trajectories(
        "matched_qp_permuted", sequence_id.copy(), source_id.copy(), y.copy(),
        permute_rows(state), permute_rows(degradation), permute_rows(probabilities),
        permute_rows(qp), permute_rows(blur_sigma), permute_rows(semantic), permute_rows(geometric),
    )
    return ordered, permuted


def paired_temporal_order_analysis(
    ordered: Trajectories,
    permuted: Trajectories,
    policy: FrozenPolicy,
    standardizer: tuple[np.ndarray, np.ndarray],
    config: dict,
    bootstrap_repetitions: int = 10000,
    randomization_repetitions: int = 1000,
) -> pd.DataFrame:
    """Estimate paired order effects, intervals, and randomization p-values."""
    if not (
        np.array_equal(ordered.sequence_id, permuted.sequence_id)
        and np.array_equal(ordered.source_id, permuted.source_id)
        and np.array_equal(ordered.y, permuted.y)
        and np.array_equal(np.sort(ordered.qp, axis=1), np.sort(permuted.qp, axis=1))
    ):
        raise ValueError("ordered and permuted trajectories are not valid matched pairs")
    ordered_result, _ = evaluate(ordered, policy, standardizer, config, "full")
    permuted_result, _ = evaluate(permuted, policy, standardizer, config, "full")

    def metrics(frame: pd.DataFrame) -> np.ndarray:
        authentic = frame.loc[frame.y.eq(0) & frame.covered]
        frr = float(authentic.decision.eq(1).mean()) if len(authentic) else np.nan
        score0 = frame.loc[frame.y.eq(0), "stopping_evidence"].to_numpy(float)
        score1 = frame.loc[frame.y.eq(1), "stopping_evidence"].to_numpy(float)
        denominator = np.var(score0, ddof=1) + np.var(score1, ddof=1)
        fisher = float((score1.mean() - score0.mean()) ** 2 / max(denominator, 1e-12))
        return np.array([100.0 * frr, fisher, float(frame.tau.mean())])

    ordered_values = metrics(ordered_result)
    permuted_values = metrics(permuted_result)
    clusters = np.unique(ordered.source_id)
    grouped = {item: np.flatnonzero(ordered.source_id == item) for item in clusters}
    rng = np.random.default_rng(int(config["experiments"]["seed"]) + 19001)
    bootstrap = np.empty((bootstrap_repetitions, 3), dtype=float)
    for repetition in range(bootstrap_repetitions):
        sampled = rng.choice(clusters, len(clusters), replace=True)
        index = np.concatenate([grouped[item] for item in sampled])
        bootstrap[repetition] = metrics(ordered_result.iloc[index]) - metrics(permuted_result.iloc[index])
    ci_low, ci_high = np.nanquantile(bootstrap, [0.025, 0.975], axis=0)

    # Paired source-cluster randomization test: swap the two temporal-order
    # conditions jointly for every trajectory from a sampled source cluster.
    observed_delta = ordered_values - permuted_values
    randomization = np.empty((randomization_repetitions, 3), dtype=float)
    for repetition in range(randomization_repetitions):
        swapped_clusters = set(clusters[rng.random(len(clusters)) < 0.5])
        swap = np.array([item in swapped_clusters for item in ordered.source_id])
        left = ordered_result.copy()
        right = permuted_result.copy()
        for column in ("decision", "covered", "tau", "stopping_evidence", "horizon_evidence"):
            left_values = ordered_result[column].to_numpy()
            right_values = permuted_result[column].to_numpy()
            left[column] = np.where(swap, right_values, left_values)
            right[column] = np.where(swap, left_values, right_values)
        randomization[repetition] = metrics(left) - metrics(right)
    p_values = (
        1.0 + np.sum(np.abs(randomization) >= np.abs(observed_delta)[None, :], axis=0)
    ) / (randomization_repetitions + 1.0)
    labels = [
        ("Selective FRR", "percentage points"),
        ("Stopping-score Fisher separation", "Fisher separation"),
        ("Mean stopping time", "frames"),
    ]
    return pd.DataFrame([
        {
            "metric": metric,
            "unit": unit,
            "ordered_value": ordered_values[i],
            "permuted_value": permuted_values[i],
            "delta_ordered_minus_permuted": ordered_values[i] - permuted_values[i],
            "ci_low": ci_low[i],
            "ci_high": ci_high[i],
            "n_paired_trajectories": ordered.n,
            "n_source_clusters": len(clusters),
            "bootstrap_repetitions": bootstrap_repetitions,
            "randomization_p_value": p_values[i],
            "randomization_repetitions": randomization_repetitions,
            "randomization_scheme": "paired_source_cluster_condition_swap",
        }
        for i, (metric, unit) in enumerate(labels)
    ])


def rejected_cell_utility_analysis(
    admission_data: Trajectories,
    evaluation_data: Trajectories,
    admission: AdmissionResult,
    standardizer: tuple[np.ndarray, np.ndarray],
    bootstrap_repetitions: int = 10000,
    seed: int = 20260830,
) -> pd.DataFrame:
    """Compare two forced-fusion controls with the D_adm-selected best branch.

    This diagnostic is intentionally evaluated on trajectories from an
    independent split.  A trajectory contributes to a cell when at least one
    of its frames belongs to that state/degradation cell; its cell-specific
    score is the mean over those frames.  Authentic trajectories classified as
    nonreal (score >= 0) are counted as false rejections.  Uncertainty uses a
    paired source-cluster percentile bootstrap on the independent evaluation
    split, with Bonferroni adjustment across every rejected-cell/comparator
    interval.  The second fusion control uses the global median of admitted
    cell weights and deliberately bypasses structural rejection.
    """
    adm_sem, adm_geo = standardize(admission_data, *standardizer)
    eval_sem, eval_geo = standardize(evaluation_data, *standardizer)

    def fisher_single(values: np.ndarray, labels: np.ndarray) -> float:
        v0, v1 = values[labels == 0], values[labels == 1]
        if min(len(v0), len(v1)) < 2:
            return float("nan")
        denominator = np.var(v0, ddof=1) + np.var(v1, ddof=1)
        return float((np.mean(v1) - np.mean(v0)) ** 2 / max(denominator, 1e-12))

    admitted_weights = admission.weights[admission.admitted]
    if not len(admitted_weights):
        raise ValueError("median-admitted-weight control requires at least one admitted cell")
    median_admitted_weight = float(np.median(admitted_weights))
    rejected_cell_count = int((~admission.admitted).sum())
    interval_family_size = 2 * rejected_cell_count
    family_alpha = 0.05
    corrected_tail = family_alpha / (2.0 * interval_family_size)
    rows = []
    for state in range(admission.admitted.shape[0]):
        for degradation in range(admission.admitted.shape[1]):
            if admission.admitted[state, degradation]:
                continue
            adm_mask = (admission_data.state == state) & (admission_data.degradation == degradation)
            adm_trajectory, adm_frame = np.nonzero(adm_mask)
            adm_y = admission_data.y[adm_trajectory]
            sem_fisher = fisher_single(adm_sem[adm_trajectory, adm_frame], adm_y)
            geo_fisher = fisher_single(adm_geo[adm_trajectory, adm_frame], adm_y)
            best_branch = "Semantic" if sem_fisher >= geo_fisher else "Geometry"

            eval_mask = (evaluation_data.state == state) & (evaluation_data.degradation == degradation)
            trajectory_indices = np.flatnonzero(eval_mask.any(axis=1))
            trajectory_scores = []
            for trajectory_index in trajectory_indices:
                frames = np.flatnonzero(eval_mask[trajectory_index])
                sem_score = float(eval_sem[trajectory_index, frames].mean())
                geo_score = float(eval_geo[trajectory_index, frames].mean())
                trajectory_scores.append((
                    evaluation_data.source_id[trajectory_index],
                    int(evaluation_data.y[trajectory_index]),
                    sem_score,
                    geo_score,
                    0.5 * (sem_score + geo_score),
                    (1.0 - median_admitted_weight) * sem_score + median_admitted_weight * geo_score,
                ))
            values = pd.DataFrame(
                trajectory_scores,
                columns=["source_id", "y", "semantic", "geometry", "equal", "median_admitted"],
            )
            authentic = values.loc[values.y.eq(0)].reset_index(drop=True)
            best_column = "semantic" if best_branch == "Semantic" else "geometry"
            best_error = authentic[best_column].to_numpy(float) >= 0.0
            equal_error = authentic["equal"].to_numpy(float) >= 0.0
            median_error = authentic["median_admitted"].to_numpy(float) >= 0.0
            best_frr = float(best_error.mean())
            equal_frr = float(equal_error.mean())
            median_frr = float(median_error.mean())
            clusters = authentic.source_id.unique()
            grouped = {item: np.flatnonzero(authentic.source_id.to_numpy() == item) for item in clusters}
            rng = np.random.default_rng(seed + 101 * state + degradation)
            bootstrap = np.empty((bootstrap_repetitions, 2), dtype=float)
            for repetition in range(bootstrap_repetitions):
                sampled = rng.choice(clusters, len(clusters), replace=True)
                index = np.concatenate([grouped[item] for item in sampled])
                bootstrap[repetition, 0] = 100.0 * (equal_error[index].mean() - best_error[index].mean())
                bootstrap[repetition, 1] = 100.0 * (median_error[index].mean() - best_error[index].mean())
            ci_low, ci_high = np.quantile(
                bootstrap, [corrected_tail, 1.0 - corrected_tail], axis=0,
            )
            rows.append({
                "evaluation_split": evaluation_data.split,
                "state": state,
                "degradation": NOMINAL_DEGRADATIONS[degradation],
                "cell": f"C{state + 1}-{['H264', 'Blur', 'Combined'][degradation]}",
                "best_branch": best_branch,
                "n0_trajectories": len(authentic),
                "n0_source_clusters": len(clusters),
                "best_single_frr": best_frr,
                "forced_fusion_frr": equal_frr,
                "median_admitted_weight": median_admitted_weight,
                "median_admitted_frr": median_frr,
                "delta_frr_pp": 100.0 * (equal_frr - best_frr),
                "ci_low_pp": float(ci_low[0]),
                "ci_high_pp": float(ci_high[0]),
                "delta_median_admitted_frr_pp": 100.0 * (median_frr - best_frr),
                "median_ci_low_pp": float(ci_low[1]),
                "median_ci_high_pp": float(ci_high[1]),
                "bootstrap_repetitions": bootstrap_repetitions,
                "interval_family_size": interval_family_size,
                "family_alpha": family_alpha,
                "bonferroni_tail_probability": corrected_tail,
            })
    return pd.DataFrame(rows)


def cell_fusion_gain_analysis(
    admission_data: Trajectories,
    evaluation_data: Trajectories,
    admission: AdmissionResult,
    standardizer: tuple[np.ndarray, np.ndarray],
    bootstrap_repetitions: int = 10000,
    seed: int = 20260830,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Validate whether admission separates beneficial and harmful fusion cells.

    For every cell, the oracle best single branch is selected on D_adm.  Admitted
    cells use their frozen cell-specific median weight; rejected cells use the
    prespecified forced-fusion comparator (the global median admitted weight)
    without rejection.  Source identities are resampled jointly across all 24
    cells so the summary proportions retain cross-cell dependence.
    """
    adm_sem, adm_geo = standardize(admission_data, *standardizer)
    eval_sem, eval_geo = standardize(evaluation_data, *standardizer)

    def fisher_single(values: np.ndarray, labels: np.ndarray) -> float:
        v0, v1 = values[labels == 0], values[labels == 1]
        denominator = np.var(v0, ddof=1) + np.var(v1, ddof=1)
        return float((np.mean(v1) - np.mean(v0)) ** 2 / max(denominator, 1e-12))

    admitted_weights = admission.weights[admission.admitted]
    if not len(admitted_weights):
        raise ValueError("fusion-gain analysis requires at least one admitted cell")
    median_admitted_weight = float(np.median(admitted_weights))
    sources = np.unique(evaluation_data.source_id)
    source_column = {source: i for i, source in enumerate(sources)}
    cell_records = []
    n_counts, difference_counts = [], []
    labels = ["H264", "Blur", "Combined"]
    for state in range(admission.admitted.shape[0]):
        for degradation in range(admission.admitted.shape[1]):
            adm_mask = (admission_data.state == state) & (admission_data.degradation == degradation)
            adm_trajectory, adm_frame = np.nonzero(adm_mask)
            adm_y = admission_data.y[adm_trajectory]
            sem_fisher = fisher_single(adm_sem[adm_trajectory, adm_frame], adm_y)
            geo_fisher = fisher_single(adm_geo[adm_trajectory, adm_frame], adm_y)
            best_branch = "Semantic" if sem_fisher >= geo_fisher else "Geometry"

            eval_mask = (evaluation_data.state == state) & (evaluation_data.degradation == degradation)
            trajectory_indices = np.flatnonzero(eval_mask.any(axis=1) & (evaluation_data.y == 0))
            source_ids, best_errors, fusion_errors = [], [], []
            is_admitted = bool(admission.admitted[state, degradation])
            weight = float(admission.weights[state, degradation]) if is_admitted else median_admitted_weight
            for trajectory_index in trajectory_indices:
                frames = np.flatnonzero(eval_mask[trajectory_index])
                sem_score = float(eval_sem[trajectory_index, frames].mean())
                geo_score = float(eval_geo[trajectory_index, frames].mean())
                best_score = sem_score if best_branch == "Semantic" else geo_score
                fused_score = (1.0 - weight) * sem_score + weight * geo_score
                source_ids.append(evaluation_data.source_id[trajectory_index])
                best_errors.append(best_score >= 0.0)
                fusion_errors.append(fused_score >= 0.0)
            source_ids = np.asarray(source_ids)
            best_errors = np.asarray(best_errors, dtype=int)
            fusion_errors = np.asarray(fusion_errors, dtype=int)
            counts = np.zeros(len(sources), dtype=float)
            differences = np.zeros(len(sources), dtype=float)
            for source in np.unique(source_ids):
                column = source_column[source]
                selected = source_ids == source
                counts[column] = selected.sum()
                differences[column] = (fusion_errors[selected] - best_errors[selected]).sum()
            n_counts.append(counts)
            difference_counts.append(differences)
            cell_records.append({
                "evaluation_split": evaluation_data.split,
                "state": state,
                "degradation": NOMINAL_DEGRADATIONS[degradation],
                "cell": f"C{state + 1}-{labels[degradation]}",
                "admitted": is_admitted,
                "fusion_policy": "frozen_cell_weight" if is_admitted else "forced_median_admitted_weight",
                "fusion_weight": weight,
                "best_branch": best_branch,
                "n0_trajectories": len(best_errors),
                "n0_source_identities": int(np.count_nonzero(counts)),
                "best_single_frr": float(best_errors.mean()),
                "fusion_frr": float(fusion_errors.mean()),
                "delta_frr_pp": float(100.0 * (fusion_errors.mean() - best_errors.mean())),
            })

    n_counts = np.asarray(n_counts)
    difference_counts = np.asarray(difference_counts)
    rng = np.random.default_rng(seed + 20231)
    source_multiplicities = rng.multinomial(
        len(sources), np.full(len(sources), 1.0 / len(sources)), size=bootstrap_repetitions,
    )
    denominators = source_multiplicities @ n_counts.T
    bootstrap_delta = 100.0 * (source_multiplicities @ difference_counts.T) / np.maximum(denominators, 1.0)
    cell_table = pd.DataFrame(cell_records)
    cell_low, cell_high = np.quantile(bootstrap_delta, [0.025, 0.975], axis=0)
    cell_table["bootstrap_low_pp"] = cell_low
    cell_table["bootstrap_high_pp"] = cell_high

    admitted = cell_table.admitted.to_numpy(bool)
    observed = cell_table.delta_frr_pp.to_numpy(float)
    admitted_bootstrap = np.mean(bootstrap_delta[:, admitted] < 0.0, axis=1)
    rejected_bootstrap = np.mean(bootstrap_delta[:, ~admitted] > 0.0, axis=1)
    summary_rows = []
    for group, criterion, mask, values in (
        ("Admitted cells", "Fusion beneficial (Delta FRR < 0)", admitted, admitted_bootstrap),
        ("Rejected cells", "Fusion harmful (Delta FRR > 0)", ~admitted, rejected_bootstrap),
    ):
        favorable = (observed[mask] < 0.0) if group.startswith("Admitted") else (observed[mask] > 0.0)
        low, high = np.quantile(values, [0.025, 0.975])
        summary_rows.append({
            "evaluation_split": evaluation_data.split,
            "group": group,
            "criterion": criterion,
            "favorable_cells": int(favorable.sum()),
            "total_cells": int(mask.sum()),
            "proportion": float(favorable.mean()),
            "bootstrap_low": float(low),
            "bootstrap_high": float(high),
            "bootstrap_repetitions": bootstrap_repetitions,
            "resampling_unit": "source_identity",
        })
    return cell_table, pd.DataFrame(summary_rows)
