from __future__ import annotations

import platform
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .baselines import FixedBranchPolicy
from .certification import certify
from .fisher import fisher_value, monotonic_deviation
from .io import ensure_dir, load_frame_data, write_json, write_run_metadata
from .pipeline import ExperimentBundle, evaluate_bundle, fit_bundle, refit_bundle_mode
from .plotting import render_figure2
from .sequential import HistoryConditionalScorer, calibrate_thresholds, run_stopping_policy, sequence_metrics


@dataclass
class ExperimentCache:
    frames: dict[int, pd.DataFrame] = field(default_factory=dict)
    bundles: dict[tuple[int, str], ExperimentBundle] = field(default_factory=dict)

    def frame(self, config: dict, seed: int) -> pd.DataFrame:
        if seed not in self.frames:
            self.frames[seed] = load_frame_data(config, seed)
        return self.frames[seed]

    def bundle(self, config: dict, seed: int, mode: str) -> ExperimentBundle:
        key = (seed, mode)
        if key not in self.bundles:
            frame = self.frame(config, seed)
            if mode == "gated":
                self.bundles[key] = fit_bundle(frame, config, seed, mode)
            else:
                base = self.bundle(config, seed, "gated")
                self.bundles[key] = refit_bundle_mode(base, frame, config, mode)
        return self.bundles[key]


def _cache(value: ExperimentCache | None) -> ExperimentCache:
    return value if value is not None else ExperimentCache()


def run_ablation(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    records: list[dict] = []
    modes = ["unconstrained", "always_monotone", "gated"]
    for seed in config["experiments"]["seeds"]:
        frame = cache.frame(config, int(seed))
        bundles = {
            mode: cache.bundle(config, int(seed), mode) for mode in modes
        }
        for mode in modes:
            _, metrics = evaluate_bundle(bundles[mode], frame, config, "test")
            records.append(
                {
                    "seed": int(seed),
                    "mode": mode,
                    "calibration_feasible": bool(bundles[mode].calibration_metrics["calibration_feasible"]),
                    **metrics,
                }
            )
    raw = pd.DataFrame(records)
    raw.to_csv(out / "ablation_by_seed.csv", index=False)
    summary = (
        raw.groupby("mode")[["frr_sel", "expected_tau", "flip_rate", "cov0", "cov1", "far_sel"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    summary.columns = ["_".join(str(part) for part in column if part) for column in summary.columns]
    summary.to_csv(out / "table1_ablation.csv", index=False)
    paired_rows: list[dict] = []
    for comparator in ("unconstrained", "always_monotone"):
        for metric in ("frr_sel", "expected_tau", "flip_rate"):
            paired = raw.pivot(index="seed", columns="mode", values=metric).dropna()
            difference = (paired["gated"] - paired[comparator]).to_numpy(dtype=float)
            low, high = _paired_interval(difference, 1900 + len(paired_rows))
            paired_rows.append(
                {
                    "metric": metric,
                    "contrast": f"gated - {comparator}",
                    "mean_difference": float(difference.mean()),
                    "ci95_low": low,
                    "ci95_high": high,
                    "n_seeds": len(difference),
                }
            )
    pd.DataFrame(paired_rows).to_csv(out / "table1_paired_differences.csv", index=False)
    payload = {
        "rows": raw.to_dict(orient="records"),
        "summary": summary.to_dict(orient="records"),
        "paired_differences": paired_rows,
    }
    write_json(out / "ablation.json", payload)
    write_run_metadata(out / "run_metadata.json", "table1_ablation", config, cache.frame(config, int(config["experiments"]["seeds"][0])))
    return payload


def _fit_branch_baseline(frame: pd.DataFrame, config: dict, branch: str):
    policy = FixedBranchPolicy(branch)
    scorer = HistoryConditionalScorer(
        float(config["sequential"]["ema_decay"]), int(config["sequential"]["max_frames"])
    )
    scorer.fit(frame[frame["split"] == "train"], policy, config["sequential"])
    calibration = frame[frame["split"] == "calibration"]
    evidence = scorer.frame_evidence(calibration, policy)
    lower, upper, _ = calibrate_thresholds(evidence, config["sequential"])
    cert_evidence = scorer.frame_evidence(frame[frame["split"] == "certification"], policy)
    results = run_stopping_policy(cert_evidence, lower, upper, int(config["sequential"]["max_frames"]))
    return results


def run_certification(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    seed = int(config["experiments"]["seeds"][0])
    frame = cache.frame(config, seed)
    bundle = cache.bundle(config, seed, "gated")
    ours, _ = evaluate_bundle(bundle, frame, config, "certification")
    methods = {"SGMF": ours}
    external_columns = {
        "LTTD": "lttd_score",
        "STALL": "stall_score",
        "TruFor": "trufor_score",
        "PSCC-Net": "pscc_score",
    }
    for method_name, column in external_columns.items():
        if column in frame.columns:
            baseline_frame = frame.copy()
            baseline_frame["x_semantic"] = baseline_frame[column]
            methods[method_name] = _fit_branch_baseline(baseline_frame, config, "semantic")
    if bool(config["experiments"].get("include_synthetic_baseline_proxies", False)) and len(methods) == 1:
        methods["semantic_prefix_proxy"] = _fit_branch_baseline(frame, config, "semantic")
        methods["geometry_prefix_proxy"] = _fit_branch_baseline(frame, config, "geometry")
    rows = []
    for name, results in methods.items():
        result = certify(
            results,
            float(config["certification"]["family_alpha"]),
            int(config["certification"]["n_constraints"]),
            float(config["sequential"]["max_far"]),
            float(config["sequential"]["min_coverage"]),
        )
        result["method"] = name
        rows.append(result)
        results.to_csv(out / f"decisions_{name}.csv", index=False)
    table = pd.DataFrame(rows)
    table.to_csv(out / "table2_certification.csv", index=False)
    payload = {
        "rows": rows,
        "missing_external_baselines": [name for name, column in external_columns.items() if column not in frame.columns],
        "note": "Only supplied causal prefix scores are reported as named baselines. Optional synthetic proxies are wiring tests, not reproductions.",
    }
    write_json(out / "certification.json", payload)
    write_json(out / "frozen_bundle.json", bundle.summary())
    write_run_metadata(out / "run_metadata.json", "table2_certification", config, frame)
    return payload


def _paired_ucb(diff: np.ndarray, seed: int, repetitions: int = 2000, confidence: float = 0.95) -> float:
    diff = np.asarray(diff, dtype=float)
    if len(diff) == 0:
        return float("nan")
    rng = np.random.default_rng(seed)
    means = np.empty(repetitions)
    for index in range(repetitions):
        means[index] = rng.choice(diff, len(diff), replace=True).mean()
    return float(np.quantile(means, confidence))


def _paired_interval(diff: np.ndarray, seed: int, repetitions: int = 4000) -> tuple[float, float]:
    diff = np.asarray(diff, dtype=float)
    if len(diff) == 0:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    positions = rng.integers(0, len(diff), size=(repetitions, len(diff)))
    means = diff[positions].mean(axis=1)
    low, high = np.quantile(means, [0.025, 0.975])
    return float(low), float(high)


def _paired_selective_frr(
    typed: pd.DataFrame, seed: int, repetitions: int = 2000, confidence: float = 0.95
) -> tuple[float, float]:
    """Bootstrap the difference of two selective FRRs at the sequence level."""
    if typed.empty:
        return float("nan"), float("nan")

    def difference(sample: pd.DataFrame) -> float:
        gated_covered = sample["covered_gated"].to_numpy(dtype=bool)
        base_covered = sample["covered_base"].to_numpy(dtype=bool)
        gated = np.mean(sample.loc[gated_covered, "decision_gated"] == 1) if gated_covered.any() else 1.0
        base = np.mean(sample.loc[base_covered, "decision_base"] == 1) if base_covered.any() else 1.0
        return float(gated - base)

    observed = difference(typed)
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=float)
    for index in range(repetitions):
        positions = rng.integers(0, len(typed), len(typed))
        values[index] = difference(typed.iloc[positions])
    return observed, float(np.quantile(values, confidence))


def run_stress_tests(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    seed = int(config["experiments"]["seeds"][0])
    frame = cache.frame(config, seed)
    gated = cache.bundle(config, seed, "gated")
    unconstrained = cache.bundle(config, seed, "unconstrained")
    gated_results, _ = evaluate_bundle(gated, frame, config, "test")
    baseline_results, _ = evaluate_bundle(unconstrained, frame, config, "test")
    seq_kind = frame[frame["split"] == "test"].groupby("sequence_id")["degradation_type"].first()
    merged = gated_results.merge(baseline_results, on=["sequence_id", "source_id", "y"], suffixes=("_gated", "_base"))
    merged["degradation_type"] = merged["sequence_id"].map(seq_kind)
    rows: list[dict] = []
    for index, kind in enumerate(config["data"]["degradation_types"]):
        typed = merged[(merged["degradation_type"] == kind) & (merged["y"] == 0)]
        delta_frr, ucb = _paired_selective_frr(typed, seed + index)
        unconditional = (
            (typed["decision_gated"] == 1).to_numpy(dtype=float)
            - (typed["decision_base"] == 1).to_numpy(dtype=float)
        )
        decision = gated.gate[kind]
        rows.append(
            {
                "degradation_type": kind,
                "gate_admitted": decision.admitted,
                "d_mono": decision.d_mono,
                "abs_rho": decision.abs_rho,
                "delta_frr_sel_pp": 100.0 * delta_frr,
                "paired_ucb_pp": 100.0 * ucb,
                "delta_unconditional_reject_pp": 100.0 * float(unconditional.mean()) if len(unconditional) else float("nan"),
                "delta_coverage_pp": 100.0 * float(typed["covered_gated"].mean() - typed["covered_base"].mean()) if len(typed) else float("nan"),
                "noninferior": bool(100.0 * ucb <= float(config["experiments"]["noninferiority_margin_pp"])),
            }
        )
    pd.DataFrame(rows).to_csv(out / "table3_stress_tests.csv", index=False)
    gate_rows = [decision.to_dict() for decision in gated.gate.values()]
    pd.DataFrame(gate_rows).to_csv(out / "gate_diagnostics.csv", index=False)
    payload = {"stress_tests": rows, "gate_diagnostics": gate_rows}
    write_json(out / "stress_tests.json", payload)
    write_json(out / "frozen_bundle.json", gated.summary())
    write_run_metadata(out / "run_metadata.json", "table3_stress_tests", config, frame)
    return payload


def _curvature_bound(delta_s: float, delta_g: float, v_s: float, v_g: float) -> float:
    grid = np.linspace(0.0, 1.0, 1001)
    values = fisher_value(grid, delta_s, delta_g, v_s, v_g)
    step = grid[1] - grid[0]
    second = np.diff(values, n=2) / step**2
    return float(np.max(np.abs(second)))


def run_surrogate_tightness(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    seed = int(config["experiments"]["seeds"][0])
    frame = cache.frame(config, seed)
    bundle = cache.bundle(config, seed, "gated")
    records: list[dict] = []
    for _, row in bundle.profile.table.iterrows():
        kind = str(row["degradation_type"])
        state = np.array([float(row["s"])])
        w_hat = float(bundle.policy.monotone.predict(state, np.array([kind]))[0])
        w_star = float(row["w_diag"])
        optimum = float(fisher_value(np.array([w_star]), row["delta_s"], row["delta_g"], row["v_s"], row["v_g"])[0])
        observed = float(fisher_value(np.array([w_hat]), row["delta_s"], row["delta_g"], row["v_s"], row["v_g"])[0])
        regret = max(0.0, optimum - observed)
        error = abs(w_hat - w_star)
        curvature = _curvature_bound(row["delta_s"], row["delta_g"], row["v_s"], row["v_g"])
        denominator = curvature * error**2
        ratio = 2.0 * regret / denominator if denominator > 1e-12 else 0.0
        records.append({"degradation_type": kind, "s": row["s"], "regret": regret, "weight_error": error, "m_hat": curvature, "ratio": ratio})
    table = pd.DataFrame(records)
    table.to_csv(out / "surrogate_tightness_samples.csv", index=False)
    payload = {
        "ratio_q95": float(table["ratio"].quantile(0.95)),
        "fraction_above_one": float((table["ratio"] > 1.0).mean()),
        "n_profiles": len(table),
    }
    write_json(out / "surrogate_tightness.json", payload)
    write_run_metadata(out / "run_metadata.json", "surrogate_tightness", config, frame)
    return payload


def run_figure2(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    seed = int(config["experiments"]["seeds"][0])
    frame = cache.frame(config, seed)
    bundle = cache.bundle(config, seed, "gated")
    preferred = ["compression", "noise", "blur", "multi_crossing"]
    types = list(config["data"]["degradation_types"])
    selected = [kind for kind in preferred if kind in types]
    selected.extend(kind for kind in types if kind not in selected)
    selected = selected[:4]
    panels = []
    for letter, kind in zip("abcd", selected, strict=True):
        typed = bundle.profile.table[bundle.profile.table["degradation_type"] == kind]
        s = typed["s"].to_numpy(dtype=float)
        q = typed["q"].to_numpy(dtype=float)
        d_mono, q_iso = monotonic_deviation(q)
        kinds = np.array([kind] * len(s))
        panels.append(
            {
                "title": f"({letter}) {kind}",
                "s": s,
                "q": q,
                "q_iso": q_iso,
                "w_mono": bundle.policy.monotone.predict(s, kinds),
                "w_mlp": bundle.policy.unconstrained.predict(s, kinds),
                "d_mono": d_mono,
                "r_q": bundle.gate[kind].r_q,
                "admitted": bundle.gate[kind].admitted,
            }
        )
    render_figure2(panels, out / "figure2.png")
    payload = {"panels": [{key: value for key, value in panel.items() if key not in {"q", "q_iso", "w_mono", "w_mlp", "s"}} for panel in panels]}
    write_json(out / "figure2.json", payload)
    write_run_metadata(out / "run_metadata.json", "figure2", config, frame)
    return payload


def run_benchmark(config: dict, output: str | Path, cache: ExperimentCache | None = None) -> dict:
    out = ensure_dir(output)
    cache = _cache(cache)
    seed = int(config["experiments"]["seeds"][0])
    frame = cache.frame(config, seed)
    bundle = cache.bundle(config, seed, "gated")
    sample = frame[frame["split"] == "test"].head(4096)
    repetitions = int(config["experiments"]["benchmark_repetitions"])
    semantic = sample["x_semantic"].to_numpy(dtype=float)
    geometry = sample["x_geometry"].to_numpy(dtype=float)
    state = sample["s_hat"].to_numpy(dtype=float)
    kind = sample["type_hat"].astype(str).to_numpy()
    confidence = sample["type_confidence"].to_numpy(dtype=float)
    start = time.perf_counter()
    for _ in range(repetitions):
        bundle.policy.fuse(semantic, geometry, state, kind, confidence)
    elapsed = time.perf_counter() - start
    per_frame_ms = elapsed * 1000.0 / (repetitions * len(sample))
    payload = {
        "host": platform.platform(),
        "python": platform.python_version(),
        "samples_per_repeat": len(sample),
        "repetitions": repetitions,
        "fusion_ms_per_frame": per_frame_ms,
        "monotone_parameters": bundle.policy.monotone.parameter_count,
        "mlp_parameters": bundle.policy.unconstrained.parameter_count,
        "scope": "fusion only; not comparable to manuscript S32K344/Jetson end-to-end latency",
    }
    write_json(out / "benchmark.json", payload)
    write_run_metadata(out / "run_metadata.json", "fusion_benchmark", config, frame)
    return payload
