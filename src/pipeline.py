from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from .fisher import FisherProfiles
from .gate import GateDecision, run_structure_gate
from .models import FusionPolicy, MonotoneLatticeWeight, UnconstrainedMLPWeight
from .sequential import HistoryConditionalScorer, calibrate_thresholds, run_stopping_policy, sequence_metrics


@dataclass
class ExperimentBundle:
    mode: str
    profile: FisherProfiles
    gate: dict[str, GateDecision]
    policy: FusionPolicy
    scorer: HistoryConditionalScorer
    lower_threshold: float
    upper_threshold: float
    calibration_metrics: dict[str, float]

    def summary(self) -> dict:
        return {
            "mode": self.mode,
            "lower_threshold": self.lower_threshold,
            "upper_threshold": self.upper_threshold,
            "calibration_metrics": self.calibration_metrics,
            "monotone_parameters": self.policy.monotone.parameter_count,
            "mlp_parameters": self.policy.unconstrained.parameter_count,
            "admitted_types": [kind for kind, decision in self.gate.items() if decision.admitted],
            "gate": {kind: decision.to_dict() for kind, decision in self.gate.items()},
        }


def fit_bundle(frame: pd.DataFrame, config: dict, seed: int, mode: str = "gated") -> ExperimentBundle:
    types = list(config["data"]["degradation_types"])
    train = frame[frame["split"] == "train"]
    calibration = frame[frame["split"] == "calibration"]
    profile, gate = run_structure_gate(calibration, types, config["gate"], seed)
    monotone = MonotoneLatticeWeight.fit(profile, types)
    unconstrained = UnconstrainedMLPWeight(types, int(config["fusion"]["mlp_hidden"]), seed + 17)
    unconstrained.fit(profile, config["fusion"])
    capacity_gap = abs(monotone.parameter_count - unconstrained.parameter_count) / max(monotone.parameter_count, 1)
    if capacity_gap > float(config["fusion"].get("capacity_tolerance", 0.20)):
        raise ValueError(
            "fallback is not capacity-matched: "
            f"monotone={monotone.parameter_count}, mlp={unconstrained.parameter_count}, gap={capacity_gap:.1%}"
        )
    policy = FusionPolicy(
        mode=mode,
        monotone=monotone,
        unconstrained=unconstrained,
        admitted={kind: decision.admitted for kind, decision in gate.items()},
        confidence_threshold=float(config["gate"]["online_type_confidence"]),
    )
    scorer = HistoryConditionalScorer(
        float(config["sequential"]["ema_decay"]), int(config["sequential"]["max_frames"])
    )
    scorer.fit(train, policy, config["sequential"])
    calibration_evidence = scorer.frame_evidence(calibration, policy)
    lower, upper, metrics = calibrate_thresholds(calibration_evidence, config["sequential"])
    return ExperimentBundle(mode, profile, gate, policy, scorer, lower, upper, metrics)


def refit_bundle_mode(base: ExperimentBundle, frame: pd.DataFrame, config: dict, mode: str) -> ExperimentBundle:
    policy = FusionPolicy(
        mode=mode,
        monotone=base.policy.monotone,
        unconstrained=base.policy.unconstrained,
        admitted=base.policy.admitted,
        confidence_threshold=base.policy.confidence_threshold,
    )
    scorer = HistoryConditionalScorer(
        float(config["sequential"]["ema_decay"]), int(config["sequential"]["max_frames"])
    )
    scorer.fit(frame[frame["split"] == "train"], policy, config["sequential"])
    calibration = frame[frame["split"] == "calibration"]
    evidence = scorer.frame_evidence(calibration, policy)
    lower, upper, metrics = calibrate_thresholds(evidence, config["sequential"])
    return ExperimentBundle(mode, base.profile, base.gate, policy, scorer, lower, upper, metrics)


def evaluate_bundle(bundle: ExperimentBundle, frame: pd.DataFrame, config: dict, split: str) -> tuple[pd.DataFrame, dict[str, float]]:
    selected = frame[frame["split"] == split]
    evidence = bundle.scorer.frame_evidence(selected, bundle.policy)
    results = run_stopping_policy(
        evidence,
        bundle.lower_threshold,
        bundle.upper_threshold,
        int(config["sequential"]["max_frames"]),
    )
    return results, sequence_metrics(results)
