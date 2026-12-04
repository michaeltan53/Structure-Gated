"""Structure-gated monotone fusion reference implementation."""

from .config import load_config
from .pipeline import ExperimentBundle, fit_bundle, evaluate_bundle

__all__ = ["ExperimentBundle", "evaluate_bundle", "fit_bundle", "load_config"]

