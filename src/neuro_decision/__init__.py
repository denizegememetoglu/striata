"""Decision-making architectures, preprocessors, and fair evaluation utilities."""

from neuro_decision.legacy.lca_gated import StriatalGatedLCA
from neuro_decision.legacy.ple_dendrotropical import DendroGateNet, PLEDendroTropical
from neuro_decision.models.preprocessing import (
    TargetAwareTypedPreprocessor,
    prepare_native_catboost_dfs,
    prepare_native_tree_category_dfs,
)

__all__ = [
    "TargetAwareTypedPreprocessor",
    "prepare_native_catboost_dfs",
    "prepare_native_tree_category_dfs",
    "StriatalGatedLCA",
    "PLEDendroTropical",
    "DendroGateNet",
]

try:
    from neuro_decision.models.gate_tabm import GateTabMClassifier
    from neuro_decision.models.krf import KRFCorrector
    from neuro_decision.models.tabm_mini import VanillaTabMMiniTorch

    __all__ += ["GateTabMClassifier", "KRFCorrector", "VanillaTabMMiniTorch"]
except ImportError:
    pass
