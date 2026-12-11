"""Core v0.5 models and preprocessors (with optional PyTorch imports)."""

from neuro_decision.legacy.lca_gated import StriatalGatedLCA
from neuro_decision.legacy.ple_dendrotropical import DendroGateNet, PLEDendroTropical
from neuro_decision.models.preprocessing import (
    TargetAwareTypedPreprocessor,
    normalize_categorical_df,
    prepare_native_catboost_dfs,
    prepare_native_tree_category_dfs,
)

__all__ = [
    "TargetAwareTypedPreprocessor",
    "normalize_categorical_df",
    "prepare_native_catboost_dfs",
    "prepare_native_tree_category_dfs",
    "StriatalGatedLCA",
    "PLEDendroTropical",
    "DendroGateNet",
]

try:
    from neuro_decision.models.gate_tabm import (
        GateTabMClassifier,
        compute_aspect_scale,
        select_adaptive_capacity_v5,
        select_n_bins,
    )
    from neuro_decision.models.krf import KRFCorrector
    from neuro_decision.models.tabm_mini import VanillaTabMMiniTorch

    __all__ += [
        "GateTabMClassifier",
        "KRFCorrector",
        "VanillaTabMMiniTorch",
        "compute_aspect_scale",
        "select_adaptive_capacity_v5",
        "select_n_bins",
    ]
except ImportError:
    pass
