"""Standard tree and neural baselines for decision-making benchmarks."""

from __future__ import annotations

from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_baselines(seed: int = 0) -> dict[str, object]:
    return {
        "RandomForest": RandomForestClassifier(
            n_estimators=200, random_state=seed, n_jobs=4
        ),
        "HistGBDT": HistGradientBoostingClassifier(
            max_iter=200, random_state=seed
        ),
        "MLP (ReLU)": make_pipeline(
            StandardScaler(),
            MLPClassifier(
                hidden_layer_sizes=(64, 64),
                max_iter=300,
                early_stopping=True,
                random_state=seed,
            ),
        ),
    }
