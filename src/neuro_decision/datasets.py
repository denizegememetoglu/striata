"""Synthetic decision-making stress tests exposing tree vs. neural trade-offs."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class DecisionDataset:
    name: str
    description: str
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    n_informative: int
    n_noise: int


def _split(X: np.ndarray, y: np.ndarray, test_ratio: float, rng: np.random.Generator):
    idx = rng.permutation(len(X))
    cut = int(len(X) * (1.0 - test_ratio))
    tr, te = idx[:cut], idx[cut:]
    return X[tr], y[tr], X[te], y[te]


def make_axis_noise_trap(
    n_samples: int = 2400, n_noise: int = 30, seed: int = 42
) -> DecisionDataset:
    """Sharp axis-aligned rules buried inside heavy Gaussian distractors (RF home turf)."""
    rng = np.random.default_rng(seed)
    x_inf = rng.normal(0.0, 1.0, size=(n_samples, 4))
    rule_a = (x_inf[:, 0] > 0.35) & (x_inf[:, 1] < 0.25)
    rule_b = (x_inf[:, 2] < -0.45) & (x_inf[:, 3] > -0.10)
    rule_c = (x_inf[:, 0] < -0.8) & (x_inf[:, 2] > 0.6)
    y = (rule_a ^ rule_b | rule_c).astype(np.int64)
    # 3% label noise
    flip = rng.random(n_samples) < 0.03
    y[flip] = 1 - y[flip]

    x_noise = rng.normal(0.0, 1.0, size=(n_samples, n_noise))
    X = np.hstack([x_inf, x_noise])
    X_tr, y_tr, X_te, y_te = _split(X, y, 0.25, rng)
    return DecisionDataset(
        name="axis_noise_trap",
        description="Sharp discontinuous axis rules + 30 noise distractors",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        n_informative=4,
        n_noise=n_noise,
    )


def make_oblique_xor_noise(
    n_samples: int = 2400, n_noise: int = 25, seed: int = 43
) -> DecisionDataset:
    """Rotated oblique XOR + threshold interactions + 25 distractors.

    Axis-aligned trees require deep jagged splits; vanilla MLPs overfit distractors.
    """
    rng = np.random.default_rng(seed)
    x_inf = rng.normal(0.0, 1.0, size=(n_samples, 4))
    u1 = 0.72 * x_inf[:, 0] - 0.69 * x_inf[:, 1] + 0.35 * x_inf[:, 2]
    u2 = 0.64 * x_inf[:, 1] + 0.58 * x_inf[:, 2] - 0.50 * x_inf[:, 3]
    u3 = 0.50 * x_inf[:, 0] + 0.50 * x_inf[:, 1] - 0.50 * x_inf[:, 2] - 0.50 * x_inf[:, 3]

    # Sharp oblique parity + linear guard
    y = (((u1 * u2) > 0.0) ^ (u3 > 0.85)).astype(np.int64)
    flip = rng.random(n_samples) < 0.02
    y[flip] = 1 - y[flip]

    x_noise = rng.normal(0.0, 1.0, size=(n_samples, n_noise))
    X = np.hstack([x_inf, x_noise])
    X_tr, y_tr, X_te, y_te = _split(X, y, 0.25, rng)
    return DecisionDataset(
        name="oblique_xor_noise",
        description="Rotated oblique XOR boundary + 25 noise distractors",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        n_informative=4,
        n_noise=n_noise,
    )


def make_variable_difficulty(
    n_samples: int = 2400, n_noise: int = 20, seed: int = 44
) -> DecisionDataset:
    """3-class task mixing obvious high-margin cases with subtle oblique boundary cases."""
    rng = np.random.default_rng(seed)
    x_inf = rng.normal(0.0, 1.0, size=(n_samples, 5))

    s0 = 1.1 * x_inf[:, 0] - 0.9 * x_inf[:, 1] + 0.7 * (x_inf[:, 2] * x_inf[:, 3])
    s1 = -0.8 * x_inf[:, 0] + 1.2 * x_inf[:, 2] - 0.6 * np.abs(x_inf[:, 4])
    s2 = 0.9 * x_inf[:, 1] - 0.7 * x_inf[:, 3] + 0.85 * x_inf[:, 4]
    scores = np.stack([s0, s1, s2], axis=1)
    y = np.argmax(scores, axis=1).astype(np.int64)

    x_noise = rng.normal(0.0, 1.0, size=(n_samples, n_noise))
    X = np.hstack([x_inf, x_noise])
    X_tr, y_tr, X_te, y_te = _split(X, y, 0.25, rng)
    return DecisionDataset(
        name="variable_difficulty_3c",
        description="3-class mixed-margin oblique/nonlinear task + 20 distractors",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        n_informative=5,
        n_noise=n_noise,
    )


def make_monotone_warped_rules(
    n_samples: int = 2400, n_noise: int = 25, seed: int = 45
) -> DecisionDataset:
    """Nonlinear monotone-warped oblique + axis conjunction rules + 25 distractors.

    Tests whether models preserve decision quality under severe monotonic feature
    skew (exp, sinh, cubic warps) that breaks standard Euclidean MLPs.
    """
    rng = np.random.default_rng(seed)
    z = rng.normal(0.0, 1.0, size=(n_samples, 4))
    u1 = 0.70 * z[:, 0] - 0.71 * z[:, 1]
    u2 = 0.65 * z[:, 2] + 0.76 * z[:, 3]
    y = (((u1 > 0.20) & (u2 < 0.35)) ^ ((z[:, 0] < -0.55) & (z[:, 3] > 0.25))).astype(
        np.int64
    )
    flip = rng.random(n_samples) < 0.02
    y[flip] = 1 - y[flip]

    x_warped = np.column_stack(
        [
            np.exp(np.clip(1.3 * z[:, 0], -5.0, 5.0)),
            np.sinh(np.clip(1.2 * z[:, 1], -4.0, 4.0)),
            z[:, 2] ** 3,
            np.exp(np.clip(0.9 * z[:, 3], -5.0, 5.0)) + 2.0 * z[:, 3],
        ]
    )
    x_noise = np.exp(np.clip(rng.normal(0.0, 1.1, size=(n_samples, n_noise)), -4.0, 4.0))
    X = np.hstack([x_warped, x_noise])
    X_tr, y_tr, X_te, y_te = _split(X, y, 0.25, rng)
    return DecisionDataset(
        name="monotone_warped_rules",
        description="Skewed monotone-warped oblique/axis conjunctions + 25 warped distractors",
        X_train=X_tr,
        y_train=y_tr,
        X_test=X_te,
        y_test=y_te,
        n_informative=4,
        n_noise=n_noise,
    )


def load_all_benchmarks() -> list[DecisionDataset]:
    return [
        make_axis_noise_trap(),
        make_oblique_xor_noise(),
        make_variable_difficulty(),
        make_monotone_warped_rules(),
    ]
