"""Finite-difference gradient check for StriatalGatedLCA BPTT."""

from __future__ import annotations

import numpy as np

from neuro_decision.legacy.lca_gated import StriatalGatedLCA, _softmax


def _compute_loss(
    model: StriatalGatedLCA,
    X: np.ndarray,
    Y_oh: np.ndarray,
    tau_g: float,
    tau_r: float,
) -> float:
    cache = model._forward(X, tau_g, tau_r)
    step_weights = np.arange(1, model.n_steps + 1, dtype=np.float64)
    step_weights /= np.sum(step_weights)
    loss = 0.0
    for t, logits in enumerate(cache["logits_hist"]):
        probs = _softmax(logits)
        ce = -np.mean(np.sum(Y_oh * np.log(np.clip(probs, 1e-12, 1.0)), axis=1))
        loss += step_weights[t] * ce
    loss += model.gate_l1 * float(np.mean(cache["g"]))
    p = model.params_
    loss += 0.5 * model.weight_decay * float(
        np.sum(p["U"] ** 2)
        + np.sum(p["V"] ** 2)
        + np.sum(p["W_e"] ** 2)
        + np.sum(p["W_td"] ** 2)
    )
    return float(loss)


def test_bptt_gradients_match_finite_diff() -> None:
    rng = np.random.default_rng(123)
    X = rng.normal(size=(8, 5))
    y = rng.integers(0, 3, size=8)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    model = StriatalGatedLCA(n_experts=6, n_steps=4, gate_l1=0.1, weight_decay=1e-2, seed=7)
    model.n_classes_ = 3
    model._init_params(d=5, c=3)

    tau_g, tau_r = 0.6, 0.5
    cache = model._forward(X, tau_g, tau_r)
    grads = model._backward(X, Y_oh, cache, tau_g, tau_r)

    eps = 1e-6
    for name, arr in model.params_.items():
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            loss_p = _compute_loss(model, X, Y_oh, tau_g, tau_r)
            arr[idx] = orig - eps
            loss_m = _compute_loss(model, X, Y_oh, tau_g, tau_r)
            arr[idx] = orig

            num_grad = (loss_p - loss_m) / (2.0 * eps)
            ana_grad = float(grads[name][idx])
            assert np.isclose(num_grad, ana_grad, rtol=1e-4, atol=1e-6), (
                f"Gradient mismatch on {name}{idx}: num={num_grad:.6e}, ana={ana_grad:.6e}"
            )
            it.iternext()


if __name__ == "__main__":
    test_bptt_gradients_match_finite_diff()
    print("OK: all BPTT analytical gradients match finite differences.")
