"""Finite-difference gradient check for PLEDendroTropical (v0.2)."""

from __future__ import annotations

import numpy as np

from neuro_decision.models.ple_dendrotropical import PLEDendroTropical, _softmax


def _compute_loss(
    model: PLEDendroTropical,
    X_ple: np.ndarray,
    Y_oh: np.ndarray,
    tau_g: float,
    tau_c: float,
    tau_t: float,
) -> float:
    cache = model._forward(X_ple, tau_g, tau_c, tau_t)
    probs = _softmax(cache["logits"], axis=-1)
    ce = -np.mean(np.sum(Y_oh[None, :, :] * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1))

    p = model.params_
    eps_l1 = 1e-8
    loss = float(ce) + model.gate_l1 * float(np.mean(cache["g"]))
    loss += 0.5 * model.weight_decay * float(
        np.sum(p["U1"] ** 2)
        + np.sum(p["U2"] ** 2)
        + np.sum(p["W_pos"] ** 2)
        + np.sum(p["W_neg"] ** 2)
    )
    loss += model.branch_l1 * float(
        np.mean(np.sqrt(p["U1"] ** 2 + eps_l1)) + np.mean(np.sqrt(p["U2"] ** 2 + eps_l1))
    )
    return loss


def test_ple_dendrotropical_gradients() -> None:
    rng = np.random.default_rng(77)
    X_ple = rng.normal(size=(6, 4, 3))
    y = rng.integers(0, 3, size=6)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    model = PLEDendroTropical(
        n_bins=2,
        n_members=3,
        n_branches=4,
        n_tropical=2,
        gate_l1=0.12,
        branch_l1=0.05,
        weight_decay=1e-2,
        dtype=np.float64,
        seed=5,
    )
    model.n_features_ = 4
    model.n_channels_ = 3
    model.n_classes_ = 3
    model._init_params(d=4, p_ch=3, c=3)

    tau_g, tau_c, tau_t = 0.6, 0.5, 0.4
    cache = model._forward(X_ple, tau_g, tau_c, tau_t)
    grads = model._backward(X_ple, Y_oh, cache, tau_g, tau_c)

    eps = 1e-6
    for name, arr in model.params_.items():
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            loss_p = _compute_loss(model, X_ple, Y_oh, tau_g, tau_c, tau_t)
            arr[idx] = orig - eps
            loss_m = _compute_loss(model, X_ple, Y_oh, tau_g, tau_c, tau_t)
            arr[idx] = orig

            num_grad = (loss_p - loss_m) / (2.0 * eps)
            ana_grad = float(grads[name][idx])
            assert np.isclose(num_grad, ana_grad, rtol=1e-4, atol=1e-6), (
                f"Gradient mismatch on {name}{idx}: num={num_grad:.6e}, ana={ana_grad:.6e}"
            )
            it.iternext()


if __name__ == "__main__":
    test_ple_dendrotropical_gradients()
    print("OK: all PLEDendroTropical v0.2 analytical gradients match finite differences.")
