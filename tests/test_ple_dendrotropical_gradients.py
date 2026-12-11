"""Finite-difference gradient checks for PLEDendroTropical (full and ablated modes)."""

from __future__ import annotations

import numpy as np

from neuro_decision.legacy.ple_dendrotropical import (
    PLEDendroTropical,
    QuantilePLEEncoder,
    _softmax,
)


def _compute_loss(
    model: PLEDendroTropical,
    X_enc: np.ndarray,
    Y_oh: np.ndarray,
    tau_g: float,
    tau_c: float,
    tau_t: float,
) -> float:
    cache = model._forward(X_enc, tau_g, tau_c, tau_t)
    probs = _softmax(cache["logits"], axis=-1)
    ce = -np.mean(np.sum(Y_oh[None, :, :] * np.log(np.clip(probs, 1e-12, 1.0)), axis=-1))

    p = model.params_
    eps_l1 = 1e-8
    loss = float(ce)
    if model.use_global_gate:
        loss += model.gate_l1 * float(np.mean(cache["g"]))
    if model.use_tropical:
        loss += 0.5 * model.weight_decay * float(np.sum(p["W_pos"] ** 2) + np.sum(p["W_neg"] ** 2))
    else:
        loss += 0.5 * model.weight_decay * float(np.sum(p["W_lin"] ** 2))

    loss += 0.5 * model.weight_decay * float(np.sum(p["U1"] ** 2))
    loss += model.branch_l1 * float(np.mean(np.sqrt(p["U1"] ** 2 + eps_l1)))
    if model.use_conjunction:
        loss += 0.5 * model.weight_decay * float(np.sum(p["U2"] ** 2))
        loss += model.branch_l1 * float(np.mean(np.sqrt(p["U2"] ** 2 + eps_l1)))
    return loss


def _check_config(label: str, **kwargs: object) -> None:
    rng = np.random.default_rng(77)
    p_ch = 3 if kwargs.get("use_ple", True) else 1
    X_enc = rng.normal(size=(6, 4, p_ch))
    y = rng.integers(0, 3, size=6)
    Y_oh = np.eye(3, dtype=np.float64)[y]

    model = PLEDendroTropical(
        n_bins=2,
        n_members=kwargs.pop("n_members", 3),
        n_branches=4,
        n_tropical=2,
        gate_l1=0.12,
        branch_l1=0.05,
        weight_decay=1e-2,
        dtype=np.float64,
        seed=5,
        **kwargs,
    )
    model.n_features_ = 4
    model.n_channels_ = p_ch
    model.n_classes_ = 3
    model._init_params(d=4, p_ch=p_ch, c=3)

    tau_g, tau_c, tau_t = 0.6, 0.5, 0.4
    cache = model._forward(X_enc, tau_g, tau_c, tau_t)
    grads = model._backward(X_enc, Y_oh, cache, tau_g, tau_c)

    eps = 1e-6
    for name, arr in model.params_.items():
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = float(arr[idx])
            arr[idx] = orig + eps
            loss_p = _compute_loss(model, X_enc, Y_oh, tau_g, tau_c, tau_t)
            arr[idx] = orig - eps
            loss_m = _compute_loss(model, X_enc, Y_oh, tau_g, tau_c, tau_t)
            arr[idx] = orig

            num_grad = (loss_p - loss_m) / (2.0 * eps)
            ana_grad = float(grads[name][idx])
            assert np.isclose(num_grad, ana_grad, rtol=1e-4, atol=1e-6), (
                f"[{label}] Gradient mismatch on {name}{idx}: num={num_grad:.6e}, ana={ana_grad:.6e}"
            )
            it.iternext()


def test_ple_dendrotropical_gradients() -> None:
    _check_config("full")
    _check_config("no_ple", use_ple=False)
    _check_config("no_global_gate", use_global_gate=False)
    _check_config("no_div_gate", use_div_gate=False)
    _check_config("no_conjunction", use_conjunction=False)
    _check_config("no_tropical", use_tropical=False)
    _check_config("single_member", n_members=1)


def test_rankgauss_monotone_invariance() -> None:
    rng = np.random.default_rng(11)
    X = rng.normal(size=(400, 3))
    X_warp = np.column_stack([np.exp(X[:, 0]), np.sinh(X[:, 1]), X[:, 2] ** 3])

    enc_raw = QuantilePLEEncoder(n_bins=6, use_rankgauss=True, dtype=np.float64).fit(X)
    enc_warp = QuantilePLEEncoder(n_bins=6, use_rankgauss=True, dtype=np.float64).fit(X_warp)

    z_raw = enc_raw.transform(X)
    z_warp = enc_warp.transform(X_warp)
    # Empirical quantile ranks match closely under strictly increasing transforms
    corr = float(np.corrcoef(z_raw[:, :, 0].ravel(), z_warp[:, :, 0].ravel())[0, 1])
    assert corr > 0.999, f"Expected near-exact RankGauss monotone invariance, got r={corr:.5f}"


if __name__ == "__main__":
    test_ple_dendrotropical_gradients()
    test_rankgauss_monotone_invariance()
    print("OK: all gradients and RankGauss monotone invariance verified.")
