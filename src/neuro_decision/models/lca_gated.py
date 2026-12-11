"""Striatal-Gated Leaky Competing Accumulator (SG-LCA) in pure NumPy.

Combines three neuroscience-inspired decision primitives:
1. Basal Ganglia Go/NoGo inhibitory feature gate (suppresses distractor columns).
2. Temperature-annealed sharp oblique conditional routing (breaks smooth spectral bias).
3. Top-down predictive-error Leaky Competing Accumulator (deliberative early exit).
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -40.0, 40.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=1, keepdims=True)


class StriatalGatedLCA:
    """Pure-NumPy prototype of a striatal-gated deliberative decision unit."""

    def __init__(
        self,
        n_experts: int = 48,
        n_steps: int = 6,
        epochs: int = 120,
        batch_size: int = 64,
        lr: float = 0.015,
        gate_l1: float = 0.12,
        weight_decay: float = 1e-4,
        tau_gate_start: float = 1.0,
        tau_gate_end: float = 0.22,
        tau_route_start: float = 1.0,
        tau_route_end: float = 0.20,
        exit_margin: float = 2.4,
        seed: int = 0,
    ) -> None:
        self.n_experts = n_experts
        self.n_steps = n_steps
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.gate_l1 = gate_l1
        self.weight_decay = weight_decay
        self.tau_gate_start = tau_gate_start
        self.tau_gate_end = tau_gate_end
        self.tau_route_start = tau_route_start
        self.tau_route_end = tau_route_end
        self.exit_margin = exit_margin
        self.seed = seed

        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None
        self.n_classes_: int = 0
        self.params_: dict[str, np.ndarray] = {}
        self.tau_gate_: float = tau_gate_end
        self.tau_route_: float = tau_route_end

    def _init_params(self, d: int, c: int) -> None:
        rng = np.random.default_rng(self.seed)
        k = self.n_experts
        scale_in = np.sqrt(2.0 / max(d, 1))
        scale_k = np.sqrt(2.0 / max(k, 1))
        self.params_ = {
            "w_g": np.full(d, 0.35, dtype=np.float64),
            "U": rng.normal(0.0, scale_in, size=(d, k)),
            "c": np.zeros(k, dtype=np.float64),
            "V": rng.normal(0.0, scale_in, size=(d, k)),
            "b_v": rng.normal(0.0, 0.1, size=k),
            "W_e": rng.normal(0.0, scale_k, size=(k, c)),
            "b_e": np.zeros(c, dtype=np.float64),
            "W_td": rng.normal(0.0, 0.15 / np.sqrt(max(c, 1)), size=(c, k)),
            "psi_leak": np.array(-1.1, dtype=np.float64),
            "psi_inh": np.array(-0.8, dtype=np.float64),
            "psi_scale": np.array(0.5, dtype=np.float64),
        }

    def _dynamics_scalars(self) -> tuple[float, float, float]:
        p = self.params_
        leak = 0.05 + 0.90 * float(_sigmoid(p["psi_leak"]))
        inh = 0.45 * float(_sigmoid(p["psi_inh"]))
        s_out = 1.0 + float(_softplus(p["psi_scale"]))
        return leak, inh, s_out

    def _forward(
        self, X: np.ndarray, tau_g: float, tau_r: float
    ) -> dict[str, object]:
        p = self.params_
        n, _ = X.shape
        c = self.n_classes_
        eta = 0.55

        g = _sigmoid(p["w_g"] / tau_g)
        x_tilde = X * g

        s_r = (x_tilde @ p["U"] + p["c"]) / tau_r
        r = _sigmoid(s_r)
        v = x_tilde @ p["V"] + p["b_v"]
        h = r * v

        leak, inh, s_out = self._dynamics_scalars()
        eye = np.eye(c, dtype=np.float64)
        M = (1.0 - leak) * eye - inh * (np.ones((c, c), dtype=np.float64) - eye)

        a_hist = [np.zeros((n, c), dtype=np.float64)]
        z_hist: list[np.ndarray] = []
        err_hist: list[np.ndarray] = []
        logits_hist: list[np.ndarray] = []

        for _ in range(self.n_steps):
            a_prev = a_hist[-1]
            err = h - a_prev @ p["W_td"]
            ev = err @ p["W_e"] + p["b_e"]
            z = a_prev @ M + eta * ev
            a = _softplus(z)
            logits = s_out * a

            err_hist.append(err)
            z_hist.append(z)
            a_hist.append(a)
            logits_hist.append(logits)

        return {
            "g": g,
            "x_tilde": x_tilde,
            "r": r,
            "v": v,
            "h": h,
            "M": M,
            "eta": eta,
            "s_out": s_out,
            "a_hist": a_hist,
            "z_hist": z_hist,
            "err_hist": err_hist,
            "logits_hist": logits_hist,
        }

    def _backward(
        self,
        X: np.ndarray,
        Y_onehot: np.ndarray,
        cache: dict[str, object],
        tau_g: float,
        tau_r: float,
    ) -> dict[str, np.ndarray]:
        p = self.params_
        n, d = X.shape
        c = self.n_classes_
        eta = float(cache["eta"])
        s_out = float(cache["s_out"])
        M = cache["M"]
        g = cache["g"]
        x_tilde = cache["x_tilde"]
        r = cache["r"]
        v = cache["v"]
        a_hist = cache["a_hist"]
        z_hist = cache["z_hist"]
        err_hist = cache["err_hist"]
        logits_hist = cache["logits_hist"]

        step_weights = np.arange(1, self.n_steps + 1, dtype=np.float64)
        step_weights /= np.sum(step_weights)

        dh = np.zeros_like(cache["h"])
        dW_e = np.zeros_like(p["W_e"])
        db_e = np.zeros_like(p["b_e"])
        dW_td = np.zeros_like(p["W_td"])
        dM = np.zeros_like(M)
        ds_out = 0.0
        da_next = np.zeros((n, c), dtype=np.float64)

        for t in range(self.n_steps - 1, -1, -1):
            probs = _softmax(logits_hist[t])
            dlogits = step_weights[t] * (probs - Y_onehot) / n
            a_curr = a_hist[t + 1]
            a_prev = a_hist[t]

            ds_out += float(np.sum(dlogits * a_curr))
            da = da_next + s_out * dlogits
            dz = da * _sigmoid(z_hist[t])
            dev = eta * dz

            dM += a_prev.T @ dz
            da_prev = dz @ M.T

            dW_e += err_hist[t].T @ dev
            db_e += np.sum(dev, axis=0)
            derr = dev @ p["W_e"].T

            dh += derr
            dW_td -= a_prev.T @ derr
            da_prev -= derr @ p["W_td"].T
            da_next = da_prev

        eye = np.eye(c, dtype=np.float64)
        sig_leak = float(_sigmoid(p["psi_leak"]))
        sig_inh = float(_sigmoid(p["psi_inh"]))
        d_leak = -float(np.trace(dM))
        d_inh = -float(np.sum(dM * (1.0 - eye)))
        dpsi_leak = np.array(d_leak * 0.90 * sig_leak * (1.0 - sig_leak))
        dpsi_inh = np.array(d_inh * 0.45 * sig_inh * (1.0 - sig_inh))
        dpsi_scale = np.array(ds_out * float(_sigmoid(p["psi_scale"])))

        dr = dh * v
        dv = dh * r
        ds_r = dr * r * (1.0 - r) / tau_r

        dU = x_tilde.T @ ds_r + self.weight_decay * p["U"]
        dc = np.sum(ds_r, axis=0)
        dV = x_tilde.T @ dv + self.weight_decay * p["V"]
        db_v = np.sum(dv, axis=0)

        dx_tilde = ds_r @ p["U"].T + dv @ p["V"].T
        dg = np.sum(dx_tilde * X, axis=0) + (self.gate_l1 / d)
        dw_g = dg * g * (1.0 - g) / tau_g

        dW_e += self.weight_decay * p["W_e"]
        dW_td += self.weight_decay * p["W_td"]

        return {
            "w_g": dw_g,
            "U": dU,
            "c": dc,
            "V": dV,
            "b_v": db_v,
            "W_e": dW_e,
            "b_e": db_e,
            "W_td": dW_td,
            "psi_leak": dpsi_leak,
            "psi_inh": dpsi_inh,
            "psi_scale": dpsi_scale,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "StriatalGatedLCA":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.mean_ = X.mean(axis=0)
        self.std_ = np.where(X.std(axis=0) > 1e-8, X.std(axis=0), 1.0)
        Xs = (X - self.mean_) / self.std_

        n, d = Xs.shape
        self.n_classes_ = int(np.max(y)) + 1
        Y_oh = np.eye(self.n_classes_, dtype=np.float64)[y]

        self._init_params(d, self.n_classes_)
        rng = np.random.default_rng(self.seed + 17)

        m = {k: np.zeros_like(v) for k, v in self.params_.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params_.items()}
        step = 0
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            tau_g = self.tau_gate_start * ((self.tau_gate_end / self.tau_gate_start) ** frac)
            tau_r = self.tau_route_start * ((self.tau_route_end / self.tau_route_start) ** frac)
            lr_now = self.lr * (0.15 + 0.85 * 0.5 * (1.0 + np.cos(np.pi * frac)))

            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = Xs[idx]
                yb = Y_oh[idx]

                cache = self._forward(xb, tau_g, tau_r)
                grads = self._backward(xb, yb, cache, tau_g, tau_r)

                step += 1
                for key, grad in grads.items():
                    grad_clipped = np.clip(grad, -5.0, 5.0)
                    m[key] = beta1 * m[key] + (1.0 - beta1) * grad_clipped
                    v_adam[key] = beta2 * v_adam[key] + (1.0 - beta2) * (grad_clipped ** 2)
                    m_hat = m[key] / (1.0 - beta1 ** step)
                    v_hat = v_adam[key] / (1.0 - beta2 ** step)
                    self.params_[key] -= lr_now * m_hat / (np.sqrt(v_hat) + eps)

        self.tau_gate_ = self.tau_gate_end
        self.tau_route_ = self.tau_route_end
        return self

    def predict_with_steps(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return predicted classes and per-sample deliberation step counts."""
        Xs = (np.asarray(X, dtype=np.float64) - self.mean_) / self.std_
        cache = self._forward(Xs, self.tau_gate_, self.tau_route_)
        logits_hist = cache["logits_hist"]
        n = len(Xs)

        preds = np.zeros(n, dtype=np.int64)
        steps_used = np.full(n, self.n_steps, dtype=np.int64)
        decided = np.zeros(n, dtype=bool)

        for t, logits in enumerate(logits_hist, start=1):
            part = np.partition(logits, -2, axis=1)
            margin = part[:, -1] - part[:, -2]
            newly_decided = (~decided) & (margin >= self.exit_margin)
            if np.any(newly_decided):
                preds[newly_decided] = np.argmax(logits[newly_decided], axis=1)
                steps_used[newly_decided] = t
                decided |= newly_decided

        if np.any(~decided):
            preds[~decided] = np.argmax(logits_hist[-1][~decided], axis=1)
        return preds, steps_used

    def predict(self, X: np.ndarray) -> np.ndarray:
        preds, _ = self.predict_with_steps(X)
        return preds

    def feature_gates(self) -> np.ndarray:
        """Return learned Go/NoGo feature gate values in [0, 1]."""
        return _sigmoid(self.params_["w_g"] / self.tau_gate_)
