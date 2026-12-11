"""PLE-DendroTropical (v0.2): Quantile PLE + Go/NoGo + DNOF Diversity + Dendritic Conjunctions + Sparse Tropical Margin + TabM BatchEnsemble.

Pure-NumPy vectorized prototype designed around five convergent principles:
1. Empirical quantile rank + Piecewise Linear Embeddings (PLE) for monotone-warp
   invariance and breaking neural spectral bias.
2. Global Basal Ganglia Go/NoGo sparse gate + DNOF-style per-member diverse
   feature subspace gating to suppress irrelevant distractors.
3. Sharp annealed dendritic sigmoid-product conjunctions (depth-2 oblique/axis AND).
4. Sparse Tropical Rational Margin (smax - smax) over conjunction atoms for exact
   DNF / XOR-of-conjunctions / polyhedral separation without tree branching.
5. TabM-style rank-1 BatchEnsemble trained with per-member cross-entropy losses.
"""

from __future__ import annotations

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _softmax(logits: np.ndarray, axis: int = -1) -> np.ndarray:
    shifted = logits - np.max(logits, axis=axis, keepdims=True)
    exp = np.exp(shifted)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def _smax_with_weights(u: np.ndarray, tau: float) -> tuple[np.ndarray, np.ndarray]:
    """Numerically stable smooth max tau * log(sum(exp(u / tau))) and its softmax gradient."""
    scaled = u / tau
    m = np.max(scaled, axis=-1, keepdims=True)
    exp = np.exp(scaled - m)
    denom = np.sum(exp, axis=-1, keepdims=True)
    weights = exp / denom
    val = tau * (m[..., 0] + np.log(denom[..., 0]))
    return val, weights


class QuantilePLEEncoder:
    """Empirical CDF quantile map followed by Piecewise Linear Encoding (PLE).

    Strictly invariant to any monotone increasing per-feature transformation.
    """

    def __init__(
        self, n_bins: int = 6, n_quantiles: int = 128, dtype: np.dtype = np.float32
    ) -> None:
        self.n_bins = n_bins
        self.n_quantiles = n_quantiles
        self.dtype = np.dtype(dtype)
        self.q_grid_: np.ndarray | None = None
        self.q_vals_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "QuantilePLEEncoder":
        X = np.asarray(X, dtype=np.float64)
        q_grid = np.linspace(0.0, 1.0, self.n_quantiles)
        self.q_grid_ = q_grid
        self.q_vals_ = np.quantile(X, q_grid, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        n, d = X.shape
        u = np.empty((n, d), dtype=np.float64)
        for j in range(d):
            u[:, j] = np.interp(X[:, j], self.q_vals_[:, j], self.q_grid_)

        b_idx = np.arange(self.n_bins, dtype=np.float64)[None, None, :]
        ple = np.clip(u[:, :, None] * self.n_bins - b_idx, 0.0, 1.0)
        centered = (2.0 * u - 1.0)[:, :, None]
        out = np.concatenate([centered, ple], axis=2)  # (N, d, n_bins + 1)
        return out.astype(self.dtype, copy=False)


class PLEDendroTropical:
    """v0.2 neuro-geometric decision architecture in pure NumPy."""

    def __init__(
        self,
        n_bins: int = 6,
        n_members: int = 4,
        n_branches: int = 40,
        n_tropical: int = 4,
        epochs: int = 110,
        batch_size: int = 128,
        lr: float = 0.02,
        gate_l1: float = 0.08,
        branch_l1: float = 0.06,
        weight_decay: float = 1e-4,
        tau_gate_start: float = 1.0,
        tau_gate_end: float = 0.22,
        tau_conj_start: float = 1.0,
        tau_conj_end: float = 0.18,
        tau_trop_start: float = 1.0,
        tau_trop_end: float = 0.25,
        dtype: np.dtype = np.float32,
        seed: int = 0,
    ) -> None:
        self.n_bins = n_bins
        self.n_members = n_members
        self.n_branches = n_branches
        self.n_tropical = n_tropical
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.gate_l1 = gate_l1
        self.branch_l1 = branch_l1
        self.weight_decay = weight_decay
        self.tau_gate_start = tau_gate_start
        self.tau_gate_end = tau_gate_end
        self.tau_conj_start = tau_conj_start
        self.tau_conj_end = tau_conj_end
        self.tau_trop_start = tau_trop_start
        self.tau_trop_end = tau_trop_end
        self.dtype = np.dtype(dtype)
        self.seed = seed

        self.encoder_: QuantilePLEEncoder | None = None
        self.n_features_: int = 0
        self.n_channels_: int = n_bins + 1
        self.n_classes_: int = 0
        self.params_: dict[str, np.ndarray] = {}
        self.tau_gate_: float = tau_gate_end
        self.tau_conj_: float = tau_conj_end
        self.tau_trop_: float = tau_trop_end

    def _init_params(self, d: int, p_ch: int, c: int) -> None:
        rng = np.random.default_rng(self.seed)
        m = self.n_members
        r = self.n_branches
        k = self.n_tropical
        dim = d * p_ch
        scale_u = np.sqrt(1.5 / max(dim, 1))
        scale_w = np.sqrt(1.5 / max(r, 1))
        dt = self.dtype

        self.params_ = {
            "w_g": np.full(d, 0.35, dtype=dt),
            "w_div": rng.normal(0.0, 0.45, size=(m, d)).astype(dt),
            "U1": rng.normal(0.0, scale_u, size=(dim, r)).astype(dt),
            "c1": rng.normal(0.0, 0.2, size=(m, r)).astype(dt),
            "U2": rng.normal(0.0, scale_u, size=(dim, r)).astype(dt),
            "c2": rng.normal(0.0, 0.2, size=(m, r)).astype(dt),
            "s_m": (1.0 + rng.normal(0.0, 0.15, size=(m, r))).astype(dt),
            "W_pos": rng.normal(0.0, scale_w, size=(r, c * k)).astype(dt),
            "b_pos": rng.normal(0.0, 0.05, size=(m, c, k)).astype(dt),
            "W_neg": rng.normal(0.0, scale_w, size=(r, c * k)).astype(dt),
            "b_neg": rng.normal(0.0, 0.05, size=(m, c, k)).astype(dt),
        }

    def _forward(
        self, X_ple: np.ndarray, tau_g: float, tau_c: float, tau_t: float
    ) -> dict[str, np.ndarray]:
        p = self.params_
        n, d, p_ch = X_ple.shape
        m = self.n_members
        c = self.n_classes_
        k = self.n_tropical
        dim = d * p_ch
        dt = self.dtype
        tg = dt.type(tau_g)
        tc = dt.type(tau_c)
        tt = dt.type(tau_t)

        g = _sigmoid(p["w_g"] / tg)  # (d,)
        d_m = dt.type(2.0) * _sigmoid(p["w_div"])  # (M, d)
        G = g[None, :] * d_m  # (M, d)
        G_rep = np.repeat(G, p_ch, axis=1)  # (M, D)

        X_flat = X_ple.reshape(n, dim)
        Z_f = (G_rep[:, None, :] * X_flat[None, :, :]).reshape(m * n, dim)

        a1 = (Z_f @ p["U1"]).reshape(m, n, self.n_branches) + p["c1"][:, None, :]
        a2 = (Z_f @ p["U2"]).reshape(m, n, self.n_branches) + p["c2"][:, None, :]
        p1 = _sigmoid(a1 / tc)
        p2 = _sigmoid(a2 / tc)

        h0 = p1 * p2
        h = h0 * p["s_m"][:, None, :]
        h_f = h.reshape(m * n, self.n_branches)

        u_pos = (h_f @ p["W_pos"]).reshape(m, n, c, k) + p["b_pos"][:, None, :, :]
        u_neg = (h_f @ p["W_neg"]).reshape(m, n, c, k) + p["b_neg"][:, None, :, :]

        smax_pos, w_pos = _smax_with_weights(u_pos, tt)
        smax_neg, w_neg = _smax_with_weights(u_neg, tt)
        logits = smax_pos - smax_neg  # (M, N, C)

        return {
            "g": g,
            "d_m": d_m,
            "X_flat": X_flat,
            "Z_f": Z_f,
            "p1": p1,
            "p2": p2,
            "h0": h0,
            "h_f": h_f,
            "w_pos": w_pos,
            "w_neg": w_neg,
            "logits": logits,
        }

    def _backward(
        self,
        X_ple: np.ndarray,
        Y_oh: np.ndarray,
        cache: dict[str, np.ndarray],
        tau_g: float,
        tau_c: float,
    ) -> dict[str, np.ndarray]:
        p = self.params_
        n, d, p_ch = X_ple.shape
        m = self.n_members
        c = self.n_classes_
        k = self.n_tropical
        r = self.n_branches
        dim = d * p_ch
        dt = self.dtype
        tg = dt.type(tau_g)
        tc = dt.type(tau_c)
        wd = dt.type(self.weight_decay)

        probs = _softmax(cache["logits"], axis=-1)
        dlogits = (probs - Y_oh[None, :, :]) / dt.type(m * n)

        du_pos = dlogits[:, :, :, None] * cache["w_pos"]
        du_neg = -dlogits[:, :, :, None] * cache["w_neg"]

        db_pos = np.sum(du_pos, axis=1)
        db_neg = np.sum(du_neg, axis=1)

        du_pos_f = du_pos.reshape(m * n, c * k)
        du_neg_f = du_neg.reshape(m * n, c * k)
        h_f = cache["h_f"]

        dW_pos = h_f.T @ du_pos_f + wd * p["W_pos"]
        dW_neg = h_f.T @ du_neg_f + wd * p["W_neg"]
        dh = (du_pos_f @ p["W_pos"].T + du_neg_f @ p["W_neg"].T).reshape(m, n, r)

        ds_m = np.sum(dh * cache["h0"], axis=1)
        dh0 = dh * p["s_m"][:, None, :]

        p1 = cache["p1"]
        p2 = cache["p2"]
        da1 = dh0 * p2 * p1 * (dt.type(1.0) - p1) / tc
        da2 = dh0 * p1 * p2 * (dt.type(1.0) - p2) / tc

        dc1 = np.sum(da1, axis=1)
        dc2 = np.sum(da2, axis=1)

        da1_f = da1.reshape(m * n, r)
        da2_f = da2.reshape(m * n, r)
        Z_f = cache["Z_f"]

        eps_l1 = dt.type(1e-8)
        u1 = p["U1"]
        u2 = p["U2"]
        b_coef = dt.type(self.branch_l1 / u1.size)
        dU1 = Z_f.T @ da1_f + wd * u1 + b_coef * (u1 / np.sqrt(u1 * u1 + eps_l1))
        dU2 = Z_f.T @ da2_f + wd * u2 + b_coef * (u2 / np.sqrt(u2 * u2 + eps_l1))

        dZ_3d = (da1_f @ u1.T + da2_f @ u2.T).reshape(m, n, dim)
        dG_flat = np.einsum("mnd,nd->md", dZ_3d, cache["X_flat"])
        dG = dG_flat.reshape(m, d, p_ch).sum(axis=2)

        g = cache["g"]
        d_m = cache["d_m"]
        dg = np.sum(dG * d_m, axis=0) + dt.type(self.gate_l1 / d)
        dw_g = dg * g * (dt.type(1.0) - g) / tg

        dd_m = dG * g[None, :]
        dw_div = dd_m * d_m * (dt.type(1.0) - dt.type(0.5) * d_m)

        return {
            "w_g": dw_g,
            "w_div": dw_div,
            "U1": dU1,
            "c1": dc1,
            "U2": dU2,
            "c2": dc2,
            "s_m": ds_m,
            "W_pos": dW_pos,
            "b_pos": db_pos,
            "W_neg": dW_neg,
            "b_neg": db_neg,
        }

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLEDendroTropical":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        self.encoder_ = QuantilePLEEncoder(n_bins=self.n_bins, dtype=self.dtype).fit(X)
        X_ple = self.encoder_.transform(X)

        n, d, p_ch = X_ple.shape
        self.n_features_ = d
        self.n_channels_ = p_ch
        self.n_classes_ = int(np.max(y)) + 1
        dt = self.dtype
        Y_oh = np.eye(self.n_classes_, dtype=dt)[y]

        self._init_params(d, p_ch, self.n_classes_)
        rng = np.random.default_rng(self.seed + 31)

        m_adam = {k: np.zeros_like(v) for k, v in self.params_.items()}
        v_adam = {k: np.zeros_like(v) for k, v in self.params_.items()}
        step = 0
        b1, b2, eps = dt.type(0.9), dt.type(0.999), dt.type(1e-8)

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            tau_g = self.tau_gate_start * ((self.tau_gate_end / self.tau_gate_start) ** frac)
            tau_c = self.tau_conj_start * ((self.tau_conj_end / self.tau_conj_start) ** frac)
            tau_t = self.tau_trop_start * ((self.tau_trop_end / self.tau_trop_start) ** frac)
            lr_now = dt.type(
                self.lr * (0.12 + 0.88 * 0.5 * (1.0 + np.cos(np.pi * frac)))
            )

            perm = rng.permutation(n)
            for start in range(0, n, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = X_ple[idx]
                yb = Y_oh[idx]

                cache = self._forward(xb, tau_g, tau_c, tau_t)
                grads = self._backward(xb, yb, cache, tau_g, tau_c)

                step += 1
                bc1 = dt.type(1.0 - 0.9 ** step)
                bc2 = dt.type(1.0 - 0.999 ** step)
                for key, grad in grads.items():
                    gc = np.clip(grad, -5.0, 5.0)
                    m_adam[key] = b1 * m_adam[key] + (dt.type(1.0) - b1) * gc
                    v_adam[key] = b2 * v_adam[key] + (dt.type(1.0) - b2) * (gc * gc)
                    self.params_[key] -= (
                        lr_now * (m_adam[key] / bc1) / (np.sqrt(v_adam[key] / bc2) + eps)
                    )

        self.tau_gate_ = self.tau_gate_end
        self.tau_conj_ = self.tau_conj_end
        self.tau_trop_ = self.tau_trop_end
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_ple = self.encoder_.transform(X)
        cache = self._forward(X_ple, self.tau_gate_, self.tau_conj_, self.tau_trop_)
        member_probs = _softmax(cache["logits"], axis=-1)
        return np.mean(member_probs, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def feature_gates(self) -> np.ndarray:
        """Return learned global Go/NoGo feature gate values in [0, 1]."""
        return _sigmoid(self.params_["w_g"] / self.dtype.type(self.tau_gate_))
