"""PLE-DendroTropical (v0.2): Quantile PLE + Go/NoGo + DNOF Diversity + Dendritic Conjunctions + Sparse Tropical Margin + TabM BatchEnsemble.

Supports clean component switches for leave-one-out causal ablation:
- use_ple: Empirical quantile + Piecewise Linear Encoding vs. standardized raw scalars
- use_global_gate: Basal Ganglia Go/NoGo sparse feature gate vs. fixed ones
- use_div_gate: DNOF-style per-member diverse feature gates vs. fixed ones
- use_conjunction: Dendritic product (p1 * p2) vs. single sigmoid subunit (p1)
- use_tropical: Sparse Tropical Rational Margin (smax - smax) vs. linear readout
- n_members: TabM BatchEnsemble heads (M=4 vs. M=1 single head)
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


def _norm_ppf(p: np.ndarray) -> np.ndarray:
    """Acklam rational approximation to standard normal inverse CDF (max err < 1.2e-9)."""
    p = np.clip(np.asarray(p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    a = np.array(
        [
            -3.969683028665376e01,
            2.209460984245205e02,
            -2.759285104469687e02,
            1.383577518672690e02,
            -3.066479806614716e01,
            2.506628277459239e00,
        ]
    )
    b = np.array(
        [
            -5.447609879822406e01,
            1.615858368580409e02,
            -1.556989798598866e02,
            6.680131188771972e01,
            -1.328068155288572e01,
        ]
    )
    c = np.array(
        [
            -7.784894002430293e-03,
            -3.223964580411365e-01,
            -2.400758277161838e00,
            -2.549732539343734e00,
            4.374664141464968e00,
            2.938163982698783e00,
        ]
    )
    d = np.array(
        [
            7.784695709041462e-03,
            3.224671290700398e-01,
            2.445134137142996e00,
            3.754408661907416e00,
        ]
    )
    p_low, p_high = 0.02425, 1.0 - 0.02425
    x = np.empty_like(p)

    lo = p < p_low
    if np.any(lo):
        q = np.sqrt(-2.0 * np.log(p[lo]))
        x[lo] = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )

    mid = (~lo) & (p <= p_high)
    if np.any(mid):
        q = p[mid] - 0.5
        r = q * q
        x[mid] = (
            (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q
        ) / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0)

    hi = p > p_high
    if np.any(hi):
        q = np.sqrt(-2.0 * np.log(1.0 - p[hi]))
        x[hi] = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / (
            (((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0
        )
    return x


class QuantilePLEEncoder:
    """Empirical CDF quantile map followed by Piecewise Linear Encoding (PLE).

    Strictly invariant to any monotone increasing per-feature transformation.
    When use_rankgauss=True, replaces centered uniform rank (2u - 1) with
    RankGauss Phi^{-1}(u), preserving both monotone invariance and Gaussian
    linearity for oblique rules.
    """

    def __init__(
        self,
        n_bins: int = 6,
        n_quantiles: int = 128,
        use_rankgauss: bool = False,
        dtype: np.dtype = np.float32,
    ) -> None:
        self.n_bins = n_bins
        self.n_quantiles = n_quantiles
        self.use_rankgauss = use_rankgauss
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
        if self.use_rankgauss:
            eps = 0.5 / self.n_quantiles
            scalar = _norm_ppf(np.clip(u, eps, 1.0 - eps))[:, :, None]
        else:
            scalar = (2.0 * u - 1.0)[:, :, None]
        out = np.concatenate([scalar, ple], axis=2)  # (N, d, n_bins + 1)
        return out.astype(self.dtype, copy=False)


class StandardScalarEncoder:
    """Plain z-score standardization returning shape (N, d, 1) for PLE ablation."""

    def __init__(self, dtype: np.dtype = np.float32) -> None:
        self.dtype = np.dtype(dtype)
        self.mean_: np.ndarray | None = None
        self.std_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "StandardScalarEncoder":
        X = np.asarray(X, dtype=np.float64)
        self.mean_ = X.mean(axis=0)
        std = X.std(axis=0)
        self.std_ = np.where(std > 1e-8, std, 1.0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        z = (X - self.mean_) / self.std_
        return z[:, :, None].astype(self.dtype, copy=False)


class PLEDendroTropical:
    """v0.2 neuro-geometric decision architecture in pure NumPy with ablation flags."""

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
        use_ple: bool = True,
        use_rankgauss: bool = False,
        use_global_gate: bool = True,
        use_div_gate: bool = True,
        use_conjunction: bool = True,
        use_tropical: bool = True,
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
        self.use_ple = use_ple
        self.use_rankgauss = use_rankgauss
        self.use_global_gate = use_global_gate
        self.use_div_gate = use_div_gate
        self.use_conjunction = use_conjunction
        self.use_tropical = use_tropical
        self.dtype = np.dtype(dtype)
        self.seed = seed

        self.encoder_: QuantilePLEEncoder | StandardScalarEncoder | None = None
        self.n_features_: int = 0
        self.n_channels_: int = (n_bins + 1) if use_ple else 1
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

        params: dict[str, np.ndarray] = {
            "U1": rng.normal(0.0, scale_u, size=(dim, r)).astype(dt),
            "c1": rng.normal(0.0, 0.2, size=(m, r)).astype(dt),
            "s_m": (1.0 + rng.normal(0.0, 0.15, size=(m, r))).astype(dt),
        }
        if self.use_global_gate:
            params["w_g"] = np.full(d, 0.35, dtype=dt)
        if self.use_div_gate:
            params["w_div"] = rng.normal(0.0, 0.45, size=(m, d)).astype(dt)
        if self.use_conjunction:
            params["U2"] = rng.normal(0.0, scale_u, size=(dim, r)).astype(dt)
            params["c2"] = rng.normal(0.0, 0.2, size=(m, r)).astype(dt)
        if self.use_tropical:
            params["W_pos"] = rng.normal(0.0, scale_w, size=(r, c * k)).astype(dt)
            params["b_pos"] = rng.normal(0.0, 0.05, size=(m, c, k)).astype(dt)
            params["W_neg"] = rng.normal(0.0, scale_w, size=(r, c * k)).astype(dt)
            params["b_neg"] = rng.normal(0.0, 0.05, size=(m, c, k)).astype(dt)
        else:
            params["W_lin"] = rng.normal(0.0, scale_w, size=(r, c)).astype(dt)
            params["b_lin"] = rng.normal(0.0, 0.05, size=(m, c)).astype(dt)
        self.params_ = params

    def _forward(
        self, X_enc: np.ndarray, tau_g: float, tau_c: float, tau_t: float
    ) -> dict[str, np.ndarray]:
        p = self.params_
        n, d, p_ch = X_enc.shape
        m = self.n_members
        c = self.n_classes_
        k = self.n_tropical
        dim = d * p_ch
        dt = self.dtype
        tg = dt.type(tau_g)
        tc = dt.type(tau_c)
        tt = dt.type(tau_t)

        g = _sigmoid(p["w_g"] / tg) if self.use_global_gate else np.ones(d, dtype=dt)
        d_m = (
            dt.type(2.0) * _sigmoid(p["w_div"])
            if self.use_div_gate
            else np.ones((m, d), dtype=dt)
        )
        G = g[None, :] * d_m  # (M, d)
        G_rep = np.repeat(G, p_ch, axis=1)  # (M, D)

        X_flat = X_enc.reshape(n, dim)
        Z_f = (G_rep[:, None, :] * X_flat[None, :, :]).reshape(m * n, dim)

        a1 = (Z_f @ p["U1"]).reshape(m, n, self.n_branches) + p["c1"][:, None, :]
        p1 = _sigmoid(a1 / tc)
        if self.use_conjunction:
            a2 = (Z_f @ p["U2"]).reshape(m, n, self.n_branches) + p["c2"][:, None, :]
            p2 = _sigmoid(a2 / tc)
            h0 = p1 * p2
        else:
            p2 = None
            h0 = p1

        h = h0 * p["s_m"][:, None, :]
        h_f = h.reshape(m * n, self.n_branches)

        cache: dict[str, np.ndarray] = {
            "g": g,
            "d_m": d_m,
            "X_flat": X_flat,
            "Z_f": Z_f,
            "p1": p1,
            "h0": h0,
            "h_f": h_f,
        }
        if p2 is not None:
            cache["p2"] = p2

        if self.use_tropical:
            u_pos = (h_f @ p["W_pos"]).reshape(m, n, c, k) + p["b_pos"][:, None, :, :]
            u_neg = (h_f @ p["W_neg"]).reshape(m, n, c, k) + p["b_neg"][:, None, :, :]
            smax_pos, w_pos = _smax_with_weights(u_pos, tt)
            smax_neg, w_neg = _smax_with_weights(u_neg, tt)
            logits = smax_pos - smax_neg
            cache["w_pos"] = w_pos
            cache["w_neg"] = w_neg
        else:
            logits = (h_f @ p["W_lin"]).reshape(m, n, c) + p["b_lin"][:, None, :]

        cache["logits"] = logits
        return cache

    def _backward(
        self,
        X_enc: np.ndarray,
        Y_oh: np.ndarray,
        cache: dict[str, np.ndarray],
        tau_g: float,
        tau_c: float,
    ) -> dict[str, np.ndarray]:
        p = self.params_
        n, d, p_ch = X_enc.shape
        m = self.n_members
        c = self.n_classes_
        k = self.n_tropical
        r = self.n_branches
        dim = d * p_ch
        dt = self.dtype
        tg = dt.type(tau_g)
        tc = dt.type(tau_c)
        wd = dt.type(self.weight_decay)

        grads: dict[str, np.ndarray] = {}
        probs = _softmax(cache["logits"], axis=-1)
        dlogits = (probs - Y_oh[None, :, :]) / dt.type(m * n)
        h_f = cache["h_f"]

        if self.use_tropical:
            du_pos = dlogits[:, :, :, None] * cache["w_pos"]
            du_neg = -dlogits[:, :, :, None] * cache["w_neg"]
            grads["b_pos"] = np.sum(du_pos, axis=1)
            grads["b_neg"] = np.sum(du_neg, axis=1)
            du_pos_f = du_pos.reshape(m * n, c * k)
            du_neg_f = du_neg.reshape(m * n, c * k)
            grads["W_pos"] = h_f.T @ du_pos_f + wd * p["W_pos"]
            grads["W_neg"] = h_f.T @ du_neg_f + wd * p["W_neg"]
            dh = (du_pos_f @ p["W_pos"].T + du_neg_f @ p["W_neg"].T).reshape(m, n, r)
        else:
            grads["b_lin"] = np.sum(dlogits, axis=1)
            dlogits_f = dlogits.reshape(m * n, c)
            grads["W_lin"] = h_f.T @ dlogits_f + wd * p["W_lin"]
            dh = (dlogits_f @ p["W_lin"].T).reshape(m, n, r)

        grads["s_m"] = np.sum(dh * cache["h0"], axis=1)
        dh0 = dh * p["s_m"][:, None, :]

        p1 = cache["p1"]
        Z_f = cache["Z_f"]
        eps_l1 = dt.type(1e-8)
        u1 = p["U1"]
        b_coef = dt.type(self.branch_l1 / u1.size)

        if self.use_conjunction:
            p2 = cache["p2"]
            da1 = dh0 * p2 * p1 * (dt.type(1.0) - p1) / tc
            da2 = dh0 * p1 * p2 * (dt.type(1.0) - p2) / tc
            grads["c1"] = np.sum(da1, axis=1)
            grads["c2"] = np.sum(da2, axis=1)
            da1_f = da1.reshape(m * n, r)
            da2_f = da2.reshape(m * n, r)
            u2 = p["U2"]
            grads["U1"] = Z_f.T @ da1_f + wd * u1 + b_coef * (u1 / np.sqrt(u1 * u1 + eps_l1))
            grads["U2"] = Z_f.T @ da2_f + wd * u2 + b_coef * (u2 / np.sqrt(u2 * u2 + eps_l1))
            dZ_3d = (da1_f @ u1.T + da2_f @ u2.T).reshape(m, n, dim)
        else:
            da1 = dh0 * p1 * (dt.type(1.0) - p1) / tc
            grads["c1"] = np.sum(da1, axis=1)
            da1_f = da1.reshape(m * n, r)
            grads["U1"] = Z_f.T @ da1_f + wd * u1 + b_coef * (u1 / np.sqrt(u1 * u1 + eps_l1))
            dZ_3d = (da1_f @ u1.T).reshape(m, n, dim)

        if self.use_global_gate or self.use_div_gate:
            dG_flat = np.einsum("mnd,nd->md", dZ_3d, cache["X_flat"])
            dG = dG_flat.reshape(m, d, p_ch).sum(axis=2)
            g = cache["g"]
            d_m = cache["d_m"]
            if self.use_global_gate:
                dg = np.sum(dG * d_m, axis=0) + dt.type(self.gate_l1 / d)
                grads["w_g"] = dg * g * (dt.type(1.0) - g) / tg
            if self.use_div_gate:
                dd_m = dG * g[None, :]
                grads["w_div"] = dd_m * d_m * (dt.type(1.0) - dt.type(0.5) * d_m)

        return grads

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PLEDendroTropical":
        X = np.asarray(X, dtype=np.float64)
        y = np.asarray(y, dtype=np.int64)
        if self.use_ple:
            self.encoder_ = QuantilePLEEncoder(
                n_bins=self.n_bins,
                use_rankgauss=self.use_rankgauss,
                dtype=self.dtype,
            ).fit(X)
        else:
            self.encoder_ = StandardScalarEncoder(dtype=self.dtype).fit(X)
        X_enc = self.encoder_.transform(X)

        n, d, p_ch = X_enc.shape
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
                xb = X_enc[idx]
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
        X_enc = self.encoder_.transform(X)
        cache = self._forward(X_enc, self.tau_gate_, self.tau_conj_, self.tau_trop_)
        member_probs = _softmax(cache["logits"], axis=-1)
        return np.mean(member_probs, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.argmax(self.predict_proba(X), axis=1)

    def feature_gates(self) -> np.ndarray:
        """Return learned global Go/NoGo feature gate values in [0, 1]."""
        if not self.use_global_gate:
            return np.ones(self.n_features_, dtype=self.dtype)
        return _sigmoid(self.params_["w_g"] / self.dtype.type(self.tau_gate_))


class DendroGateNet(PLEDendroTropical):
    """Ablation-pruned v0.2.1 architecture: RankGauss-PLE + Go/NoGo + DNOF + Dendritic AND + TabM + Linear head.

    Drops the tropical rational head (dead weight in ablation) and upgrades the
    scalar channel from uniform rank (2u - 1) to RankGauss Phi^{-1}(u).
    """

    def __init__(self, **kwargs: object) -> None:
        kwargs.setdefault("use_ple", True)
        kwargs.setdefault("use_rankgauss", True)
        kwargs.setdefault("use_global_gate", True)
        kwargs.setdefault("use_div_gate", True)
        kwargs.setdefault("use_conjunction", True)
        kwargs.setdefault("use_tropical", False)
        super().__init__(**kwargs)
