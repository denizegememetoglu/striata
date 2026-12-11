"""PyTorch GPU port of DendroGateNet (ablation-pruned v0.2.1).

Architecture (every component validated via leave-one-out ablation):
1. RankGauss + Piecewise Linear Encoding (PLE) front-end:
   - Strictly invariant to monotone per-feature transforms (exp, sinh, x^3, logs)
   - Preserves Gaussian linearity for oblique rules via Phi^{-1}(u)
   - Exposes sharp local intervals via B-bin PLE ramps
   - Handles NaNs cleanly via training-fold median imputation + missing flags
2. Global Basal Ganglia Go/NoGo sparse feature gate (L1-regularized, annealed)
3. DNOF-inspired per-member diverse feature subspace gates (M parallel heads)
4. Annealed Dendritic multiplicative conjunctions (p1 * p2) with smooth L1
5. TabM rank-1 BatchEnsemble modulation + per-member CE loss + linear readout

Designed for fast batched GPU execution on Evren / Kaggle against GBDTs.
"""

from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class RankGaussPLEPreprocessor:
    """Fold-safe numerical preprocessor outputting (N, d_eff, n_bins + 1) float32 tensors.

    Appends binary missing-value indicator columns for any feature with NaNs in X_train.
    """

    def __init__(self, n_bins: int = 8, n_quantiles: int = 256) -> None:
        self.n_bins = n_bins
        self.n_quantiles = n_quantiles
        self.medians_: np.ndarray | None = None
        self.missing_cols_: np.ndarray | None = None
        self.q_grid_: np.ndarray | None = None
        self.q_vals_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "RankGaussPLEPreprocessor":
        X = np.asarray(X, dtype=np.float64)
        nan_mask = np.isnan(X)
        self.missing_cols_ = np.where(nan_mask.any(axis=0))[0]
        med = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med)

        X_imp = np.where(nan_mask, self.medians_[None, :], X)
        q_grid = np.linspace(0.0, 1.0, self.n_quantiles)
        self.q_grid_ = q_grid
        self.q_vals_ = np.quantile(X_imp, q_grid, axis=0)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        X = np.asarray(X, dtype=np.float64)
        nan_mask = np.isnan(X)
        X_imp = np.where(nan_mask, self.medians_[None, :], X)
        n, d = X_imp.shape

        u = np.empty((n, d), dtype=np.float64)
        for j in range(d):
            u[:, j] = np.interp(X_imp[:, j], self.q_vals_[:, j], self.q_grid_)

        b_idx = np.arange(self.n_bins, dtype=np.float64)[None, None, :]
        ple = np.clip(u[:, :, None] * self.n_bins - b_idx, 0.0, 1.0)

        eps = 0.5 / self.n_quantiles
        u_clip = np.clip(u, eps, 1.0 - eps)
        # Exact inverse normal CDF via torch.erfinv (vectorized, fast)
        rg = (
            math.sqrt(2.0)
            * torch.erfinv(torch.from_numpy(2.0 * u_clip - 1.0)).numpy()
        )[:, :, None]
        out = np.concatenate([rg, ple], axis=2)  # (N, d, n_bins + 1)

        if len(self.missing_cols_) > 0:
            miss_flags = nan_mask[:, self.missing_cols_].astype(np.float64)
            miss_pad = np.repeat(miss_flags[:, :, None], self.n_bins + 1, axis=2)
            out = np.concatenate([out, miss_pad], axis=1)

        return out.astype(np.float32, copy=False)


class _DendroGateModule(nn.Module):
    def __init__(
        self,
        n_features: int,
        n_channels: int,
        n_classes: int,
        n_members: int = 8,
        n_branches: int = 64,
    ) -> None:
        super().__init__()
        self.n_features = n_features
        self.n_channels = n_channels
        self.n_classes = n_classes
        self.n_members = n_members
        self.n_branches = n_branches
        dim = n_features * n_channels

        scale_u = math.sqrt(1.5 / max(dim, 1))
        scale_w = math.sqrt(1.5 / max(n_branches, 1))

        self.w_g = nn.Parameter(torch.full((n_features,), 0.35))
        self.w_div = nn.Parameter(torch.randn(n_members, n_features) * 0.45)

        self.U1 = nn.Parameter(torch.randn(dim, n_branches) * scale_u)
        self.c1 = nn.Parameter(torch.randn(n_members, n_branches) * 0.2)
        self.U2 = nn.Parameter(torch.randn(dim, n_branches) * scale_u)
        self.c2 = nn.Parameter(torch.randn(n_members, n_branches) * 0.2)

        self.s_m = nn.Parameter(1.0 + torch.randn(n_members, n_branches) * 0.15)
        self.W_lin = nn.Parameter(torch.randn(n_branches, n_classes) * scale_w)
        self.b_lin = nn.Parameter(torch.randn(n_members, n_classes) * 0.05)

    def forward(
        self, x_enc: torch.Tensor, tau_g: float, tau_c: float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # x_enc: (N, d, P)
        n, d, p_ch = x_enc.shape
        m = self.n_members
        dim = d * p_ch

        g = torch.sigmoid(self.w_g / tau_g)  # (d,)
        d_m = 2.0 * torch.sigmoid(self.w_div)  # (M, d)
        G = g.unsqueeze(0) * d_m  # (M, d)

        # Apply feature-level gates across all P PLE channels
        z = (x_enc.unsqueeze(0) * G.unsqueeze(1).unsqueeze(-1)).reshape(m * n, dim)

        a1 = (z @ self.U1).reshape(m, n, self.n_branches) + self.c1.unsqueeze(1)
        a2 = (z @ self.U2).reshape(m, n, self.n_branches) + self.c2.unsqueeze(1)
        p1 = torch.sigmoid(a1 / tau_c)
        p2 = torch.sigmoid(a2 / tau_c)

        h = (p1 * p2) * self.s_m.unsqueeze(1)  # (M, N, R)
        logits = (h.reshape(m * n, self.n_branches) @ self.W_lin).reshape(
            m, n, self.n_classes
        ) + self.b_lin.unsqueeze(1)
        return logits, g


class DendroGateNetTorch:
    """Scikit-learn-compatible PyTorch GPU wrapper for DendroGateNet (v0.2.1)."""

    def __init__(
        self,
        n_bins: int = 8,
        n_members: int = 8,
        n_branches: int = 64,
        epochs: int = 160,
        batch_size: int = 256,
        lr: float = 0.015,
        gate_l1: float = 0.08,
        branch_l1: float = 0.04,
        weight_decay: float = 1e-4,
        tau_gate_start: float = 1.0,
        tau_gate_end: float = 0.22,
        tau_conj_start: float = 1.0,
        tau_conj_end: float = 0.18,
        val_fraction: float = 0.15,
        patience: int = 25,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.n_bins = n_bins
        self.n_members = n_members
        self.n_branches = n_branches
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
        self.val_fraction = val_fraction
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.prep_: RankGaussPLEPreprocessor | None = None
        self.module_: _DendroGateModule | None = None
        self.classes_: np.ndarray | None = None
        self.best_tau_g_: float = tau_gate_end
        self.best_tau_c_: float = tau_conj_end

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DendroGateNetTorch":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        n_classes = len(self.classes_)
        n = len(X)

        rng = np.random.default_rng(self.seed + 101)
        perm = rng.permutation(n)
        use_val = self.val_fraction > 0.0 and n >= 200
        if use_val:
            n_val = max(int(n * self.val_fraction), 40)
            val_idx, tr_idx = perm[:n_val], perm[n_val:]
        else:
            tr_idx, val_idx = perm, np.array([], dtype=np.int64)

        self.prep_ = RankGaussPLEPreprocessor(n_bins=self.n_bins).fit(X[tr_idx])
        X_tr = torch.from_numpy(self.prep_.transform(X[tr_idx])).to(self.device)
        y_tr = torch.from_numpy(y_idx[tr_idx]).long().to(self.device)

        if use_val:
            X_val = torch.from_numpy(self.prep_.transform(X[val_idx])).to(self.device)
            y_val = torch.from_numpy(y_idx[val_idx]).long().to(self.device)

        _, d_eff, p_ch = X_tr.shape
        self.module_ = _DendroGateModule(
            n_features=d_eff,
            n_channels=p_ch,
            n_classes=n_classes,
            n_members=self.n_members,
            n_branches=self.n_branches,
        ).to(self.device)

        opt = torch.optim.AdamW(
            self.module_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        n_tr = len(tr_idx)
        bs = min(self.batch_size, n_tr)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        min_early_epoch = int(self.epochs * 0.45)

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            tau_g = self.tau_gate_start * ((self.tau_gate_end / self.tau_gate_start) ** frac)
            tau_c = self.tau_conj_start * ((self.tau_conj_end / self.tau_conj_start) ** frac)
            lr_now = self.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * frac)))
            for pg in opt.param_groups:
                pg["lr"] = lr_now

            self.module_.train()
            order = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                xb = X_tr[idx]
                yb = y_tr[idx]

                logits, g = self.module_(xb, tau_g, tau_c)
                # Per-member TabM cross-entropy loss
                m, bn, c = logits.shape
                ce = F.cross_entropy(
                    logits.reshape(m * bn, c), yb.unsqueeze(0).expand(m, bn).reshape(m * bn)
                )
                l1_gate = self.gate_l1 * g.mean()
                l1_branch = self.branch_l1 * (
                    torch.sqrt(self.module_.U1.square() + 1e-8).mean()
                    + torch.sqrt(self.module_.U2.square() + 1e-8).mean()
                )
                loss = ce + l1_gate + l1_branch

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module_.parameters(), 5.0)
                opt.step()

            if use_val and epoch >= min_early_epoch:
                self.module_.eval()
                with torch.no_grad():
                    v_logits, _ = self.module_(X_val, tau_g, tau_c)
                    v_probs = F.softmax(v_logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                    v_loss = float(F.nll_loss(v_probs.log(), y_val).item())
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.module_.state_dict().items()
                    }
                    self.best_tau_g_ = tau_g
                    self.best_tau_c_ = tau_c
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            self.module_.load_state_dict(
                {k: v.to(self.device) for k, v in best_state.items()}
            )
        else:
            self.best_tau_g_ = self.tau_gate_end
            self.best_tau_c_ = self.tau_conj_end
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.module_.eval()
        X_enc = torch.from_numpy(self.prep_.transform(X))
        probs_chunks = []
        bs = max(self.batch_size * 4, 1024)
        for start in range(0, len(X_enc), bs):
            xb = X_enc[start : start + bs].to(self.device)
            logits, _ = self.module_(xb, self.best_tau_g_, self.best_tau_c_)
            probs = F.softmax(logits, dim=-1).mean(dim=0).cpu().numpy()
            probs_chunks.append(probs)
        return np.vstack(probs_chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]

    @torch.no_grad()
    def feature_gates(self) -> np.ndarray:
        return torch.sigmoid(self.module_.w_g / self.best_tau_g_).cpu().numpy()
