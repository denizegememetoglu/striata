"""PyTorch GPU implementations of DendroGateNet v0.2.1 and v0.3.

v0.3 directly fixes every failure mode exposed by the 23-dataset Kaggle Run 1
and Audit 10:
1. Audit 10 bugfixes:
   - Binary / OHE columns stay compact (1 channel) instead of exploding 9x in PLE.
   - Missingness flags are created BEFORE median imputation (NaNs preserved in).
   - Internal early-stopping validation split is stratified.
2. Per-feature RankGauss + 16-bin PLE + learned Periodic Embeddings (PLR)
   compressed per-feature via an adaptive bottleneck (fixes electricity /
   eye_movements fine thresholds AND Bioresponse wide-d blowup).
3. Zero-bias MCP proximal global gate + low-rank row-conditional gate (Sims
   Rational Inattention / DNOF / Blueprint B) + DNOF per-member diversity gates
   (eliminates convex-L1 starvation on dense datasets like Higgs / jannis).
4. Multi-layer (L=3) Pre-LN Residual Dendritic-TabM trunk combining SiLU-gated
   bilinear channels + annealed dendritic AND channels (p1 * p2) + parallel
   DTSemNet (JMLR 2026) ReLU-pair oblique tree residual head.
"""

from __future__ import annotations

import math
import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F


class RankGaussPLEPreprocessor:
    """v0.2.1 preprocessor kept for reproducibility."""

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
        rg = (
            math.sqrt(2.0)
            * torch.erfinv(torch.from_numpy(2.0 * u_clip - 1.0)).numpy()
        )[:, :, None]
        out = np.concatenate([rg, ple], axis=2)

        if len(self.missing_cols_) > 0:
            miss_flags = nan_mask[:, self.missing_cols_].astype(np.float64)
            miss_pad = np.repeat(miss_flags[:, :, None], self.n_bins + 1, axis=2)
            out = np.concatenate([out, miss_pad], axis=1)

        return out.astype(np.float32, copy=False)


class TypedRankGaussPLEPreprocessor:
    """Audit-fixed v0.3 preprocessor separating continuous vs. binary/indicator columns.

    Returns (X_cont_rg, X_cont_ple, X_bin) where:
      - X_cont_rg:  (N, d_cont) float32 RankGauss scalars for periodic + linear paths
      - X_cont_ple: (N, d_cont, n_bins) float32 fine PLE ramps
      - X_bin:      (N, d_bin_total) float32 compact binary + missing-flag features
    """

    def __init__(self, n_bins: int = 16, n_quantiles: int = 256) -> None:
        self.n_bins = n_bins
        self.n_quantiles = n_quantiles
        self.cont_cols_: np.ndarray | None = None
        self.bin_cols_: np.ndarray | None = None
        self.missing_cols_: np.ndarray | None = None
        self.medians_: np.ndarray | None = None
        self.bin_centers_: np.ndarray | None = None
        self.bin_scales_: np.ndarray | None = None
        self.q_grid_: np.ndarray | None = None
        self.q_vals_: np.ndarray | None = None

    def fit(self, X: np.ndarray) -> "TypedRankGaussPLEPreprocessor":
        X = np.asarray(X, dtype=np.float64)
        _, d = X.shape
        nan_mask = np.isnan(X)
        self.missing_cols_ = np.where(nan_mask.any(axis=0))[0]
        med = np.nanmedian(X, axis=0)
        self.medians_ = np.where(np.isnan(med), 0.0, med)
        X_imp = np.where(nan_mask, self.medians_[None, :], X)

        cont_cols = []
        bin_cols = []
        for j in range(d):
            uniq = np.unique(X_imp[:, j])
            if len(uniq) <= 2:
                bin_cols.append(j)
            else:
                cont_cols.append(j)

        self.cont_cols_ = np.array(cont_cols, dtype=np.int64)
        self.bin_cols_ = np.array(bin_cols, dtype=np.int64)

        if len(self.cont_cols_) > 0:
            q_grid = np.linspace(0.0, 1.0, self.n_quantiles)
            self.q_grid_ = q_grid
            self.q_vals_ = np.quantile(X_imp[:, self.cont_cols_], q_grid, axis=0)
        else:
            self.q_grid_ = np.array([], dtype=np.float64)
            self.q_vals_ = np.empty((0, 0), dtype=np.float64)

        if len(self.bin_cols_) > 0:
            xb = X_imp[:, self.bin_cols_]
            self.bin_centers_ = xb.mean(axis=0)
            sc = xb.std(axis=0)
            self.bin_scales_ = np.where(sc > 1e-8, sc, 1.0)
        else:
            self.bin_centers_ = np.array([], dtype=np.float64)
            self.bin_scales_ = np.array([], dtype=np.float64)
        return self

    def transform(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        X = np.asarray(X, dtype=np.float64)
        n = len(X)
        nan_mask = np.isnan(X)
        X_imp = np.where(nan_mask, self.medians_[None, :], X)

        d_cont = len(self.cont_cols_)
        if d_cont > 0:
            xc = X_imp[:, self.cont_cols_]
            u = np.empty((n, d_cont), dtype=np.float64)
            for idx in range(d_cont):
                u[:, idx] = np.interp(xc[:, idx], self.q_vals_[:, idx], self.q_grid_)
            b_idx = np.arange(self.n_bins, dtype=np.float64)[None, None, :]
            ple = np.clip(u[:, :, None] * self.n_bins - b_idx, 0.0, 1.0).astype(np.float32)
            eps = 0.5 / self.n_quantiles
            u_clip = np.clip(u, eps, 1.0 - eps)
            rg = (
                math.sqrt(2.0)
                * torch.erfinv(torch.from_numpy(2.0 * u_clip - 1.0)).numpy()
            ).astype(np.float32)
        else:
            rg = np.zeros((n, 0), dtype=np.float32)
            ple = np.zeros((n, 0, self.n_bins), dtype=np.float32)

        bin_parts = []
        if len(self.bin_cols_) > 0:
            xb = (X_imp[:, self.bin_cols_] - self.bin_centers_) / self.bin_scales_
            bin_parts.append(xb.astype(np.float32))
        if len(self.missing_cols_) > 0:
            mf = (2.0 * nan_mask[:, self.missing_cols_].astype(np.float32) - 1.0)
            bin_parts.append(mf)

        x_bin = np.hstack(bin_parts) if bin_parts else np.zeros((n, 0), dtype=np.float32)
        return rg, ple, x_bin


def _mcp_prox_inplace(g: torch.Tensor, eta: float, lam: float, gamma: float) -> None:
    """Closed-form Minimax Concave Penalty (MCP) proximal map clamped to [0, 1].

    Drives small distractor gates to exact 0 while exerting ZERO direct shrinkage
    bias on active gates exceeding gamma * lam.
    """
    with torch.no_grad():
        if eta >= gamma:
            eta = 0.5 * gamma
        abs_z = g.abs()
        thresh = eta * lam
        flat = gamma * lam
        denom = 1.0 - (eta / gamma)
        out = torch.where(
            abs_z <= thresh,
            torch.zeros_like(g),
            torch.where(
                abs_z <= flat,
                g.sign() * ((abs_z - thresh) / denom),
                g,
            ),
        )
        g.copy_(out.clamp(0.0, 1.0))


class _DendroResidualBlock(nn.Module):
    """Pre-LN Residual Dendritic-Gated TabM block.

    Splits hidden channels 50/50 between:
    - Smooth SiLU-gated bilinear products (deep physics/smooth interactions)
    - Sharp annealed dendritic AND-products sigma(u/tau) * sigma(v/tau)
    """

    def __init__(
        self, hidden_dim: int, n_members: int, dropout: float = 0.15
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.half = hidden_dim // 2
        self.norm = nn.LayerNorm(hidden_dim)
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b1 = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.s_m = nn.Parameter(1.0 + torch.randn(n_members, hidden_dim) * 0.08)
        self.W_out = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_out = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.drop = nn.Dropout(dropout)
        # Small residual init for stable deep stacking
        nn.init.normal_(self.W_out.weight, std=0.02)

    def forward(self, h: torch.Tensor, tau_c: float) -> torch.Tensor:
        # h: (M, N, H)
        m, n, d_h = h.shape
        x = self.norm(h)
        u = self.W1(x) + self.b1.unsqueeze(1)
        v = self.W2(x) + self.b2.unsqueeze(1)

        # Smooth bilinear half + sharp dendritic AND half
        smooth = F.silu(u[..., : self.half]) * v[..., : self.half]
        sharp = torch.sigmoid(u[..., self.half :] / tau_c) * torch.sigmoid(
            v[..., self.half :] / tau_c
        )
        gated = torch.cat([smooth, sharp], dim=-1) * self.s_m.unsqueeze(1)
        gated = self.drop(gated)
        delta = self.W_out(gated) + self.b_out.unsqueeze(1)
        return h + delta


class _DTSemNetResidualHead(nn.Module):
    """Approximation-free oblique tree residual head inspired by DTSemNet (JMLR 2026).

    Encodes J oblique hyperplanes into ReLU(a) and ReLU(-a) half-space parts and
    scores L leaf paths linearly before temperature-annealed softmax aggregation.
    """

    def __init__(
        self,
        in_dim: int,
        n_classes: int,
        n_members: int,
        n_splits: int = 32,
        n_leaves: int = 32,
    ) -> None:
        super().__init__()
        self.split_proj = nn.Linear(in_dim, n_splits, bias=False)
        self.split_bias = nn.Parameter(torch.zeros(n_members, n_splits))
        self.path_scores = nn.Linear(2 * n_splits, n_leaves)
        self.leaf_values = nn.Linear(n_leaves, n_classes)
        self.alpha = nn.Parameter(torch.tensor(0.25))

    def forward(self, x_flat: torch.Tensor, tau_t: float) -> torch.Tensor:
        # x_flat: (M, N, D)
        a = self.split_proj(x_flat) + self.split_bias.unsqueeze(1)
        tu = torch.cat([F.relu(a), F.relu(-a)], dim=-1)
        leaf_logits = self.path_scores(tu)
        leaf_weights = F.softmax(leaf_logits / tau_t, dim=-1)
        return self.alpha * self.leaf_values(leaf_weights)


class _DendroGateV3Module(nn.Module):
    def __init__(
        self,
        d_cont: int,
        d_bin: int,
        n_bins: int,
        n_classes: int,
        n_members: int = 16,
        hidden_dim: int = 256,
        n_layers: int = 3,
        n_freq: int = 8,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.d_cont = d_cont
        self.d_bin = d_bin
        self.d_total = d_cont + d_bin
        self.n_members = n_members
        self.n_classes = n_classes

        # Adaptive per-feature embedding width so wide-d datasets stay compact
        if d_cont <= 40:
            feat_emb = 16
        elif d_cont <= 150:
            feat_emb = 8
        else:
            feat_emb = 4
        self.feat_emb = feat_emb

        if d_cont > 0:
            self.freqs = nn.Parameter(torch.randn(d_cont, n_freq) * 0.5)
            raw_ch = 1 + n_bins + 2 * n_freq
            self.feat_W = nn.Parameter(
                torch.randn(d_cont, raw_ch, feat_emb) * math.sqrt(2.0 / raw_ch)
            )
            self.feat_b = nn.Parameter(torch.zeros(d_cont, feat_emb))

        in_dim = d_cont * feat_emb + d_bin
        self.in_dim = in_dim

        # 1) Direct global gate in [0, 1]^d initialized inside MCP active region (0.75 < gamma*lam=0.84)
        # Informative features climb past 0.84 into the ZERO-shrinkage flat zone (1.0);
        # noise distractors get pulled down to exact 0.0.
        self.g_global = nn.Parameter(torch.full((self.d_total,), 0.75))
        # 2) DNOF per-member diverse feature gates in (0, 2)
        self.w_div = nn.Parameter(torch.randn(n_members, self.d_total) * 0.35)
        # 3) Low-rank row-conditional gate (Sims Rational Inattention / Blueprint B)
        ctx_rank = min(24, max(8, self.d_total))
        self.ctx_in = nn.Linear(in_dim, ctx_rank)
        self.ctx_out = nn.Linear(ctx_rank, self.d_total)
        nn.init.zeros_(self.ctx_out.weight)
        nn.init.zeros_(self.ctx_out.bias)

        # Input stem to TabM residual trunk
        self.stem_W = nn.Linear(in_dim, hidden_dim, bias=False)
        self.stem_b = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.stem_s = nn.Parameter(1.0 + torch.randn(n_members, hidden_dim) * 0.1)

        self.blocks = nn.ModuleList(
            [_DendroResidualBlock(hidden_dim, n_members, dropout=dropout) for _ in range(n_layers)]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head_W = nn.Linear(hidden_dim, n_classes, bias=False)
        self.head_b = nn.Parameter(torch.zeros(n_members, n_classes))

        # Parallel DTSemNet exact oblique tree residual head
        self.tree_head = _DTSemNetResidualHead(
            in_dim=in_dim,
            n_classes=n_classes,
            n_members=n_members,
            n_splits=32,
            n_leaves=32,
        )

    def forward(
        self,
        x_rg: torch.Tensor,
        x_ple: torch.Tensor,
        x_bin: torch.Tensor,
        tau_c: float,
        tau_t: float,
    ) -> torch.Tensor:
        n = x_rg.shape[0]
        parts_raw = []
        cont_emb = None
        if self.d_cont > 0:
            # Periodic embeddings (Gorishniy PLR) + RankGauss + fine PLE
            ang = 2.0 * math.pi * x_rg.unsqueeze(-1) * self.freqs.unsqueeze(0)
            raw = torch.cat(
                [x_rg.unsqueeze(-1), x_ple, torch.sin(ang), torch.cos(ang)], dim=-1
            )  # (N, d_cont, raw_ch)
            cont_emb = F.silu(
                torch.einsum("ndc,dce->nde", raw, self.feat_W) + self.feat_b.unsqueeze(0)
            )
            parts_raw.append(cont_emb.reshape(n, self.d_cont * self.feat_emb))
        if self.d_bin > 0:
            parts_raw.append(x_bin)
        x_unmasked = torch.cat(parts_raw, dim=-1)  # (N, in_dim)

        # Low-rank row-conditional gate centered at 1.0
        ctx = F.silu(self.ctx_in(x_unmasked))
        g_cond = 2.0 * torch.sigmoid(self.ctx_out(ctx))  # (N, d_total)

        # Combine global MCP gate * row-conditional gate * DNOF member gate
        g_glob = self.g_global.clamp(0.0, 1.0)  # (d_total,)
        d_m = 2.0 * torch.sigmoid(self.w_div)  # (M, d_total)
        # (M, N, d_total)
        G = g_glob.view(1, 1, -1) * g_cond.unsqueeze(0) * d_m.unsqueeze(1)

        gated_parts = []
        if self.d_cont > 0:
            G_cont = G[:, :, : self.d_cont].unsqueeze(-1)  # (M, N, d_cont, 1)
            gated_parts.append(
                (cont_emb.unsqueeze(0) * G_cont).reshape(
                    self.n_members, n, self.d_cont * self.feat_emb
                )
            )
        if self.d_bin > 0:
            G_bin = G[:, :, self.d_cont :]  # (M, N, d_bin)
            gated_parts.append(x_bin.unsqueeze(0) * G_bin)
        x_gated = torch.cat(gated_parts, dim=-1)  # (M, N, in_dim)

        h = F.silu(self.stem_W(x_gated) + self.stem_b.unsqueeze(1)) * self.stem_s.unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, tau_c)

        logits_trunk = self.head_W(self.final_norm(h)) + self.head_b.unsqueeze(1)
        logits_tree = self.tree_head(x_gated, tau_t)
        return logits_trunk + logits_tree


class DendroGateNetV3Torch:
    """Scikit-learn-compatible PyTorch GPU wrapper for DendroGateNet v0.3."""

    def __init__(
        self,
        n_bins: int = 16,
        n_members: int = 16,
        hidden_dim: int = 256,
        n_layers: int = 3,
        n_freq: int = 8,
        dropout: float = 0.15,
        epochs: int = 140,
        batch_size: int = 256,
        lr: float = 3e-3,
        weight_decay: float = 1e-3,
        mcp_lam: float = 0.06,
        mcp_gamma: float = 14.0,
        tau_conj_start: float = 1.0,
        tau_conj_end: float = 0.25,
        tau_tree_start: float = 1.0,
        tau_tree_end: float = 0.20,
        val_fraction: float = 0.15,
        patience: int = 22,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.n_bins = n_bins
        self.n_members = n_members
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.n_freq = n_freq
        self.dropout = dropout
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.weight_decay = weight_decay
        self.mcp_lam = mcp_lam
        self.mcp_gamma = mcp_gamma
        self.tau_conj_start = tau_conj_start
        self.tau_conj_end = tau_conj_end
        self.tau_tree_start = tau_tree_start
        self.tau_tree_end = tau_tree_end
        self.val_fraction = val_fraction
        self.patience = patience
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.prep_: TypedRankGaussPLEPreprocessor | None = None
        self.module_: _DendroGateV3Module | None = None
        self.classes_: np.ndarray | None = None
        self.best_tau_c_: float = tau_conj_end
        self.best_tau_t_: float = tau_tree_end

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DendroGateNetV3Torch":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        X = np.asarray(X, dtype=np.float64)
        y_raw = np.asarray(y)
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        n_classes = len(self.classes_)
        n = len(X)

        use_val = self.val_fraction > 0.0 and n >= 200
        if use_val:
            counts = np.bincount(y_idx)
            if np.all(counts >= 2):
                sss = StratifiedShuffleSplit(
                    n_splits=1, test_size=self.val_fraction, random_state=self.seed + 101
                )
                tr_idx, val_idx = next(sss.split(X, y_idx))
            else:
                rng = np.random.default_rng(self.seed + 101)
                perm = rng.permutation(n)
                n_val = max(int(n * self.val_fraction), 40)
                val_idx, tr_idx = perm[:n_val], perm[n_val:]
        else:
            tr_idx = np.arange(n, dtype=np.int64)
            val_idx = np.array([], dtype=np.int64)

        self.prep_ = TypedRankGaussPLEPreprocessor(n_bins=self.n_bins).fit(X[tr_idx])
        rg_tr, ple_tr, bin_tr = self.prep_.transform(X[tr_idx])
        t_rg_tr = torch.from_numpy(rg_tr).to(self.device)
        t_ple_tr = torch.from_numpy(ple_tr).to(self.device)
        t_bin_tr = torch.from_numpy(bin_tr).to(self.device)
        t_y_tr = torch.from_numpy(y_idx[tr_idx]).long().to(self.device)

        if use_val:
            rg_v, ple_v, bin_v = self.prep_.transform(X[val_idx])
            t_rg_v = torch.from_numpy(rg_v).to(self.device)
            t_ple_v = torch.from_numpy(ple_v).to(self.device)
            t_bin_v = torch.from_numpy(bin_v).to(self.device)
            t_y_v = torch.from_numpy(y_idx[val_idx]).long().to(self.device)

        self.module_ = _DendroGateV3Module(
            d_cont=rg_tr.shape[1],
            d_bin=bin_tr.shape[1],
            n_bins=self.n_bins,
            n_classes=n_classes,
            n_members=self.n_members,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            n_freq=self.n_freq,
            dropout=self.dropout,
        ).to(self.device)

        # Keep g_global in its own group without weight decay so MCP prox governs sparsity cleanly
        gate_params = [self.module_.g_global]
        other_params = [
            p for name, p in self.module_.named_parameters() if name != "g_global"
        ]
        opt = torch.optim.AdamW(
            [
                {"params": other_params, "lr": self.lr, "weight_decay": self.weight_decay},
                {"params": gate_params, "lr": self.lr * 1.5, "weight_decay": 0.0},
            ]
        )

        n_tr = len(tr_idx)
        bs = min(self.batch_size, n_tr)
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        min_early_epoch = int(self.epochs * 0.25)

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            tau_c = self.tau_conj_start * ((self.tau_conj_end / self.tau_conj_start) ** frac)
            tau_t = self.tau_tree_start * ((self.tau_tree_end / self.tau_tree_start) ** frac)
            lr_mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = self.lr * lr_mult
            opt.param_groups[1]["lr"] = self.lr * 1.5 * lr_mult

            self.module_.train()
            order = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                logits = self.module_(
                    t_rg_tr[idx], t_ple_tr[idx], t_bin_tr[idx], tau_c, tau_t
                )
                m, bn, c = logits.shape
                loss = F.cross_entropy(
                    logits.reshape(m * bn, c),
                    t_y_tr[idx].unsqueeze(0).expand(m, bn).reshape(m * bn),
                )

                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module_.parameters(), 5.0)
                opt.step()

                # Apply exact zero-bias MCP proximal step on global feature gates
                _mcp_prox_inplace(
                    self.module_.g_global,
                    eta=opt.param_groups[1]["lr"],
                    lam=self.mcp_lam,
                    gamma=self.mcp_gamma,
                )

            if use_val and epoch >= min_early_epoch:
                self.module_.eval()
                with torch.no_grad():
                    v_chunks = []
                    v_bs = max(self.batch_size * 4, 1024)
                    for vs in range(0, len(val_idx), v_bs):
                        sl = slice(vs, vs + v_bs)
                        vl = self.module_(
                            t_rg_v[sl], t_ple_v[sl], t_bin_v[sl], tau_c, tau_t
                        )
                        v_chunks.append(F.softmax(vl, dim=-1).mean(dim=0))
                    v_probs = torch.cat(v_chunks, dim=0).clamp(1e-7, 1.0)
                    v_probs = v_probs / v_probs.sum(dim=-1, keepdim=True)
                    v_loss = float(F.nll_loss(v_probs.log(), t_y_v).item())
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.module_.state_dict().items()
                    }
                    self.best_tau_c_ = tau_c
                    self.best_tau_t_ = tau_t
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
            self.best_tau_c_ = self.tau_conj_end
            self.best_tau_t_ = self.tau_tree_end
        return self

    @torch.no_grad()
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        self.module_.eval()
        rg, ple, xbin = self.prep_.transform(X)
        probs_chunks = []
        bs = max(self.batch_size * 4, 1024)
        for start in range(0, len(rg), bs):
            s = slice(start, start + bs)
            logits = self.module_(
                torch.from_numpy(rg[s]).to(self.device),
                torch.from_numpy(ple[s]).to(self.device),
                torch.from_numpy(xbin[s]).to(self.device),
                self.best_tau_c_,
                self.best_tau_t_,
            )
            probs = F.softmax(logits, dim=-1).mean(dim=0).cpu().numpy()
            probs_chunks.append(probs)
        return np.vstack(probs_chunks)

    def predict(self, X: np.ndarray) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]

    @torch.no_grad()
    def feature_gates(self) -> np.ndarray:
        return self.module_.g_global.detach().clamp(0.0, 1.0).cpu().numpy()


# Backward-compatible v0.2.1 alias kept alongside v0.3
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
        n, d, p_ch = x_enc.shape
        m = self.n_members
        dim = d * p_ch
        g = torch.sigmoid(self.w_g / tau_g)
        d_m = 2.0 * torch.sigmoid(self.w_div)
        G = g.unsqueeze(0) * d_m
        z = (x_enc.unsqueeze(0) * G.unsqueeze(1).unsqueeze(-1)).reshape(m * n, dim)
        a1 = (z @ self.U1).reshape(m, n, self.n_branches) + self.c1.unsqueeze(1)
        a2 = (z @ self.U2).reshape(m, n, self.n_branches) + self.c2.unsqueeze(1)
        h = (torch.sigmoid(a1 / tau_c) * torch.sigmoid(a2 / tau_c)) * self.s_m.unsqueeze(1)
        logits = (h.reshape(m * n, self.n_branches) @ self.W_lin).reshape(
            m, n, self.n_classes
        ) + self.b_lin.unsqueeze(1)
        return logits, g


from neuro_decision.legacy.dendrogate_v4_torch import DendroGateNetV4Torch

DendroGateNetTorch = DendroGateNetV4Torch
