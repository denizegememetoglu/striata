"""PyTorch GPU implementation of DendroGateNet v0.4.

Synthesizes Audit 13 fixes, v0.3 empirical diagnostics, and Waves 3 & 4 research:
1. Target-Aware Typed Preprocessor (`TargetAwareTypedPreprocessor`, Wave 3-14 + Audit 13 §1.5):
   - Tie-aware empirical midranks + RankGauss with smooth log1p tail extrapolation.
   - Fold-fitted shallow 1D decision-tree cutpoints (`PLE_t`, Gorishniy et al., NeurIPS 2022).
   - Explicit `"__MISSING__"` sentinel for categoricals, 5-fold cross-fitted Empirical-Bayes
     OOF target encoding, smoothed log-frequency, and compact OHE (<=12 levels).
   - Fitted strictly inside inner `tr_idx` (zero leakage into `val_idx` or outer test).
2. Safe low-frequency Periodic Embeddings (`freqs ~ N(0, 0.08)` instead of `0.50` ringing).
3. Coherent Proximal-SGD MCP Global Go/NoGo Gate (Audit 13 §1.1):
   - `g_global` excluded from AdamW and updated via exact Euclidean Proximal-SGD matching
     the closed-form MCP proximal operator.
   - Initialized at `0.45` inside the active zone (`lam=0.08, gamma=8.5 -> flat=0.68`) with
     epoch-normalized step rate so cumulative `sum(eta_g)` is invariant to dataset size N.
   - Zero conditional-gate distractor leakage (`ctx_in` removed; `g_global[j]=0` strictly
     excludes feature j from every downstream computation).
4. True TabM-Mini Rademacher First-Layer Adapter + DNOF Member Gating + Adaptive Capacity
   (Wave 3-14 + Audit 13 §1.4):
   - Capacity `(n_bins, n_freq, feat_emb, H, L, M, dropout, wd)` chosen deterministically
     from inner-train `(n_tr, d_cont, d_compact)` only.
   - `stem_r` initialized as Rademacher `{-1, +1}` for genuine ensemble diversity.
   - Pre-LN Residual SwiGLU (50%) + Annealed Dendritic AND (50%) trunk.
   - Early stopping enabled from epoch 3 (fixing v0.3's `min_early_epoch=35` overfitting trap).
5. Validation Temperature Calibration + Confidence-Gated Kernel Residual Flow (`KRF`,
   Wave 3-15 §3 + Wave 4-18 `TabTAGE-SC-L`):
   - Preconditioned sparse top-k leave-one-out KRF boosting (`D_c^{-1} A^T (Y - AC)`)
     with guaranteed spectral radius <= 1.
   - Calibrated strictly on held-out `val_idx` with `alpha=0.0` in the candidate grid so
     KRF only activates when it strictly improves inner-validation NLL.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_decision.models.preprocessing import TargetAwareTypedPreprocessor


def _mcp_prox_inplace(g: torch.Tensor, eta: float, lam: float, gamma: float) -> None:
    """Closed-form Euclidean Minimax Concave Penalty (MCP) proximal map clamped to [0, 1]."""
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


def select_adaptive_capacity(n_tr: int, d_cont: int, d_compact: int) -> dict[str, float | int]:
    """Deterministic capacity sizing computed strictly from inner-train shape."""
    d_total = max(d_cont + d_compact, 1)
    ratio = float(n_tr) / float(d_total)

    if n_tr < 4000 or ratio < 25.0:
        feat_emb = 4 if d_cont > 80 else (8 if d_cont > 25 else 12)
        return {
            "tier": 0,
            "n_bins": 8,
            "n_freq": 4,
            "feat_emb": feat_emb,
            "hidden_dim": 128,
            "n_layers": 2,
            "n_members": 12,
            "dropout": 0.25,
            "weight_decay": 3e-3,
            "lr": 1.5e-3,
            "batch_size": 128,
        }
    if n_tr < 9000:
        feat_emb = 6 if d_cont > 80 else (10 if d_cont > 30 else 14)
        return {
            "tier": 1,
            "n_bins": 12,
            "n_freq": 6,
            "feat_emb": feat_emb,
            "hidden_dim": 192,
            "n_layers": 2,
            "n_members": 16,
            "dropout": 0.22,
            "weight_decay": 2e-3,
            "lr": 1.6e-3,
            "batch_size": 192,
        }
    feat_emb = 8 if d_cont > 80 else 16
    return {
        "tier": 2,
        "n_bins": 16,
        "n_freq": 8,
        "feat_emb": feat_emb,
        "hidden_dim": 192 if d_total <= 14 else 256,
        "n_layers": 3,
        "n_members": 16,
        "dropout": 0.20,
        "weight_decay": 1.5e-3,
        "lr": 1.6e-3,
        "batch_size": 256,
    }


class _DendroTabMBlockV4(nn.Module):
    """Pre-LN Residual Dendritic-TabM block with BatchEnsemble adapters (r_m, s_m)."""

    def __init__(
        self,
        hidden_dim: int,
        n_members: int,
        n_layers: int,
        dropout: float = 0.15,
        use_dendritic: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        self.half = hidden_dim // 2
        self.use_dendritic = use_dendritic
        self.norm = nn.LayerNorm(hidden_dim)
        self.r_m = nn.Parameter(1.0 + torch.randn(n_members, hidden_dim) * 0.08)
        self.W1 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.W2 = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b1 = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.b2 = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.s_m = nn.Parameter(1.0 + torch.randn(n_members, hidden_dim) * 0.08)
        self.W_out = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.b_out = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.drop = nn.Dropout(dropout)
        nn.init.normal_(self.W_out.weight, std=0.05 / math.sqrt(max(n_layers, 1)))

    def forward(self, h: torch.Tensor, tau_c: float) -> torch.Tensor:
        x = self.norm(h) * self.r_m.unsqueeze(1)
        u = self.W1(x) + self.b1.unsqueeze(1)
        v = self.W2(x) + self.b2.unsqueeze(1)
        if self.use_dendritic:
            smooth = F.silu(u[..., : self.half]) * v[..., : self.half]
            sharp = torch.sigmoid(u[..., self.half :] / tau_c) * torch.sigmoid(
                v[..., self.half :] / tau_c
            )
            act = torch.cat([smooth, sharp], dim=-1)
        else:
            act = F.silu(u) * v
        gated = self.drop(act * self.s_m.unsqueeze(1))
        delta = self.W_out(gated) + self.b_out.unsqueeze(1)
        return h + delta


class _DendroGateV4Module(nn.Module):
    def __init__(
        self,
        d_cont: int,
        d_compact: int,
        n_bins: int,
        n_classes: int,
        feat_emb: int = 16,
        n_members: int = 16,
        hidden_dim: int = 256,
        n_layers: int = 3,
        n_freq: int = 8,
        dropout: float = 0.15,
        g_init: float = 0.45,
        freq_init_std: float = 0.08,
        use_plr: bool = True,
        use_mcp_gate: bool = True,
        use_diversity: bool = True,
        use_dendritic: bool = True,
        use_gam_skip: bool = True,
    ) -> None:
        super().__init__()
        self.d_cont = d_cont
        self.d_compact = d_compact
        self.d_total = d_cont + d_compact
        if self.d_total <= 0:
            raise ValueError("DendroGateNetV4 requires at least one feature column.")
        self.feat_emb = feat_emb
        self.n_members = n_members
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.use_plr = use_plr and (n_freq > 0)
        self.use_mcp_gate = use_mcp_gate
        self.use_diversity = use_diversity
        self.use_dendritic = use_dendritic
        self.use_gam_skip = use_gam_skip

        if d_cont > 0:
            if self.use_plr:
                self.freqs = nn.Parameter(torch.randn(d_cont, n_freq) * freq_init_std)
                raw_ch = 1 + n_bins + 2 * n_freq
            else:
                self.freqs = None
                raw_ch = 1 + n_bins
            self.feat_W = nn.Parameter(
                torch.randn(d_cont, raw_ch, feat_emb) * math.sqrt(2.0 / raw_ch)
            )
            self.feat_b = nn.Parameter(torch.zeros(d_cont, feat_emb))

        in_dim = d_cont * feat_emb + d_compact
        self.in_dim = in_dim

        # 1) Global Go/NoGo gate in [0, 1]^d optimized via coherent Proximal-SGD MCP
        if self.use_mcp_gate:
            self.g_global = nn.Parameter(torch.full((self.d_total,), g_init))
        else:
            self.register_buffer("g_global", torch.ones(self.d_total))

        # 2) DNOF per-member diverse feature gates in (0, 2) + TabM Rademacher adapter
        if self.use_diversity:
            self.w_div = nn.Parameter(torch.randn(n_members, self.d_total) * 0.5)
            rademacher = torch.randint(0, 2, (n_members, in_dim)).float() * 2.0 - 1.0
            self.stem_r = nn.Parameter(rademacher)
        else:
            self.w_div = None
            self.stem_r = None

        self.stem_W = nn.Linear(in_dim, hidden_dim, bias=False)
        self.stem_b = nn.Parameter(torch.zeros(n_members, hidden_dim))
        self.stem_s = nn.Parameter(1.0 + torch.randn(n_members, hidden_dim) * 0.1)

        self.blocks = nn.ModuleList(
            [
                _DendroTabMBlockV4(
                    hidden_dim=hidden_dim,
                    n_members=n_members,
                    n_layers=n_layers,
                    dropout=dropout,
                    use_dendritic=use_dendritic,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head_W = nn.Linear(hidden_dim, n_classes, bias=False)
        self.head_b = nn.Parameter(torch.zeros(n_members, n_classes))
        # Direct post-gate additive GAM linear skip over PLE_t/RankGauss/PLR embeddings
        if self.use_gam_skip:
            self.skip_W = nn.Linear(in_dim, n_classes, bias=False)
            nn.init.normal_(self.skip_W.weight, std=0.02 / math.sqrt(max(in_dim, 1)))
        else:
            self.skip_W = None

    def forward(
        self,
        x_rg: torch.Tensor,
        x_ple: torch.Tensor,
        x_compact: torch.Tensor,
        tau_c: float,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x_rg.shape[0]
        g_glob = self.g_global.clamp(0.0, 1.0)  # (d_total,)
        if self.w_div is not None:
            d_m = 2.0 * torch.sigmoid(self.w_div)  # (M, d_total)
            G = g_glob.unsqueeze(0) * d_m  # (M, d_total)
        else:
            G = g_glob.unsqueeze(0).expand(self.n_members, -1)

        gated_parts: list[torch.Tensor] = []
        if self.d_cont > 0:
            if self.freqs is not None:
                ang = 2.0 * math.pi * x_rg.unsqueeze(-1) * self.freqs.unsqueeze(0)
                raw = torch.cat(
                    [x_rg.unsqueeze(-1), x_ple, torch.sin(ang), torch.cos(ang)], dim=-1
                )
            else:
                raw = torch.cat([x_rg.unsqueeze(-1), x_ple], dim=-1)
            cont_emb = F.silu(
                torch.einsum("ndc,dce->nde", raw, self.feat_W) + self.feat_b.unsqueeze(0)
            )
            G_cont = G[:, : self.d_cont].view(self.n_members, 1, self.d_cont, 1)
            gated_parts.append(
                (cont_emb.unsqueeze(0) * G_cont).reshape(
                    self.n_members, n, self.d_cont * self.feat_emb
                )
            )
        if self.d_compact > 0:
            G_comp = G[:, self.d_cont :].unsqueeze(1)
            gated_parts.append(x_compact.unsqueeze(0) * G_comp)

        x_gated = torch.cat(gated_parts, dim=-1)  # (M, N, in_dim)
        x_stem = x_gated * self.stem_r.unsqueeze(1) if self.stem_r is not None else x_gated
        h = (
            F.silu(self.stem_W(x_stem) + self.stem_b.unsqueeze(1))
            * self.stem_s.unsqueeze(1)
        )
        for blk in self.blocks:
            h = blk(h, tau_c)

        h_norm = self.final_norm(h)
        logits = self.head_W(h_norm) + self.head_b.unsqueeze(1)
        if self.skip_W is not None:
            logits = logits + self.skip_W(x_gated)
        h_pool = F.normalize(h_norm.mean(dim=0), p=2, dim=-1)
        return logits, h_pool


@torch.no_grad()
def _chunked_topk_cosine(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    exclude_self: bool = False,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe chunked exact top-k cosine similarity on GPU/CPU."""
    n_q = q.shape[0]
    n_k = k.shape[0]
    k_eff = min(top_k, n_k - 1 if exclude_self else n_k)
    sims_out = torch.empty((n_q, k_eff), dtype=q.dtype, device=q.device)
    idx_out = torch.empty((n_q, k_eff), dtype=torch.long, device=q.device)

    k_t = k.t()
    for start in range(0, n_q, chunk_size):
        end = min(start + chunk_size, n_q)
        sim = q[start:end] @ k_t
        if exclude_self:
            ar = torch.arange(end - start, device=q.device)
            sim[ar, ar + start] = float("-inf")
        vals, inds = torch.topk(sim, k=k_eff, dim=-1)
        sims_out[start:end] = vals
        idx_out[start:end] = inds
    return sims_out, idx_out


@torch.no_grad()
def _fit_preconditioned_krf_values(
    tr_sim: torch.Tensor,
    tr_idx: torch.Tensor,
    y_onehot: torch.Tensor,
    beta: float,
    n_steps: int = 3,
    eta: float = 0.5,
) -> torch.Tensor:
    """Preconditioned sparse LOO Kernel Residual Flow (Wave 3-15 §3).

    Runs C_{t+1} = C_t + eta * D_c^{-1} A^T (Y - A C_t), where D_c = diag(max(1, A^T 1)).
    Because D_c^{-1} A^T A is similar to D_c^{-1/2} A^T A D_c^{-1/2} and A^T A <= D_c by
    Jensen's inequality, its eigenvalues lie in [0, 1] for unconditional non-expansive
    stability. Entries of C are unconstrained boosted score vectors (not simplex-constrained)
    mapped to probabilities via clamping and row renormalization at query time.
    """
    n_bank, n_classes = y_onehot.shape
    w = F.softmax(beta * tr_sim, dim=-1)  # (N, k)

    col_sum = torch.zeros(n_bank, dtype=y_onehot.dtype, device=y_onehot.device)
    col_sum.scatter_add_(0, tr_idx.reshape(-1), w.reshape(-1))
    inv_col = 1.0 / col_sum.clamp(min=1.0)

    C = y_onehot.clone()
    flat_idx = tr_idx.reshape(-1, 1).expand(-1, n_classes)
    for _ in range(n_steps):
        ac = (w.unsqueeze(-1) * C[tr_idx]).sum(dim=1)
        resid = y_onehot - ac
        atr = torch.zeros_like(C)
        atr.scatter_add_(
            0,
            flat_idx,
            (w.unsqueeze(-1) * resid.unsqueeze(1)).reshape(-1, n_classes),
        )
        C = C + eta * (inv_col.unsqueeze(-1) * atr)
    return C


class DendroGateNetV4Torch:
    """Scikit-learn-compatible PyTorch GPU wrapper for DendroGateNet v0.4."""

    def __init__(
        self,
        epochs: int = 120,
        mcp_lam: float = 0.10,
        mcp_gamma: float = 6.5,
        g_init: float = 0.40,
        gate_integral_target: float = 24.0,
        tau_conj_start: float = 1.0,
        tau_conj_end: float = 0.25,
        val_fraction: float = 0.15,
        patience: int = 20,
        use_ple_t: bool = True,
        use_plr: bool = True,
        use_mcp_gate: bool = True,
        use_diversity: bool = True,
        use_dendritic: bool = True,
        use_gam_skip: bool = True,
        use_krf: bool = True,
        krf_k: int = 64,
        krf_steps: int = 3,
        max_krf_bank: int = 12000,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.epochs = epochs
        self.mcp_lam = mcp_lam
        self.mcp_gamma = mcp_gamma
        self.g_init = g_init
        self.gate_integral_target = gate_integral_target
        self.tau_conj_start = tau_conj_start
        self.tau_conj_end = tau_conj_end
        self.val_fraction = val_fraction
        self.patience = patience
        self.use_ple_t = use_ple_t
        self.use_plr = use_plr
        self.use_mcp_gate = use_mcp_gate
        self.use_diversity = use_diversity
        self.use_dendritic = use_dendritic
        self.use_gam_skip = use_gam_skip
        self.use_krf = use_krf
        self.krf_k = krf_k
        self.krf_steps = krf_steps
        self.max_krf_bank = max_krf_bank
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.prep_: TargetAwareTypedPreprocessor | None = None
        self.module_: _DendroGateV4Module | None = None
        self.classes_: np.ndarray | None = None
        self.capacity_: dict[str, float | int] = {}
        self.best_tau_c_: float = tau_conj_end
        self.best_temp_: float = 1.0
        self.best_epoch_: int = 0

        # Confidence-gated KRF state
        self.krf_alpha_: float = 0.0
        self.krf_beta_: float = 18.0
        self.krf_tau_: float = 0.55
        self.krf_Z_: torch.Tensor | None = None
        self.krf_C_: torch.Tensor | None = None

        # Diagnostics for full scientific auditability
        self.gate_diagnostics_: dict[str, float | int] = {}
        self.krf_diagnostics_: dict[str, float] = {}

    @staticmethod
    def _subset_rows(X: object, idx: np.ndarray) -> object:
        if hasattr(X, "iloc"):
            return X.iloc[idx]
        return np.asarray(X)[idx]

    @torch.no_grad()
    def _eval_trunk(
        self,
        t_rg: torch.Tensor,
        t_ple: torch.Tensor,
        t_comp: torch.Tensor,
        tau_c: float,
        bs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.module_.eval()
        logits_chunks = []
        pool_chunks = []
        n = t_rg.shape[0]
        for start in range(0, n, bs):
            sl = slice(start, start + bs)
            lg, hp = self.module_(t_rg[sl], t_ple[sl], t_comp[sl], tau_c)
            logits_chunks.append(lg)
            pool_chunks.append(hp)
        return torch.cat(logits_chunks, dim=1), torch.cat(pool_chunks, dim=0)

    def fit(
        self,
        X: object,
        y: np.ndarray,
        cat_cols: Sequence[object] | None = None,
    ) -> "DendroGateNetV4Torch":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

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
                tr_idx, val_idx = next(sss.split(np.zeros(n), y_idx))
            else:
                rng = np.random.default_rng(self.seed + 101)
                perm = rng.permutation(n)
                n_val = max(int(n * self.val_fraction), 40)
                val_idx, tr_idx = perm[:n_val], perm[n_val:]
        else:
            tr_idx = np.arange(n, dtype=np.int64)
            val_idx = np.array([], dtype=np.int64)

        X_tr_raw = self._subset_rows(X, tr_idx)
        y_tr_np = y_idx[tr_idx]
        n_tr = len(tr_idx)

        # Preliminary feature count estimate to pick n_bins for preprocessor cleanly
        raw_d = X.shape[1]
        prelim_cap = select_adaptive_capacity(n_tr, raw_d, 0)
        self.prep_ = TargetAwareTypedPreprocessor(
            n_bins=int(prelim_cap["n_bins"]), use_ple_t=self.use_ple_t, seed=self.seed
        )
        rg_tr, ple_tr, comp_tr = self.prep_.fit_transform(X_tr_raw, y_tr_np, cat_cols=cat_cols)

        # Final adaptive capacity computed strictly from inner-train post-prep shape
        d_cont = rg_tr.shape[1]
        d_compact = comp_tr.shape[1]
        cap = select_adaptive_capacity(n_tr, d_cont, d_compact)
        cap["n_bins"] = int(prelim_cap["n_bins"])
        self.capacity_ = cap

        t_rg_tr = torch.from_numpy(rg_tr).to(self.device)
        t_ple_tr = torch.from_numpy(ple_tr).to(self.device)
        t_comp_tr = torch.from_numpy(comp_tr).to(self.device)
        t_y_tr = torch.from_numpy(y_tr_np).long().to(self.device)

        if use_val:
            X_val_raw = self._subset_rows(X, val_idx)
            rg_v, ple_v, comp_v = self.prep_.transform(X_val_raw)
            t_rg_v = torch.from_numpy(rg_v).to(self.device)
            t_ple_v = torch.from_numpy(ple_v).to(self.device)
            t_comp_v = torch.from_numpy(comp_v).to(self.device)
            t_y_v = torch.from_numpy(y_idx[val_idx]).long().to(self.device)

        self.module_ = _DendroGateV4Module(
            d_cont=d_cont,
            d_compact=d_compact,
            n_bins=int(cap["n_bins"]),
            n_classes=n_classes,
            feat_emb=int(cap["feat_emb"]),
            n_members=int(cap["n_members"]),
            hidden_dim=int(cap["hidden_dim"]),
            n_layers=int(cap["n_layers"]),
            n_freq=int(cap["n_freq"]),
            dropout=float(cap["dropout"]),
            g_init=self.g_init,
            use_plr=self.use_plr,
            use_mcp_gate=self.use_mcp_gate,
            use_diversity=self.use_diversity,
            use_dendritic=self.use_dendritic,
            use_gam_skip=self.use_gam_skip,
        ).to(self.device)

        # Strictly exclude g_global from AdamW -> true Euclidean Proximal-SGD!
        other_params = [
            p for name, p in self.module_.named_parameters() if name != "g_global"
        ]
        base_lr = float(cap["lr"])
        opt = torch.optim.AdamW(
            other_params, lr=base_lr, weight_decay=float(cap["weight_decay"])
        )

        bs = min(int(cap["batch_size"]), n_tr)
        steps_per_epoch = max(1, (n_tr + bs - 1) // bs)
        # Cosine average multiplier over [0, 1] is 0.05 + 0.95*0.5 = 0.525
        gate_lr_epoch_base = self.gate_integral_target / max(self.epochs * 0.525, 1.0)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        stale = 0
        min_early_epoch = 0
        prev_zero_mask = torch.zeros(
            self.module_.d_total, dtype=torch.bool, device=self.device
        )
        revivals = 0
        cum_eta_g = 0.0
        best_cum_eta_g = 0.0
        gate_grad_mags: list[float] = []

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            tau_c = self.tau_conj_start * ((self.tau_conj_end / self.tau_conj_start) ** frac)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
            opt.param_groups[0]["lr"] = base_lr * lr_mult
            eta_g_step = min(
                gate_lr_epoch_base * lr_mult / float(steps_per_epoch),
                0.25 * self.mcp_gamma,
            )

            self.module_.train()
            order = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                logits, _ = self.module_(
                    t_rg_tr[idx], t_ple_tr[idx], t_comp_tr[idx], tau_c
                )
                m, bn, c = logits.shape
                loss = F.cross_entropy(
                    logits.reshape(m * bn, c),
                    t_y_tr[idx].unsqueeze(0).expand(m, bn).reshape(m * bn),
                )

                opt.zero_grad(set_to_none=True)
                if self.use_mcp_gate and self.module_.g_global.grad is not None:
                    self.module_.g_global.grad = None
                loss.backward()

                torch.nn.utils.clip_grad_norm_(other_params, 5.0)
                opt.step()

                # Exact Euclidean Proximal-SGD MCP step on g_global (no AdamW momentum!)
                if self.use_mcp_gate:
                    with torch.no_grad():
                        grad_g = self.module_.g_global.grad
                        if grad_g is not None:
                            gate_grad_mags.append(float(grad_g.abs().median().item()))
                            z_g = self.module_.g_global - eta_g_step * grad_g.clamp(-2.0, 2.0)
                        else:
                            z_g = self.module_.g_global.clone()
                        _mcp_prox_inplace(
                            z_g, eta=eta_g_step, lam=self.mcp_lam, gamma=self.mcp_gamma
                        )
                        self.module_.g_global.copy_(z_g)
                        cum_eta_g += eta_g_step

            if self.use_mcp_gate:
                with torch.no_grad():
                    cur_zero = self.module_.g_global <= 1e-8
                    revivals += int((prev_zero_mask & (~cur_zero)).sum().item())
                    prev_zero_mask = cur_zero

            if use_val and epoch >= min_early_epoch:
                v_bs = max(bs * 4, 1024)
                val_logits, _ = self._eval_trunk(t_rg_v, t_ple_v, t_comp_v, tau_c, v_bs)
                v_probs = F.softmax(val_logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                v_probs = v_probs / v_probs.sum(dim=-1, keepdim=True)
                v_loss = float(F.nll_loss(v_probs.log(), t_y_v).item())

                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {
                        k: v.detach().cpu().clone()
                        for k, v in self.module_.state_dict().items()
                    }
                    self.best_tau_c_ = tau_c
                    self.best_epoch_ = epoch
                    best_cum_eta_g = cum_eta_g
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
            self.best_epoch_ = self.epochs - 1
            best_cum_eta_g = cum_eta_g

        # Record exact gate sparsity diagnostics of the RESTORED checkpoint
        with torch.no_grad():
            g_np = self.module_.g_global.detach().clamp(0.0, 1.0).cpu().numpy()
            self.gate_diagnostics_ = {
                "d_cont": int(d_cont),
                "d_compact": int(d_compact),
                "d_total": int(len(g_np)),
                "n_params": int(sum(p.numel() for p in self.module_.parameters())),
                "n_zero_gates": int(np.sum(g_np <= 1e-6)),
                "n_flat_gates": int(np.sum(g_np >= self.mcp_lam * self.mcp_gamma)),
                "gate_median": float(np.median(g_np)) if len(g_np) else 0.0,
                "cum_eta_g_best": float(best_cum_eta_g),
                "gate_grad_p50": float(np.median(gate_grad_mags)) if gate_grad_mags else 0.0,
                "revivals": int(revivals),
                "best_epoch": int(self.best_epoch_),
            }

        # Validation Temperature Scaling + Confidence-Gated KRF Corrector
        self.best_temp_ = 1.0
        self.krf_alpha_ = 0.0
        self.krf_Z_ = None
        self.krf_C_ = None
        self.krf_diagnostics_ = {}

        if use_val:
            eval_bs = max(bs * 4, 1024)
            val_logits, z_val = self._eval_trunk(
                t_rg_v, t_ple_v, t_comp_v, self.best_tau_c_, eval_bs
            )
            best_t = 1.0
            best_t_nll = float("inf")
            best_p_trunk = None
            for cand_t in (0.80, 0.90, 1.0, 1.15, 1.35):
                p_c = F.softmax(val_logits / cand_t, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                p_c = p_c / p_c.sum(dim=-1, keepdim=True)
                nll_c = float(F.nll_loss(p_c.log(), t_y_v).item())
                if nll_c < best_t_nll:
                    best_t_nll = nll_c
                    best_t = cand_t
                    best_p_trunk = p_c
            self.best_temp_ = best_t

            if self.use_krf and n_tr >= 32 and best_p_trunk is not None:
                self._fit_confidence_gated_krf(
                    t_rg_tr=t_rg_tr,
                    t_ple_tr=t_ple_tr,
                    t_comp_tr=t_comp_tr,
                    t_y_tr=t_y_tr,
                    z_val=z_val,
                    p_trunk_val=best_p_trunk,
                    t_y_v=t_y_v,
                    trunk_val_nll=best_t_nll,
                    n_classes=n_classes,
                    eval_bs=eval_bs,
                )
        return self

    @torch.no_grad()
    def _fit_confidence_gated_krf(
        self,
        t_rg_tr: torch.Tensor,
        t_ple_tr: torch.Tensor,
        t_comp_tr: torch.Tensor,
        t_y_tr: torch.Tensor,
        z_val: torch.Tensor,
        p_trunk_val: torch.Tensor,
        t_y_v: torch.Tensor,
        trunk_val_nll: float,
        n_classes: int,
        eval_bs: int,
    ) -> None:
        _, z_tr = self._eval_trunk(t_rg_tr, t_ple_tr, t_comp_tr, self.best_tau_c_, eval_bs)
        n_tr = z_tr.shape[0]
        if n_tr > self.max_krf_bank:
            rng = np.random.default_rng(self.seed + 777)
            keep = torch.from_numpy(
                rng.choice(n_tr, size=self.max_krf_bank, replace=False)
            ).to(self.device)
            z_bank = z_tr[keep]
            y_bank = t_y_tr[keep]
        else:
            z_bank = z_tr
            y_bank = t_y_tr

        y_oh = F.one_hot(y_bank, num_classes=n_classes).float()
        tr_sim, tr_idx = _chunked_topk_cosine(
            z_bank, z_bank, top_k=self.krf_k, exclude_self=True
        )
        val_sim, val_idx = _chunked_topk_cosine(
            z_val, z_bank, top_k=self.krf_k, exclude_self=False
        )

        # Trunk probability margin m(x) = p_(1) - p_(2) in [0, 1]
        top2 = p_trunk_val.topk(min(2, n_classes), dim=-1).values
        margin_val = top2[:, 0] - top2[:, 1] if n_classes >= 2 else top2[:, 0]

        best_nll = trunk_val_nll
        best_cfg: tuple[float, float, float, torch.Tensor] | None = None
        c_min_val, c_max_val = 0.0, 1.0

        # Compact 12-point grid (2 betas x 3 taus x 2 alphas) to prevent small-val overfitting
        for beta in (12.0, 22.0):
            C_beta = _fit_preconditioned_krf_values(
                tr_sim=tr_sim,
                tr_idx=tr_idx,
                y_onehot=y_oh,
                beta=beta,
                n_steps=self.krf_steps,
                eta=0.5,
            )
            val_w = F.softmax(beta * val_sim, dim=-1)
            p_krf_val = (val_w.unsqueeze(-1) * C_beta[val_idx]).sum(dim=1).clamp(1e-6, 1.0)
            p_krf_val = p_krf_val / p_krf_val.sum(dim=-1, keepdim=True)

            for tau in (0.45, 0.85, 2.0):
                gate_v = torch.sigmoid((tau - margin_val) / 0.20).unsqueeze(-1)
                for alpha in (0.12, 0.25):
                    w_blend = alpha * gate_v
                    p_mix = ((1.0 - w_blend) * p_trunk_val + w_blend * p_krf_val).clamp(
                        1e-7, 1.0
                    )
                    p_mix = p_mix / p_mix.sum(dim=-1, keepdim=True)
                    nll = float(F.nll_loss(p_mix.log(), t_y_v).item())
                    if nll < best_nll - 3e-4:
                        best_nll = nll
                        best_cfg = (alpha, beta, tau, C_beta)
                        c_min_val = float(C_beta.min().item())
                        c_max_val = float(C_beta.max().item())

        if best_cfg is not None:
            self.krf_alpha_, self.krf_beta_, self.krf_tau_, C_best = best_cfg
            self.krf_Z_ = z_bank.detach()
            self.krf_C_ = C_best.detach()
        else:
            self.krf_alpha_ = 0.0

        self.krf_diagnostics_ = {
            "trunk_val_nll": float(trunk_val_nll),
            "final_val_nll": float(best_nll),
            "alpha": float(self.krf_alpha_),
            "beta": float(self.krf_beta_),
            "tau": float(self.krf_tau_),
            "temp": float(self.best_temp_),
            "c_min": c_min_val,
            "c_max": c_max_val,
        }

    @torch.no_grad()
    def predict_proba(self, X: object, apply_krf: bool = True) -> np.ndarray:
        self.module_.eval()
        rg, ple, comp = self.prep_.transform(X)
        bs = max(int(self.capacity_.get("batch_size", 256)) * 4, 1024)
        probs_chunks = []
        n = len(rg)
        for start in range(0, n, bs):
            sl = slice(start, start + bs)
            logits, z_q = self.module_(
                torch.from_numpy(rg[sl]).to(self.device),
                torch.from_numpy(ple[sl]).to(self.device),
                torch.from_numpy(comp[sl]).to(self.device),
                self.best_tau_c_,
            )
            p_trunk = F.softmax(logits / self.best_temp_, dim=-1).mean(dim=0)

            if (
                apply_krf
                and self.krf_alpha_ > 0.0
                and self.krf_Z_ is not None
                and self.krf_C_ is not None
            ):
                q_sim, q_idx = _chunked_topk_cosine(
                    z_q, self.krf_Z_, top_k=self.krf_k, exclude_self=False
                )
                q_w = F.softmax(self.krf_beta_ * q_sim, dim=-1)
                p_krf = (q_w.unsqueeze(-1) * self.krf_C_[q_idx]).sum(dim=1).clamp(1e-6, 1.0)
                p_krf = p_krf / p_krf.sum(dim=-1, keepdim=True)

                top2 = p_trunk.topk(min(2, p_trunk.shape[-1]), dim=-1).values
                margin = top2[:, 0] - top2[:, 1] if p_trunk.shape[-1] >= 2 else top2[:, 0]
                w_blend = self.krf_alpha_ * torch.sigmoid(
                    (self.krf_tau_ - margin) / 0.20
                ).unsqueeze(-1)
                p_out = (1.0 - w_blend) * p_trunk + w_blend * p_krf
            else:
                p_out = p_trunk

            p_out = p_out.clamp(1e-7, 1.0)
            p_out = p_out / p_out.sum(dim=-1, keepdim=True)
            probs_chunks.append(p_out.cpu().numpy())
        return np.vstack(probs_chunks)

    def predict(self, X: object) -> np.ndarray:
        idx = np.argmax(self.predict_proba(X), axis=1)
        return self.classes_[idx]

    @torch.no_grad()
    def feature_gates(self) -> np.ndarray:
        return self.module_.g_global.detach().clamp(0.0, 1.0).cpu().numpy()
