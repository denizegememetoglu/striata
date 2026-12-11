"""PyTorch GPU implementation of GateTabM v0.5 (pruned successor to DendroGateNet v0.4).

Causal pruning from the 8-arm v0.4 LOO ablation (`results/kaggle_v04_loo_ablation.md`)
and full architecture review (`research/24-neon-v05-review.md`):
1. Pruned dead weight: removed `Dendritic AND` (`sigmoid(u/tau) * sigmoid(v/tau)`) and
   its `tau_c` annealing schedule after LOO proved 100% SwiGLU improved BOTH real-table
   accuracy (+0.19%) and NLL (-0.0023). Renamed honestly to `GateTabM`.
2. Unified continuous aspect-ratio regularization (zero dataset-specific `if`-cliffs):
   governed by a single dimensionless inner-train scalar
       s(n_tr, d_total) = min(1.0, sqrt(n_tr / (25 * max(d_total, 1)))) in (0, 1].
   - Column-wise feature dropout on gated inputs: p_feat = 0.30 * (1 - s).
   - Post-gate GAM skip (`skip_W`) ALWAYS receives `Dropout(dropout)` plus ridge-scaled
     L2 decay `wd * max(1.0, in_dim / (0.08 * n_tr))`.
   - Smooth periodic frequency budget: `n_freq = round(base_n_freq * s^2)`.
   - Smooth MCP attenuation under low n/d while staying strictly inside the active MCP
     region for all s in (0, 1]: `mcp_lam_eff = mcp_lam * s`,
     `mcp_gamma_eff = mcp_gamma / max(s, 0.25)` (anchoring `flat = gamma * lam`), and
     `g_init_eff = min(g_init + (0.58 - g_init) * (1 - s), 0.90 * flat)`.
3. Retained every causally verified winner from v0.4:
   - `TargetAwareTypedPreprocessor` (`PLE_t`, tie-aware RankGauss, OOF TE, fixed 1-col binary cats).
   - AdamW-free Euclidean Proximal-SGD MCP global Go/NoGo feature gate.
   - DNOF per-member diverse feature gates (`w_div`) + TabM Rademacher `stem_r`.
   - Pre-LN Residual SwiGLU BatchEnsemble trunk with independent per-member CE loss.
   - Composable post-hoc `KRFCorrector` (`src/neuro_decision/models/krf.py`), decoupled so
     both pure parametric `GateTabM (Trunk)` and `GateTabM + KRF` are extracted from one fit.
4. Fair benchmark support:
   - Accepts explicit `(X_val, y_val)` in `.fit(...)` so every baseline shares the exact same
     85/15 inner split.
   - Supports optional `n_inner_folds > 1` OOF bagging for separate bagged tracks.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedKFold, StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_decision.models.krf import KRFCorrector
from neuro_decision.models.preprocessing import TargetAwareTypedPreprocessor

DEFAULT_TEMP_GRID = (0.75, 0.85, 0.92, 1.0, 1.10, 1.25, 1.45)


def count_trainable_params(module: nn.Module) -> int:
    """Count trainable parameters across any neural arm (requires_grad + active g_global, no double-count)."""
    seen: set[int] = set()
    total = 0
    for p in module.parameters():
        if p.requires_grad and id(p) not in seen:
            seen.add(id(p))
            total += int(p.numel())
    g = getattr(module, "g_global", None)
    if (
        isinstance(g, torch.Tensor)
        and bool(getattr(module, "use_mcp_gate", False))
        and id(g) not in seen
    ):
        seen.add(id(g))
        total += int(g.numel())
    return total


def build_gate_provenance(
    prep: TargetAwareTypedPreprocessor,
    module: "_GateTabMModule",
) -> dict[str, object]:
    """Gate-to-raw-feature provenance diagnostics; never raises (diagnostics must not abort a fit)."""
    try:
        return _build_gate_provenance_impl(prep, module)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}


def _build_gate_provenance_impl(
    prep: TargetAwareTypedPreprocessor,
    module: "_GateTabMModule",
) -> dict[str, object]:
    """Compute exact gate-to-raw-feature provenance diagnostics for a fitted GateTabM module."""
    with torch.no_grad():
        g_np = module.g_global.detach().clamp(0.0, 1.0).cpu().numpy()
    d_total = int(len(g_np))
    eng_to_raw = [int(i) for i in prep.gated_col_to_raw_idx_]
    if len(eng_to_raw) != d_total:
        raise ValueError(
            f"Gate provenance mismatch: len(gated_col_to_raw_idx_)={len(eng_to_raw)} != d_total={d_total}"
        )
    zero_mask = g_np == 0.0
    zero_eng_indices = [int(i) for i in np.flatnonzero(zero_mask)]
    n_raw = int(prep.n_raw_features_)
    raw_to_eng: dict[int, list[int]] = {r: [] for r in range(n_raw)}
    for eng_i, raw_i in enumerate(eng_to_raw):
        raw_to_eng.setdefault(raw_i, []).append(eng_i)
    fully_zeroed_raw = [
        int(r)
        for r in range(n_raw)
        if raw_to_eng[r] and all(bool(zero_mask[e]) for e in raw_to_eng[r])
    ]
    return {
        "n_gated_cols": d_total,
        "n_exact_zero_gates": len(zero_eng_indices),
        "zero_gate_col_indices": zero_eng_indices,
        "eng_col_to_raw_idx": eng_to_raw,
        "n_raw_features": n_raw,
        "n_raw_features_fully_zeroed": len(fully_zeroed_raw),
        "fully_zeroed_raw_indices": fully_zeroed_raw,
    }


def _mcp_prox_inplace(g: torch.Tensor, eta: float, lam: float, gamma: float) -> None:
    """Closed-form Euclidean Minimax Concave Penalty (MCP) proximal map clamped to [0, 1]."""
    with torch.no_grad():
        if lam <= 0.0:
            g.clamp_(0.0, 1.0)
            return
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


def select_n_bins(n_tr: int, raw_d: int) -> int:
    """Deterministic PLE_t bin count chosen strictly from inner-train shape."""
    ratio = float(n_tr) / float(max(raw_d, 1))
    if n_tr < 4000 or ratio < 25.0:
        return 8
    if n_tr < 9000:
        return 12
    return 16


def compute_aspect_scale(n_tr: int, d_total: int) -> float:
    """Dimensionless sample-to-feature pressure scalar s in (0, 1]."""
    ratio = float(n_tr) / (25.0 * float(max(d_total, 1)))
    return float(min(1.0, math.sqrt(max(ratio, 1e-6))))


def select_adaptive_capacity_v5(
    n_tr: int,
    d_cont: int,
    d_compact: int,
    n_bins: int,
    use_plr: bool = True,
) -> dict[str, float | int]:
    """Deterministic capacity + continuous s(n, d) regularization from inner-train shape."""
    d_total = max(d_cont + d_compact, 1)
    ratio = float(n_tr) / float(d_total)
    aspect_s = compute_aspect_scale(n_tr, d_total)

    if n_tr < 4000 or ratio < 25.0:
        tier = 0
        base_n_freq = 4
        feat_emb = 4 if d_cont > 80 else (8 if d_cont > 25 else 12)
        hidden_dim = 128
        n_layers = 2
        n_members = 12
        dropout = 0.25
        weight_decay = 3e-3
        lr = 1.5e-3
        batch_size = 128
    elif n_tr < 9000:
        tier = 1
        base_n_freq = 6
        feat_emb = 6 if d_cont > 80 else (10 if d_cont > 30 else 14)
        hidden_dim = 192
        n_layers = 2
        n_members = 16
        dropout = 0.22
        weight_decay = 2e-3
        lr = 1.6e-3
        batch_size = 192
    else:
        tier = 2
        base_n_freq = 8
        feat_emb = 8 if d_cont > 80 else 16
        hidden_dim = 192 if d_total <= 14 else 256
        n_layers = 3
        n_members = 16
        dropout = 0.20
        weight_decay = 1.5e-3
        lr = 1.6e-3
        batch_size = 256

    n_freq = int(round(base_n_freq * (aspect_s ** 2))) if use_plr else 0
    feat_dropout = float(0.30 * (1.0 - aspect_s))
    in_dim = d_cont * feat_emb + d_compact
    skip_wd = float(weight_decay * max(1.0, float(in_dim) / (0.08 * float(max(n_tr, 1)))))

    return {
        "tier": tier,
        "n_bins": int(n_bins),
        "base_n_freq": int(base_n_freq),
        "n_freq": int(n_freq),
        "feat_emb": int(feat_emb),
        "hidden_dim": int(hidden_dim),
        "n_layers": int(n_layers),
        "n_members": int(n_members),
        "dropout": float(dropout),
        "feat_dropout": feat_dropout,
        "weight_decay": float(weight_decay),
        "skip_wd": skip_wd,
        "aspect_s": aspect_s,
        "lr": float(lr),
        "batch_size": int(batch_size),
    }


class _GateTabMBlock(nn.Module):
    """Pre-LN Residual SwiGLU BatchEnsemble block with per-member adapters (r_m, s_m)."""

    def __init__(
        self,
        hidden_dim: int,
        n_members: int,
        n_layers: int,
        dropout: float = 0.20,
    ) -> None:
        super().__init__()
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

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        x = self.norm(h) * self.r_m.unsqueeze(1)
        u = self.W1(x) + self.b1.unsqueeze(1)
        v = self.W2(x) + self.b2.unsqueeze(1)
        act = F.silu(u) * v
        gated = self.drop(act * self.s_m.unsqueeze(1))
        delta = self.W_out(gated) + self.b_out.unsqueeze(1)
        return h + delta


class _GateTabMModule(nn.Module):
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
        dropout: float = 0.20,
        feat_dropout: float = 0.0,
        g_init: float = 0.40,
        freq_init_std: float = 0.08,
        use_plr: bool = True,
        use_mcp_gate: bool = True,
        use_diversity: bool = True,
        use_gam_skip: bool = True,
    ) -> None:
        super().__init__()
        self.d_cont = d_cont
        self.d_compact = d_compact
        self.d_total = d_cont + d_compact
        if self.d_total <= 0:
            raise ValueError("GateTabM requires at least one feature column.")
        self.feat_emb = feat_emb
        self.n_members = n_members
        self.n_classes = n_classes
        self.hidden_dim = hidden_dim
        self.feat_dropout = float(feat_dropout)
        self.use_plr = use_plr and (n_freq > 0)
        self.use_mcp_gate = use_mcp_gate
        self.use_diversity = use_diversity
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
            self.g_global = nn.Parameter(torch.full((self.d_total,), float(g_init)))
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
                _GateTabMBlock(
                    hidden_dim=hidden_dim,
                    n_members=n_members,
                    n_layers=n_layers,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.final_norm = nn.LayerNorm(hidden_dim)
        self.head_W = nn.Linear(hidden_dim, n_classes, bias=False)
        self.head_b = nn.Parameter(torch.zeros(n_members, n_classes))

        # Regularized post-gate additive GAM linear skip
        if self.use_gam_skip:
            self.skip_drop = nn.Dropout(dropout)
            self.skip_W = nn.Linear(in_dim, n_classes, bias=False)
            nn.init.normal_(self.skip_W.weight, std=0.02 / math.sqrt(max(in_dim, 1)))
        else:
            self.skip_drop = None
            self.skip_W = None

    def forward(
        self,
        x_rg: torch.Tensor,
        x_ple: torch.Tensor,
        x_compact: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x_rg.shape[0]
        g_glob = self.g_global.clamp(0.0, 1.0)  # (d_total,)
        if self.w_div is not None:
            d_m = 2.0 * torch.sigmoid(self.w_div)  # (M, d_total)
            G = g_glob.unsqueeze(0) * d_m  # (M, d_total)
        else:
            G = g_glob.unsqueeze(0).expand(self.n_members, -1)

        # Column-wise feature dropout (RF-style colsample) active when s < 1 during training
        if self.training and self.feat_dropout > 0.0:
            keep_prob = 1.0 - self.feat_dropout
            mask = (
                torch.rand((self.n_members, n, self.d_total), device=G.device)
                < keep_prob
            ).to(G.dtype) / keep_prob
            G_eff = G.unsqueeze(1) * mask  # (M, N, d_total)
        else:
            G_eff = G.unsqueeze(1)  # (M, 1, d_total)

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
            )  # (N, d_cont, feat_emb)
            G_cont = G_eff[:, :, : self.d_cont].unsqueeze(-1)  # (M, 1 or N, d_cont, 1)
            gated_parts.append(
                (cont_emb.unsqueeze(0) * G_cont).reshape(
                    self.n_members, n, self.d_cont * self.feat_emb
                )
            )
        if self.d_compact > 0:
            G_comp = G_eff[:, :, self.d_cont :]  # (M, 1 or N, d_compact)
            gated_parts.append(x_compact.unsqueeze(0) * G_comp)

        x_gated = torch.cat(gated_parts, dim=-1)  # (M, N, in_dim)
        x_stem = x_gated * self.stem_r.unsqueeze(1) if self.stem_r is not None else x_gated
        h = (
            F.silu(self.stem_W(x_stem) + self.stem_b.unsqueeze(1))
            * self.stem_s.unsqueeze(1)
        )
        for blk in self.blocks:
            h = blk(h)

        h_norm = self.final_norm(h)
        logits = self.head_W(h_norm) + self.head_b.unsqueeze(1)
        if self.skip_W is not None:
            logits = logits + self.skip_W(self.skip_drop(x_gated))
        h_pool = F.normalize(h_norm.mean(dim=0), p=2, dim=-1)
        return logits, h_pool


class GateTabMClassifier:
    """Scikit-learn-compatible PyTorch GPU classifier for GateTabM v0.5 (+ optional KRF)."""

    def __init__(
        self,
        epochs: int = 120,
        mcp_lam: float = 0.10,
        mcp_gamma: float = 6.5,
        g_init: float = 0.40,
        gate_integral_target: float = 24.0,
        val_fraction: float = 0.15,
        n_inner_folds: int = 1,
        patience: int = 20,
        use_ple_t: bool = True,
        use_plr: bool = True,
        use_mcp_gate: bool = True,
        use_diversity: bool = True,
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
        self.val_fraction = val_fraction
        self.n_inner_folds = max(int(n_inner_folds), 1)
        self.patience = patience
        self.use_ple_t = use_ple_t
        self.use_plr = use_plr
        self.use_mcp_gate = use_mcp_gate
        self.use_diversity = use_diversity
        self.use_gam_skip = use_gam_skip
        self.use_krf = use_krf
        self.krf_k = krf_k
        self.krf_steps = krf_steps
        self.max_krf_bank = max_krf_bank
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.classes_: np.ndarray | None = None
        self.preps_: list[TargetAwareTypedPreprocessor] = []
        self.modules_: list[_GateTabMModule] = []
        self.capacities_: list[dict[str, float | int]] = []
        self.best_temp_: float = 1.0
        self.best_epoch_: int = 0
        self.krf_: KRFCorrector | None = None
        self.krfs_: list[KRFCorrector | None] = []
        self.gate_diagnostics_: dict[str, float | int] = {}
        self.gate_provenance_: dict[str, object] = {}
        self.krf_diagnostics_: dict[str, float] = {}

    @staticmethod
    def _subset_rows(X: object, idx: np.ndarray) -> object:
        if hasattr(X, "iloc"):
            return X.iloc[idx]
        return np.asarray(X)[idx]

    def _encode_targets(self, y: np.ndarray, fit_classes: bool = False) -> np.ndarray:
        y_raw = np.asarray(y)
        if fit_classes:
            self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
            if len(self.classes_) < 2:
                raise ValueError(
                    f"GateTabMClassifier requires at least 2 classes, got {len(self.classes_)}."
                )
            return y_idx.astype(np.int64)
        idx = np.searchsorted(self.classes_, y_raw)
        valid = (idx < len(self.classes_)) & (self.classes_[np.minimum(idx, len(self.classes_) - 1)] == y_raw)
        if not np.all(valid):
            raise ValueError("Validation targets contain unseen classes absent from training.")
        return idx.astype(np.int64)

    @staticmethod
    @torch.no_grad()
    def _eval_module(
        module: _GateTabMModule,
        t_rg: torch.Tensor,
        t_ple: torch.Tensor,
        t_comp: torch.Tensor,
        bs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        module.eval()
        logits_chunks = []
        pool_chunks = []
        n = t_rg.shape[0]
        for start in range(0, n, bs):
            sl = slice(start, start + bs)
            lg, hp = module(t_rg[sl], t_ple[sl], t_comp[sl])
            logits_chunks.append(lg)
            pool_chunks.append(hp)
        return torch.cat(logits_chunks, dim=1), torch.cat(pool_chunks, dim=0)

    def _fit_single_member(
        self,
        X_tr_raw: object,
        y_tr_np: np.ndarray,
        X_val_raw: object | None,
        y_val_np: np.ndarray | None,
        cat_cols: Sequence[object] | None,
        n_classes: int,
        fold_seed: int,
    ) -> tuple[
        TargetAwareTypedPreprocessor,
        _GateTabMModule,
        dict[str, float | int],
        dict[str, float | int],
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor,
    ]:
        torch.manual_seed(fold_seed)
        np.random.seed(fold_seed)

        n_tr = len(X_tr_raw)
        raw_d = X_tr_raw.shape[1]
        n_bins = select_n_bins(n_tr, raw_d)

        prep = TargetAwareTypedPreprocessor(
            n_bins=n_bins, use_ple_t=self.use_ple_t, seed=fold_seed
        )
        rg_tr, ple_tr, comp_tr = prep.fit_transform(X_tr_raw, y_tr_np, cat_cols=cat_cols)

        d_cont = rg_tr.shape[1]
        d_compact = comp_tr.shape[1]
        cap = select_adaptive_capacity_v5(
            n_tr=n_tr,
            d_cont=d_cont,
            d_compact=d_compact,
            n_bins=n_bins,
            use_plr=self.use_plr,
        )
        aspect_s = float(cap["aspect_s"])
        mcp_lam_eff = float(self.mcp_lam * aspect_s)
        mcp_gamma_eff = float(self.mcp_gamma / max(aspect_s, 0.25))
        flat_eff = mcp_gamma_eff * mcp_lam_eff
        g_init_target = self.g_init + max(0.58 - self.g_init, 0.0) * (1.0 - aspect_s)
        g_init_eff = float(min(g_init_target, 0.90 * flat_eff)) if flat_eff > 0.0 else float(self.g_init)

        t_rg_tr = torch.from_numpy(rg_tr).to(self.device)
        t_ple_tr = torch.from_numpy(ple_tr).to(self.device)
        t_comp_tr = torch.from_numpy(comp_tr).to(self.device)
        t_y_tr = torch.from_numpy(y_tr_np).long().to(self.device)

        use_val = X_val_raw is not None and y_val_np is not None and len(y_val_np) > 0
        if use_val:
            rg_v, ple_v, comp_v = prep.transform(X_val_raw)
            t_rg_v = torch.from_numpy(rg_v).to(self.device)
            t_ple_v = torch.from_numpy(ple_v).to(self.device)
            t_comp_v = torch.from_numpy(comp_v).to(self.device)
            t_y_v = torch.from_numpy(y_val_np).long().to(self.device)

        module = _GateTabMModule(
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
            feat_dropout=float(cap["feat_dropout"]),
            g_init=g_init_eff,
            use_plr=self.use_plr,
            use_mcp_gate=self.use_mcp_gate,
            use_diversity=self.use_diversity,
            use_gam_skip=self.use_gam_skip,
        ).to(self.device)

        # Separate AdamW groups: exclude g_global entirely (Prox-SGD MCP), apply ridge-scaled wd to skip_W
        trunk_params = []
        skip_params = []
        for name, param in module.named_parameters():
            if name == "g_global":
                continue
            if name.startswith("skip_W"):
                skip_params.append(param)
            else:
                trunk_params.append(param)

        base_lr = float(cap["lr"])
        param_groups = [{"params": trunk_params, "weight_decay": float(cap["weight_decay"])}]
        if skip_params:
            param_groups.append({"params": skip_params, "weight_decay": float(cap["skip_wd"])})
        opt = torch.optim.AdamW(param_groups, lr=base_lr)
        grad_clip_params = trunk_params + skip_params

        bs = min(int(cap["batch_size"]), n_tr)
        steps_per_epoch = max(1, (n_tr + bs - 1) // bs)
        gate_lr_epoch_base = self.gate_integral_target / max(self.epochs * 0.525, 1.0)

        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        best_epoch = self.epochs - 1
        stale = 0
        prev_zero_mask = torch.zeros(module.d_total, dtype=torch.bool, device=self.device)
        revivals = 0
        cum_eta_g = 0.0
        best_cum_eta_g = 0.0
        gate_grad_mags: list[float] = []

        for epoch in range(self.epochs):
            frac = epoch / max(self.epochs - 1, 1)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * frac))
            for pg in opt.param_groups:
                pg["lr"] = base_lr * lr_mult
            eta_g_step = min(
                gate_lr_epoch_base * lr_mult / float(steps_per_epoch),
                0.25 * mcp_gamma_eff,
            )

            module.train()
            order = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                logits, _ = module(t_rg_tr[idx], t_ple_tr[idx], t_comp_tr[idx])
                m, bn, c = logits.shape
                loss = F.cross_entropy(
                    logits.reshape(m * bn, c),
                    t_y_tr[idx].unsqueeze(0).expand(m, bn).reshape(m * bn),
                )

                opt.zero_grad(set_to_none=True)
                if self.use_mcp_gate and module.g_global.grad is not None:
                    module.g_global.grad = None
                loss.backward()

                torch.nn.utils.clip_grad_norm_(grad_clip_params, 5.0)
                opt.step()

                if self.use_mcp_gate:
                    with torch.no_grad():
                        grad_g = module.g_global.grad
                        if grad_g is not None:
                            gate_grad_mags.append(float(grad_g.abs().median().item()))
                            z_g = module.g_global - eta_g_step * grad_g.clamp(-2.0, 2.0)
                        else:
                            z_g = module.g_global.clone()
                        _mcp_prox_inplace(
                            z_g, eta=eta_g_step, lam=mcp_lam_eff, gamma=mcp_gamma_eff
                        )
                        module.g_global.copy_(z_g)
                        cum_eta_g += eta_g_step

            if self.use_mcp_gate:
                with torch.no_grad():
                    cur_zero = module.g_global <= 1e-8
                    revivals += int((prev_zero_mask & (~cur_zero)).sum().item())
                    prev_zero_mask = cur_zero

            if use_val:
                v_bs = max(bs * 4, 1024)
                val_logits, _ = self._eval_module(module, t_rg_v, t_ple_v, t_comp_v, v_bs)
                v_probs = F.softmax(val_logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                v_probs = v_probs / v_probs.sum(dim=-1, keepdim=True)
                v_loss = float(F.nll_loss(v_probs.log(), t_y_v).item())

                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {
                        k: v.detach().cpu().clone() for k, v in module.state_dict().items()
                    }
                    best_epoch = epoch
                    best_cum_eta_g = cum_eta_g
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            module.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})
        else:
            best_cum_eta_g = cum_eta_g

        with torch.no_grad():
            g_np = module.g_global.detach().clamp(0.0, 1.0).cpu().numpy()
            diag: dict[str, float | int] = {
                "d_cont": int(d_cont),
                "d_compact": int(d_compact),
                "d_total": int(len(g_np)),
                "n_params": int(sum(p.numel() for p in module.parameters())),
                "n_zero_gates": int(np.sum(g_np <= 1e-6)),
                "n_flat_gates": int(np.sum(g_np >= flat_eff)),
                "gate_median": float(np.median(g_np)) if len(g_np) else 0.0,
                "cum_eta_g_best": float(best_cum_eta_g),
                "gate_grad_p50": float(np.median(gate_grad_mags)) if gate_grad_mags else 0.0,
                "revivals": int(revivals),
                "best_epoch": int(best_epoch),
                "aspect_s": aspect_s,
                "mcp_lam_eff": mcp_lam_eff,
                "mcp_gamma_eff": mcp_gamma_eff,
                "g_init_eff": g_init_eff,
                "n_freq": int(cap["n_freq"]),
                "feat_dropout": float(cap["feat_dropout"]),
                "skip_wd": float(cap["skip_wd"]),
            }

        eval_bs = max(bs * 4, 1024)
        _, z_tr = self._eval_module(module, t_rg_tr, t_ple_tr, t_comp_tr, eval_bs)
        if use_val:
            val_logits_best, z_val = self._eval_module(
                module, t_rg_v, t_ple_v, t_comp_v, eval_bs
            )
        else:
            val_logits_best, z_val = None, None

        return prep, module, cap, diag, val_logits_best, z_val, z_tr

    def fit(
        self,
        X: object,
        y: np.ndarray,
        cat_cols: Sequence[object] | None = None,
        X_val: object | None = None,
        y_val: np.ndarray | None = None,
    ) -> "GateTabMClassifier":
        y_idx = self._encode_targets(np.asarray(y), fit_classes=True)
        n_classes = len(self.classes_)
        n = len(X)

        self.preps_ = []
        self.modules_ = []
        self.capacities_ = []
        self.best_temp_ = 1.0
        self.best_epoch_ = 0
        self.krf_ = None
        self.krfs_ = []
        self.gate_diagnostics_ = {}
        self.gate_provenance_ = {}
        self.krf_diagnostics_ = {}

        # Case 1: Caller provided explicit (X_val, y_val) — exact parity protocol (Run 4)
        if X_val is not None and y_val is not None:
            y_val_idx = self._encode_targets(np.asarray(y_val), fit_classes=False)
            prep, module, cap, diag, val_logits, z_val, z_tr = self._fit_single_member(
                X_tr_raw=X,
                y_tr_np=y_idx,
                X_val_raw=X_val,
                y_val_np=y_val_idx,
                cat_cols=cat_cols,
                n_classes=n_classes,
                fold_seed=self.seed,
            )
            self.preps_.append(prep)
            self.modules_.append(module)
            self.capacities_.append(cap)
            self.gate_diagnostics_ = diag
            self.gate_provenance_ = build_gate_provenance(prep, module)
            self.best_epoch_ = int(diag["best_epoch"])
            self._calibrate_and_fit_krf(
                val_logits_list=[val_logits],
                y_val_np=y_val_idx,
                z_tr=z_tr,
                y_tr_np=y_idx,
                z_val=z_val,
                n_classes=n_classes,
            )
            return self

        # Case 2: Inner K-fold OOF bagging (separate bagged track, 100% OOF calibration)
        counts = np.bincount(y_idx)
        if self.n_inner_folds > 1 and n >= 200 and np.all(counts >= self.n_inner_folds):
            skf = StratifiedKFold(
                n_splits=self.n_inner_folds, shuffle=True, random_state=self.seed + 101
            )
            oof_probs_by_temp: dict[float, np.ndarray] = {
                t: np.zeros((n, n_classes), dtype=np.float64) for t in DEFAULT_TEMP_GRID
            }
            fold_krf_inputs: list[tuple[torch.Tensor, np.ndarray, torch.Tensor, torch.Tensor, np.ndarray]] = []
            diags: list[dict[str, float | int]] = []

            for f_i, (tr_idx, va_idx) in enumerate(skf.split(np.zeros(n), y_idx)):
                X_tr_f = self._subset_rows(X, tr_idx)
                X_va_f = self._subset_rows(X, va_idx)
                prep, module, cap, diag, val_logits, z_val, z_tr = self._fit_single_member(
                    X_tr_raw=X_tr_f,
                    y_tr_np=y_idx[tr_idx],
                    X_val_raw=X_va_f,
                    y_val_np=y_idx[va_idx],
                    cat_cols=cat_cols,
                    n_classes=n_classes,
                    fold_seed=self.seed + f_i * 37,
                )
                self.preps_.append(prep)
                self.modules_.append(module)
                self.capacities_.append(cap)
                diags.append(diag)
                with torch.no_grad():
                    for cand_t in DEFAULT_TEMP_GRID:
                        p_c = (
                            F.softmax(val_logits / cand_t, dim=-1)
                            .mean(dim=0)
                            .clamp(1e-7, 1.0)
                        )
                        p_c = p_c / p_c.sum(dim=-1, keepdim=True)
                        oof_probs_by_temp[cand_t][va_idx] = p_c.cpu().numpy()
                fold_krf_inputs.append(
                    (z_tr.detach(), y_idx[tr_idx], z_val.detach(), val_logits.detach(), y_idx[va_idx])
                )

            # Aggregate diagnostics across inner folds
            self.gate_diagnostics_ = {
                k: (
                    int(round(float(np.mean([d[k] for d in diags]))))
                    if isinstance(diags[0][k], int)
                    else float(np.mean([d[k] for d in diags]))
                )
                for k in diags[0]
            }
            self.gate_provenance_ = {
                "folds": [
                    build_gate_provenance(p, m)
                    for p, m in zip(self.preps_, self.modules_)
                ]
            }
            self.best_epoch_ = int(self.gate_diagnostics_["best_epoch"])

            # Select best global temperature on 100% OOF probabilities
            best_t = 1.0
            best_nll = float("inf")
            t_y_all = torch.from_numpy(y_idx).long().to(self.device)
            for cand_t in DEFAULT_TEMP_GRID:
                p_t = torch.from_numpy(oof_probs_by_temp[cand_t]).float().to(self.device)
                p_t = p_t.clamp(1e-7, 1.0)
                p_t = p_t / p_t.sum(dim=-1, keepdim=True)
                nll = float(F.nll_loss(p_t.log(), t_y_all).item())
                if nll < best_nll:
                    best_nll = nll
                    best_t = cand_t
            self.best_temp_ = float(best_t)

            # Fit per-fold KRF strictly on each fold's own training-disjoint val embeddings (Audit 25 P0-2)
            self.krfs_ = []
            if self.use_krf:
                krf_diags = []
                for f_i, (z_tr_f, y_tr_f, z_va_f, vl_f, y_va_f) in enumerate(fold_krf_inputs):
                    if z_tr_f.shape[0] < 32:
                        self.krfs_.append(None)
                        continue
                    with torch.no_grad():
                        p_va_cal = F.softmax(vl_f / self.best_temp_, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                        p_va_cal = p_va_cal / p_va_cal.sum(dim=-1, keepdim=True)
                    krf_f = KRFCorrector(
                        top_k=self.krf_k,
                        n_steps=self.krf_steps,
                        max_bank=self.max_krf_bank,
                        seed=self.seed + f_i * 37,
                    )
                    krf_f.fit(
                        z_tr=z_tr_f,
                        y_tr=torch.from_numpy(y_tr_f).long().to(self.device),
                        z_val=z_va_f,
                        p_val=p_va_cal,
                        y_val=torch.from_numpy(y_va_f).long().to(self.device),
                        n_classes=n_classes,
                    )
                    self.krfs_.append(krf_f)
                    krf_diags.append(krf_f.diagnostics_)
                if krf_diags:
                    self.krf_diagnostics_ = {
                        k: float(np.mean([d[k] for d in krf_diags])) for k in krf_diags[0]
                    }
            else:
                self.krfs_ = [None] * len(self.modules_)
            return self

        # Case 3: Single internal stratified split (default standalone mode)
        use_val = self.val_fraction > 0.0 and n >= 200
        if use_val:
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
            X_tr_raw = self._subset_rows(X, tr_idx)
            y_tr_np = y_idx[tr_idx]
            X_val_raw = self._subset_rows(X, val_idx)
            y_val_np = y_idx[val_idx]
        else:
            X_tr_raw = X
            y_tr_np = y_idx
            X_val_raw = None
            y_val_np = None

        prep, module, cap, diag, val_logits, z_val, z_tr = self._fit_single_member(
            X_tr_raw=X_tr_raw,
            y_tr_np=y_tr_np,
            X_val_raw=X_val_raw,
            y_val_np=y_val_np,
            cat_cols=cat_cols,
            n_classes=n_classes,
            fold_seed=self.seed,
        )
        self.preps_.append(prep)
        self.modules_.append(module)
        self.capacities_.append(cap)
        self.gate_diagnostics_ = diag
        self.gate_provenance_ = build_gate_provenance(prep, module)
        self.best_epoch_ = int(diag["best_epoch"])

        if use_val and val_logits is not None and z_val is not None:
            self._calibrate_and_fit_krf(
                val_logits_list=[val_logits],
                y_val_np=y_val_np,
                z_tr=z_tr,
                y_tr_np=y_tr_np,
                z_val=z_val,
                n_classes=n_classes,
            )
        return self

    @torch.no_grad()
    def _calibrate_and_fit_krf(
        self,
        val_logits_list: list[torch.Tensor],
        y_val_np: np.ndarray,
        z_tr: torch.Tensor,
        y_tr_np: np.ndarray,
        z_val: torch.Tensor,
        n_classes: int,
    ) -> None:
        t_y_v = torch.from_numpy(y_val_np).long().to(self.device)
        best_t = 1.0
        best_nll = float("inf")
        best_p_trunk: torch.Tensor | None = None

        for cand_t in DEFAULT_TEMP_GRID:
            p_acc = None
            for vl in val_logits_list:
                p_m = F.softmax(vl / cand_t, dim=-1).mean(dim=0)
                p_acc = p_m if p_acc is None else (p_acc + p_m)
            p_c = (p_acc / float(len(val_logits_list))).clamp(1e-7, 1.0)
            p_c = p_c / p_c.sum(dim=-1, keepdim=True)
            nll = float(F.nll_loss(p_c.log(), t_y_v).item())
            if nll < best_nll:
                best_nll = nll
                best_t = cand_t
                best_p_trunk = p_c

        self.best_temp_ = float(best_t)
        if self.use_krf and z_tr.shape[0] >= 32 and best_p_trunk is not None:
            t_y_tr = torch.from_numpy(y_tr_np).long().to(self.device)
            krf = KRFCorrector(
                top_k=self.krf_k,
                n_steps=self.krf_steps,
                max_bank=self.max_krf_bank,
                seed=self.seed,
            )
            krf.fit(
                z_tr=z_tr,
                y_tr=t_y_tr,
                z_val=z_val,
                p_val=best_p_trunk,
                y_val=t_y_v,
                n_classes=n_classes,
            )
            self.krf_ = krf
            self.krfs_ = [krf]
            self.krf_diagnostics_ = dict(krf.diagnostics_)
        else:
            self.krfs_ = [None] * len(self.modules_)

    @torch.no_grad()
    def predict_proba_bundle(self, X: object) -> dict[str, np.ndarray]:
        """Single forward pass returning trunk raw, trunk T-scaled, and +KRF probabilities."""
        p_raw_acc = None
        p_cal_acc = None
        p_krf_raw_acc = None
        p_krf_cal_acc = None
        temp = self.best_temp_
        krfs = self.krfs_ if len(self.krfs_) == len(self.modules_) else [self.krf_] * len(self.modules_)

        for prep, module, krf_m in zip(self.preps_, self.modules_, krfs):
            rg, ple, comp = prep.transform(X)
            t_rg = torch.from_numpy(rg).to(self.device)
            t_ple = torch.from_numpy(ple).to(self.device)
            t_comp = torch.from_numpy(comp).to(self.device)
            logits, z = self._eval_module(module, t_rg, t_ple, t_comp, bs=2048)

            p_r = F.softmax(logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
            p_r = p_r / p_r.sum(dim=-1, keepdim=True)
            p_c = F.softmax(logits / temp, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
            p_c = p_c / p_c.sum(dim=-1, keepdim=True)

            if krf_m is not None and krf_m.is_active:
                pk_r = krf_m.apply(z, p_r)
                pk_c = krf_m.apply(z, p_c)
            else:
                pk_r = p_r
                pk_c = p_c

            p_raw_acc = p_r if p_raw_acc is None else (p_raw_acc + p_r)
            p_cal_acc = p_c if p_cal_acc is None else (p_cal_acc + p_c)
            p_krf_raw_acc = pk_r if p_krf_raw_acc is None else (p_krf_raw_acc + pk_r)
            p_krf_cal_acc = pk_c if p_krf_cal_acc is None else (p_krf_cal_acc + pk_c)

        n_m = float(len(self.modules_))
        p_trunk_raw = (p_raw_acc / n_m).clamp(1e-7, 1.0)
        p_trunk_raw = p_trunk_raw / p_trunk_raw.sum(dim=-1, keepdim=True)
        p_trunk_cal = (p_cal_acc / n_m).clamp(1e-7, 1.0)
        p_trunk_cal = p_trunk_cal / p_trunk_cal.sum(dim=-1, keepdim=True)
        p_krf_raw = (p_krf_raw_acc / n_m).clamp(1e-7, 1.0)
        p_krf_raw = p_krf_raw / p_krf_raw.sum(dim=-1, keepdim=True)
        p_krf_cal = (p_krf_cal_acc / n_m).clamp(1e-7, 1.0)
        p_krf_cal = p_krf_cal / p_krf_cal.sum(dim=-1, keepdim=True)

        return {
            "trunk_raw": p_trunk_raw.cpu().numpy(),
            "trunk_cal": p_trunk_cal.cpu().numpy(),
            "krf_raw": p_krf_raw.cpu().numpy(),
            "krf_cal": p_krf_cal.cpu().numpy(),
        }

    @torch.no_grad()
    def predict_proba(
        self,
        X: object,
        apply_krf: bool | None = None,
        apply_temp: bool = True,
    ) -> np.ndarray:
        use_krf_flag = self.use_krf if apply_krf is None else bool(apply_krf)
        bundle = self.predict_proba_bundle(X)
        if use_krf_flag:
            return bundle["krf_cal"] if apply_temp else bundle["krf_raw"]
        return bundle["trunk_cal"] if apply_temp else bundle["trunk_raw"]

    def predict(
        self,
        X: object,
        apply_krf: bool | None = None,
        apply_temp: bool = True,
    ) -> np.ndarray:
        probs = self.predict_proba(X, apply_krf=apply_krf, apply_temp=apply_temp)
        return self.classes_[np.argmax(probs, axis=1)]
