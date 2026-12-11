"""Faithful PyTorch GPU implementation of Vanilla TabM-mini (Gorishniy et al., ICLR 2025).

Designed specifically as an unconfounded SOTA neural baseline on the exact same
`TargetAwareTypedPreprocessor` (PLE_t + RankGauss + OOF TE) + PLR front-end as
`GateTabMClassifier`, isolating the marginal contribution of GateTabM's novel components
(Prox-SGD MCP global gate, DNOF `w_div`, Pre-LN SwiGLU, regularized GAM skip, and KRF).

Key fidelity points to Gorishniy et al. (ICLR 2025, §3.2):
1. Single first-layer Rademacher multiplicative adapter `r0 ~ Uniform({-1, +1})` of shape
   `(k_members, in_dim)` (`k_members = 32` default; NO hidden-layer `(r_l, s_l)` adapters;
   always-Rademacher initialization is used intentionally after our custom PLE_t/PLR front end).
2. Shared `n_layers = 3` MLP trunk (`Linear -> ReLU -> Dropout`, width `hidden_dim = 512`).
3. Independent per-member linear output heads `(k, H, C)` and `(k, C)`.
4. Independent per-member cross-entropy loss (never averaging logits before loss).
5. AdamW (`lr = 2e-3`, `weight_decay = 3e-4`, `dropout = 0.10`, `batch_size = 256`).
6. Optional post-hoc `KRFCorrector` hook (`fit_krf=True`) so we can also test `TabM-mini + KRF`
   at zero extra trunk training cost.
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from sklearn.model_selection import StratifiedShuffleSplit
import torch
import torch.nn as nn
import torch.nn.functional as F

from neuro_decision.models.gate_tabm import DEFAULT_TEMP_GRID, select_n_bins
from neuro_decision.models.krf import KRFCorrector
from neuro_decision.models.preprocessing import TargetAwareTypedPreprocessor


class _VanillaTabMMiniModule(nn.Module):
    """Faithful TabM-mini (Gorishniy et al., ICLR 2025) with matched PLE/PLR front-end."""

    def __init__(
        self,
        d_cont: int,
        d_compact: int,
        n_bins: int,
        n_classes: int,
        feat_emb: int = 16,
        n_freq: int = 8,
        k_members: int = 32,
        hidden_dim: int = 512,
        n_layers: int = 3,
        dropout: float = 0.10,
        freq_init_std: float = 0.08,
    ) -> None:
        super().__init__()
        self.d_cont = d_cont
        self.d_compact = d_compact
        if d_cont + d_compact <= 0:
            raise ValueError("VanillaTabMMiniTorch requires at least one feature column.")
        self.feat_emb = feat_emb
        self.k_members = k_members
        self.use_plr = n_freq > 0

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

        # TabM-mini signature: ONE Rademacher {-1, +1} adapter at layer 0 ONLY
        r0 = torch.randint(0, 2, (k_members, in_dim)).float() * 2.0 - 1.0
        self.r0 = nn.Parameter(r0)

        # Shared MLP backbone across all k members (exact TabM-mini)
        layers: list[nn.Module] = []
        cur = in_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(cur, hidden_dim))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            cur = hidden_dim
        self.backbone = nn.Sequential(*layers)

        # Per-member linear prediction heads: (k, H, C) and (k, C)
        self.head_W = nn.Parameter(
            torch.randn(k_members, hidden_dim, n_classes) * math.sqrt(1.0 / hidden_dim)
        )
        self.head_b = nn.Parameter(torch.zeros(k_members, n_classes))

    def forward(
        self,
        x_rg: torch.Tensor,
        x_ple: torch.Tensor,
        x_compact: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x_rg.shape[0]
        parts: list[torch.Tensor] = []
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
            parts.append(cont_emb.reshape(n, self.d_cont * self.feat_emb))
        if self.d_compact > 0:
            parts.append(x_compact)
        x = torch.cat(parts, dim=-1)  # (N, in_dim)

        # Apply layer-0 Rademacher adapter -> (k, N, in_dim)
        xk = x.unsqueeze(0) * self.r0.unsqueeze(1)
        h = self.backbone(xk)  # (k, N, H)
        logits = torch.einsum("knh,khc->knc", h, self.head_W) + self.head_b.unsqueeze(1)
        h_pool = F.normalize(h.mean(dim=0), p=2, dim=-1)
        return logits, h_pool


class VanillaTabMMiniTorch:
    """Scikit-learn-compatible PyTorch GPU wrapper for faithful Vanilla TabM-mini."""

    def __init__(
        self,
        k_members: int = 32,
        hidden_dim: int = 512,
        n_layers: int = 3,
        dropout: float = 0.10,
        lr: float = 2e-3,
        weight_decay: float = 3e-4,
        batch_size: int = 256,
        epochs: int = 120,
        patience: int = 20,
        val_fraction: float = 0.15,
        use_ple_t: bool = True,
        use_plr: bool = True,
        fit_krf: bool = False,
        krf_k: int = 64,
        krf_steps: int = 3,
        max_krf_bank: int = 12000,
        device: str | None = None,
        seed: int = 0,
    ) -> None:
        self.k_members = k_members
        self.hidden_dim = hidden_dim
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.val_fraction = val_fraction
        self.use_ple_t = use_ple_t
        self.use_plr = use_plr
        self.fit_krf = fit_krf
        self.krf_k = krf_k
        self.krf_steps = krf_steps
        self.max_krf_bank = max_krf_bank
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.seed = seed

        self.prep_: TargetAwareTypedPreprocessor | None = None
        self.module_: _VanillaTabMMiniModule | None = None
        self.classes_: np.ndarray | None = None
        self.best_temp_: float = 1.0
        self.best_epoch_: int = 0
        self.krf_: KRFCorrector | None = None
        self.diagnostics_: dict[str, float | int] = {}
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
        bs: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        self.module_.eval()
        logits_chunks = []
        pool_chunks = []
        n = t_rg.shape[0]
        for start in range(0, n, bs):
            sl = slice(start, start + bs)
            lg, hp = self.module_(t_rg[sl], t_ple[sl], t_comp[sl])
            logits_chunks.append(lg)
            pool_chunks.append(hp)
        return torch.cat(logits_chunks, dim=1), torch.cat(pool_chunks, dim=0)

    def fit(
        self,
        X: object,
        y: np.ndarray,
        cat_cols: Sequence[object] | None = None,
        X_val: object | None = None,
        y_val: np.ndarray | None = None,
    ) -> "VanillaTabMMiniTorch":
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)

        y_raw = np.asarray(y)
        self.classes_, y_idx = np.unique(y_raw, return_inverse=True)
        n_classes = len(self.classes_)
        if n_classes < 2:
            raise ValueError(f"VanillaTabMMiniTorch requires >=2 classes, got {n_classes}.")
        y_idx = y_idx.astype(np.int64)

        if X_val is not None and y_val is not None:
            y_v_raw = np.asarray(y_val)
            v_idx = np.searchsorted(self.classes_, y_v_raw)
            valid = (v_idx < n_classes) & (
                self.classes_[np.minimum(v_idx, n_classes - 1)] == y_v_raw
            )
            if not np.all(valid):
                raise ValueError("Validation targets contain unseen classes.")
            X_tr_raw, y_tr_np = X, y_idx
            X_val_raw, y_val_np = X_val, v_idx.astype(np.int64)
            use_val = len(y_val_np) > 0
        else:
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
                X_tr_raw, y_tr_np = self._subset_rows(X, tr_idx), y_idx[tr_idx]
                X_val_raw, y_val_np = self._subset_rows(X, val_idx), y_idx[val_idx]
            else:
                X_tr_raw, y_tr_np = X, y_idx
                X_val_raw, y_val_np = None, None

        n_tr = len(X_tr_raw)
        n_bins = select_n_bins(n_tr, X_tr_raw.shape[1])
        self.prep_ = TargetAwareTypedPreprocessor(
            n_bins=n_bins, use_ple_t=self.use_ple_t, seed=self.seed
        )
        rg_tr, ple_tr, comp_tr = self.prep_.fit_transform(X_tr_raw, y_tr_np, cat_cols=cat_cols)
        d_cont = rg_tr.shape[1]
        d_compact = comp_tr.shape[1]

        # Guard wide-d VRAM/param explosion (e.g., Bioresponse d=419) cleanly
        feat_emb = 4 if d_cont > 80 else (8 if d_cont > 25 else 16)
        n_freq = (4 if d_cont > 80 else 8) if self.use_plr else 0

        t_rg_tr = torch.from_numpy(rg_tr).to(self.device)
        t_ple_tr = torch.from_numpy(ple_tr).to(self.device)
        t_comp_tr = torch.from_numpy(comp_tr).to(self.device)
        t_y_tr = torch.from_numpy(y_tr_np).long().to(self.device)

        if use_val:
            rg_v, ple_v, comp_v = self.prep_.transform(X_val_raw)
            t_rg_v = torch.from_numpy(rg_v).to(self.device)
            t_ple_v = torch.from_numpy(ple_v).to(self.device)
            t_comp_v = torch.from_numpy(comp_v).to(self.device)
            t_y_v = torch.from_numpy(y_val_np).long().to(self.device)

        self.module_ = _VanillaTabMMiniModule(
            d_cont=d_cont,
            d_compact=d_compact,
            n_bins=n_bins,
            n_classes=n_classes,
            feat_emb=feat_emb,
            n_freq=n_freq,
            k_members=self.k_members,
            hidden_dim=self.hidden_dim,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)

        opt = torch.optim.AdamW(
            self.module_.parameters(), lr=self.lr, weight_decay=self.weight_decay
        )
        bs = min(self.batch_size, n_tr)
        best_val_loss = float("inf")
        best_state: dict[str, torch.Tensor] | None = None
        self.best_epoch_ = self.epochs - 1
        stale = 0

        for epoch in range(self.epochs):
            self.module_.train()
            order = torch.randperm(n_tr, device=self.device)
            for start in range(0, n_tr, bs):
                idx = order[start : start + bs]
                logits, _ = self.module_(t_rg_tr[idx], t_ple_tr[idx], t_comp_tr[idx])
                k, bn, c = logits.shape
                loss = F.cross_entropy(
                    logits.reshape(k * bn, c),
                    t_y_tr[idx].unsqueeze(0).expand(k, bn).reshape(k * bn),
                )
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.module_.parameters(), 5.0)
                opt.step()

            if use_val:
                v_bs = max(bs * 4, 1024)
                val_logits, _ = self._eval_trunk(t_rg_v, t_ple_v, t_comp_v, v_bs)
                v_probs = F.softmax(val_logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                v_probs = v_probs / v_probs.sum(dim=-1, keepdim=True)
                v_loss = float(F.nll_loss(v_probs.log(), t_y_v).item())
                if v_loss < best_val_loss - 1e-4:
                    best_val_loss = v_loss
                    best_state = {
                        k_: v_.detach().cpu().clone()
                        for k_, v_ in self.module_.state_dict().items()
                    }
                    self.best_epoch_ = epoch
                    stale = 0
                else:
                    stale += 1
                    if stale >= self.patience:
                        break

        if best_state is not None:
            self.module_.load_state_dict(
                {k_: v_.to(self.device) for k_, v_ in best_state.items()}
            )

        self.best_temp_ = 1.0
        self.krf_ = None
        self.krf_diagnostics_ = {}
        self.diagnostics_ = {
            "d_cont": int(d_cont),
            "d_compact": int(d_compact),
            "n_params": int(sum(p.numel() for p in self.module_.parameters())),
            "best_epoch": int(self.best_epoch_),
            "feat_emb": int(feat_emb),
            "n_freq": int(n_freq),
        }

        if use_val:
            eval_bs = max(bs * 4, 1024)
            val_logits, z_val = self._eval_trunk(t_rg_v, t_ple_v, t_comp_v, eval_bs)
            best_t = 1.0
            best_t_nll = float("inf")
            best_p_trunk: torch.Tensor | None = None
            for cand_t in DEFAULT_TEMP_GRID:
                p_c = F.softmax(val_logits / cand_t, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
                p_c = p_c / p_c.sum(dim=-1, keepdim=True)
                nll_c = float(F.nll_loss(p_c.log(), t_y_v).item())
                if nll_c < best_t_nll:
                    best_t_nll = nll_c
                    best_t = cand_t
                    best_p_trunk = p_c
            self.best_temp_ = float(best_t)

            if self.fit_krf and n_tr >= 32 and best_p_trunk is not None:
                _, z_tr = self._eval_trunk(t_rg_tr, t_ple_tr, t_comp_tr, eval_bs)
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
                self.krf_diagnostics_ = dict(krf.diagnostics_)
        return self

    @torch.no_grad()
    def predict_proba_bundle(self, X: object) -> dict[str, np.ndarray]:
        """Single forward pass returning trunk raw, trunk T-scaled, and optional +KRF probs."""
        rg, ple, comp = self.prep_.transform(X)
        t_rg = torch.from_numpy(rg).to(self.device)
        t_ple = torch.from_numpy(ple).to(self.device)
        t_comp = torch.from_numpy(comp).to(self.device)

        logits, z_q = self._eval_trunk(t_rg, t_ple, t_comp, bs=2048)
        p_raw = F.softmax(logits, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
        p_raw = p_raw / p_raw.sum(dim=-1, keepdim=True)

        p_cal = F.softmax(logits / self.best_temp_, dim=-1).mean(dim=0).clamp(1e-7, 1.0)
        p_cal = p_cal / p_cal.sum(dim=-1, keepdim=True)

        if self.krf_ is not None and self.krf_.is_active:
            p_krf_raw = self.krf_.apply(z_q, p_raw)
            p_krf_cal = self.krf_.apply(z_q, p_cal)
        else:
            p_krf_raw = p_raw
            p_krf_cal = p_cal

        return {
            "trunk_raw": p_raw.cpu().numpy(),
            "trunk_cal": p_cal.cpu().numpy(),
            "krf_raw": p_krf_raw.cpu().numpy(),
            "krf_cal": p_krf_cal.cpu().numpy(),
        }

    @torch.no_grad()
    def predict_proba(
        self,
        X: object,
        apply_krf: bool = False,
        apply_temp: bool = True,
    ) -> np.ndarray:
        bundle = self.predict_proba_bundle(X)
        if apply_krf:
            return bundle["krf_cal"] if apply_temp else bundle["krf_raw"]
        return bundle["trunk_cal"] if apply_temp else bundle["trunk_raw"]

    def predict(
        self,
        X: object,
        apply_krf: bool = False,
        apply_temp: bool = True,
    ) -> np.ndarray:
        probs = self.predict_proba(X, apply_krf=apply_krf, apply_temp=apply_temp)
        return self.classes_[np.argmax(probs, axis=1)]
