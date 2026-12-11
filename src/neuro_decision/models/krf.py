"""Composable Confidence-Gated Kernel Residual Flow (KRF) post-hoc corrector.

Implements preconditioned sparse leave-one-out Kernel Residual Flow (Wave 3-15 §3)
paired with a TabTAGE-SC-L style margin confidence gate (Wave 4-18):

    C_{t+1} = C_t + eta * D_c^{-1} A^T (Y - A C_t),    D_c = diag(max(1, A^T 1))

Because D_c^{-1} A^T A is similar to D_c^{-1/2} A^T A D_c^{-1/2} and A^T A <= D_c by
Jensen's inequality, all eigenvalues lie in [0, 1], giving unconditional non-expansive
stability for eta in (0, 1].

Note (Audit 23 P1-3 transparency): C_ stores unconstrained boosted residual score vectors
(not simplex-constrained probabilities); at query time, the weighted sum a(x)^T C_ is
mapped onto the probability simplex via clamping to [1e-6, 1.0] and row renormalization.
Exact pre-clamp bounds (c_min, c_max, frac_out_of_simplex) are logged in `diagnostics_`.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def chunked_topk_cosine(
    q: torch.Tensor,
    k: torch.Tensor,
    top_k: int,
    exclude_self: bool = False,
    chunk_size: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-safe chunked exact top-k cosine similarity on GPU/CPU."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}.")
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    n_q = q.shape[0]
    n_k = k.shape[0]
    k_eff = min(top_k, n_k - 1 if exclude_self else n_k)
    if k_eff < 1:
        raise ValueError(f"Insufficient bank size {n_k} for exclude_self={exclude_self}.")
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
def fit_preconditioned_krf_scores(
    tr_sim: torch.Tensor,
    tr_idx: torch.Tensor,
    y_onehot: torch.Tensor,
    beta: float,
    n_steps: int = 3,
    eta: float = 0.5,
) -> torch.Tensor:
    """Compute unconstrained preconditioned LOO KRF score matrix C_T."""
    if not (0.0 < eta <= 1.0):
        raise ValueError(f"eta must lie in (0, 1] for non-expansive stability, got {eta}.")
    n_bank, n_classes = y_onehot.shape
    w = F.softmax(beta * tr_sim, dim=-1)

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


class KRFCorrector:
    """Standalone post-hoc confidence-gated KRF corrector compatible with any neural trunk."""

    def __init__(
        self,
        top_k: int = 64,
        n_steps: int = 3,
        eta: float = 0.5,
        max_bank: int = 12000,
        betas: tuple[float, ...] = (12.0, 22.0),
        taus: tuple[float, ...] = (0.45, 0.85, 2.0),
        alphas: tuple[float, ...] = (0.12, 0.25),
        min_val_gain: float = 3e-4,
        seed: int = 0,
    ) -> None:
        if top_k < 1:
            raise ValueError(f"top_k must be >= 1, got {top_k}.")
        if not (0.0 < eta <= 1.0):
            raise ValueError(f"eta must lie in (0, 1], got {eta}.")
        if max_bank < 2:
            raise ValueError(f"max_bank must be >= 2, got {max_bank}.")
        self.top_k = top_k
        self.n_steps = n_steps
        self.eta = eta
        self.max_bank = max_bank
        self.betas = betas
        self.taus = taus
        self.alphas = alphas
        self.min_val_gain = min_val_gain
        self.seed = seed

        self.alpha_: float = 0.0
        self.beta_: float = betas[0]
        self.tau_: float = taus[0]
        self.z_bank_: torch.Tensor | None = None
        self.C_: torch.Tensor | None = None
        self.diagnostics_: dict[str, float] = {}

    @property
    def is_active(self) -> bool:
        return self.alpha_ > 0.0 and self.z_bank_ is not None and self.C_ is not None

    @staticmethod
    def _prob_margin(probs: torch.Tensor) -> torch.Tensor:
        if probs.shape[-1] >= 2:
            top2 = probs.topk(2, dim=-1).values
            return top2[:, 0] - top2[:, 1]
        return probs[:, 0]

    @torch.no_grad()
    def fit(
        self,
        z_tr: torch.Tensor,
        y_tr: torch.Tensor,
        z_val: torch.Tensor,
        p_val: torch.Tensor,
        y_val: torch.Tensor,
        n_classes: int,
    ) -> "KRFCorrector":
        self.alpha_ = 0.0
        self.z_bank_ = None
        self.C_ = None

        p_val_c = p_val.clamp(1e-7, 1.0)
        p_val_c = p_val_c / p_val_c.sum(dim=-1, keepdim=True)
        trunk_val_nll = float(F.nll_loss(p_val_c.log(), y_val).item())

        n_tr = z_tr.shape[0]
        if n_tr < 32 or z_val.shape[0] == 0:
            self.diagnostics_ = {
                "trunk_val_nll": trunk_val_nll,
                "final_val_nll": trunk_val_nll,
                "alpha": 0.0,
                "beta": 0.0,
                "tau": 0.0,
                "c_min": 0.0,
                "c_max": 1.0,
                "frac_out_of_simplex": 0.0,
            }
            return self

        z_tr_n = F.normalize(z_tr, p=2, dim=-1)
        z_val_n = F.normalize(z_val, p=2, dim=-1)

        if n_tr > self.max_bank:
            rng = np.random.default_rng(self.seed + 777)
            keep = torch.from_numpy(
                rng.choice(n_tr, size=self.max_bank, replace=False)
            ).to(z_tr_n.device)
            z_bank = z_tr_n[keep]
            y_bank = y_tr[keep]
        else:
            z_bank = z_tr_n
            y_bank = y_tr

        y_oh = F.one_hot(y_bank, num_classes=n_classes).float()
        tr_sim, tr_idx = chunked_topk_cosine(
            z_bank, z_bank, top_k=self.top_k, exclude_self=True
        )
        val_sim, val_idx = chunked_topk_cosine(
            z_val_n, z_bank, top_k=self.top_k, exclude_self=False
        )
        margin_val = self._prob_margin(p_val_c)

        best_nll = trunk_val_nll
        best_cfg: tuple[float, float, float, torch.Tensor] | None = None
        c_min_val, c_max_val, frac_oos = 0.0, 1.0, 0.0

        for beta in self.betas:
            C_beta = fit_preconditioned_krf_scores(
                tr_sim=tr_sim,
                tr_idx=tr_idx,
                y_onehot=y_oh,
                beta=beta,
                n_steps=self.n_steps,
                eta=self.eta,
            )
            val_w = F.softmax(beta * val_sim, dim=-1)
            p_krf_val = (val_w.unsqueeze(-1) * C_beta[val_idx]).sum(dim=1).clamp(1e-6, 1.0)
            p_krf_val = p_krf_val / p_krf_val.sum(dim=-1, keepdim=True)

            for tau in self.taus:
                gate_v = torch.sigmoid((tau - margin_val) / 0.20).unsqueeze(-1)
                for alpha in self.alphas:
                    w_blend = alpha * gate_v
                    p_mix = ((1.0 - w_blend) * p_val_c + w_blend * p_krf_val).clamp(
                        1e-7, 1.0
                    )
                    p_mix = p_mix / p_mix.sum(dim=-1, keepdim=True)
                    nll = float(F.nll_loss(p_mix.log(), y_val).item())
                    if nll < best_nll - self.min_val_gain:
                        best_nll = nll
                        best_cfg = (alpha, beta, tau, C_beta)
                        c_min_val = float(C_beta.min().item())
                        c_max_val = float(C_beta.max().item())
                        oos = ((C_beta < 0.0) | (C_beta > 1.0)).float().mean().item()
                        frac_oos = float(oos)

        if best_cfg is not None:
            self.alpha_, self.beta_, self.tau_, C_best = best_cfg
            self.z_bank_ = z_bank.detach()
            self.C_ = C_best.detach()

        self.diagnostics_ = {
            "trunk_val_nll": trunk_val_nll,
            "final_val_nll": float(best_nll),
            "alpha": float(self.alpha_),
            "beta": float(self.beta_),
            "tau": float(self.tau_),
            "c_min": c_min_val,
            "c_max": c_max_val,
            "frac_out_of_simplex": frac_oos,
        }
        return self

    @torch.no_grad()
    def apply(self, z_q: torch.Tensor, p_trunk: torch.Tensor) -> torch.Tensor:
        """Blend trunk probabilities with confidence-gated KRF predictions."""
        if not self.is_active:
            return p_trunk
        z_qn = F.normalize(z_q, p=2, dim=-1)
        q_sim, q_idx = chunked_topk_cosine(
            z_qn, self.z_bank_, top_k=self.top_k, exclude_self=False
        )
        q_w = F.softmax(self.beta_ * q_sim, dim=-1)
        p_krf = (q_w.unsqueeze(-1) * self.C_[q_idx]).sum(dim=1).clamp(1e-6, 1.0)
        p_krf = p_krf / p_krf.sum(dim=-1, keepdim=True)

        margin = self._prob_margin(p_trunk)
        w_blend = self.alpha_ * torch.sigmoid((self.tau_ - margin) / 0.20).unsqueeze(-1)
        p_out = ((1.0 - w_blend) * p_trunk + w_blend * p_krf).clamp(1e-7, 1.0)
        return p_out / p_out.sum(dim=-1, keepdim=True)
