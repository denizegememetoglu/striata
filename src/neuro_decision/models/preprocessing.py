"""Target-aware, tie-aware, leak-free tabular preprocessing for DendroGateNet v0.4.

Fixes all Audit 13 §1.5 preprocessing issues and implements Wave 3-14 upgrades:
1. Tie-aware empirical midranks u(x) = (#(X<x) + 0.5*#(X=x)) / n over strictly
   increasing unique knots (never passing duplicate knots to np.interp).
2. Smooth bounded linear tail extrapolation on RankGauss outside the training
   range instead of flat saturation at u=0 / u=1.
3. Fold-fitted Target-Aware PLE_t (Gorishniy et al., NeurIPS 2022): shallow 1D
   decision-tree split thresholds per continuous feature, supplemented with
   distinct empirical quantiles when the tree stops early.
4. Explicit "__MISSING__" sentinel for categorical NaNs (never mode-imputed
   away), 5-fold cross-fitted Empirical-Bayes OOF target encoding (strictly OOF
   on training rows via fit_transform), smoothed log-frequency encoding, and
   compact OHE for low-cardinality (<= 12 levels) categoricals.
5. Explicit numeric missingness flags created BEFORE median imputation, with
   all-empty columns safely preserved as zero constants (never silently dropped).
"""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np
from scipy.special import erfinv
from sklearn.model_selection import StratifiedKFold
from sklearn.tree import DecisionTreeClassifier


def _is_missing_scalar(val: object) -> bool:
    if val is None:
        return True
    if isinstance(val, (float, np.floating)):
        return bool(np.isnan(val))
    if isinstance(val, (str, bytes)):
        return False
    # Handle pandas.NA / pandas.NaT / numpy.datetime64('NaT') without ambiguous truth error
    tname = type(val).__name__
    if tname in ("NAType", "NaTType"):
        return True
    try:
        cmp = val != val
        if isinstance(cmp, (bool, np.bool_)):
            return bool(cmp)
    except Exception:
        pass
    try:
        import pandas as pd

        res = pd.isna(val)
        if isinstance(res, (bool, np.bool_)):
            return bool(res)
    except Exception:
        pass
    return False


def _col_to_str_tokens(col: np.ndarray) -> np.ndarray:
    """Convert any 1D categorical array to pure str tokens without collapsing literal strings.

    Only actual missing values (None, NaN, pd.NA, pd.NaT) map to '__MISSING__'.
    Literal strings like '', 'nan', 'None', or '__MISSING__' are preserved injectively
    (Audit 25 P1-6).
    """
    out = np.empty(len(col), dtype=object)
    for i, v in enumerate(col):
        if _is_missing_scalar(v):
            out[i] = "__MISSING__"
        else:
            s = str(v)
            if s == "__MISSING__" or s.startswith("__ESC__"):
                out[i] = "__ESC__" + s
            else:
                out[i] = s
    return out


def _col_to_float64(col: object) -> np.ndarray:
    """Nullable-aware conversion to float64 mapping None / pd.NA / NaN cleanly to np.nan."""
    try:
        return np.asarray(col, dtype=np.float64)
    except (TypeError, ValueError):
        arr = np.asarray(col, dtype=object)
        out = np.empty(len(arr), dtype=np.float64)
        for i, v in enumerate(arr):
            if _is_missing_scalar(v):
                out[i] = np.nan
            elif isinstance(v, (bool, np.bool_)):
                out[i] = 1.0 if v else 0.0
            else:
                try:
                    out[i] = float(v)
                except (TypeError, ValueError):
                    out[i] = np.nan
        return out


def normalize_categorical_df(df: object, cat_cols: Sequence[object]) -> object:
    """Return a copy of DataFrame with categorical columns normalized to object strings.

    Prevents scikit-learn SimpleImputer(fill_value='__MISSING__') from crashing on
    pandas Categorical columns whose underlying categories are boolean, integer, or
    nullable StringDtype with pd.NA.
    """
    if not cat_cols:
        return df
    out = df.copy()
    for c in cat_cols:
        out[c] = _col_to_str_tokens(out[c].to_numpy(dtype=object))
    return out


class TargetAwareTypedPreprocessor:
    """Leak-free target-aware preprocessor for DendroGateNet v0.4.

    Accepts either:
      - A pandas DataFrame (with explicit `cat_cols` / `num_cols`, or auto-detected), or
      - A 2D NumPy array (with optional integer `cat_cols` indices).

    Returns `(X_cont_rg, X_cont_ple, X_compact)` where:
      - X_cont_rg:  (N, d_cont) float32 tie-aware RankGauss with linear tails
      - X_cont_ple: (N, d_cont, n_bins) float32 target-aware PLE_t ramps
      - X_compact:  (N, d_compact) float32 compact binary/OHE/OOF-TE/freq/missing cols

    IMPORTANT: Call `fit_transform(X_tr, y_tr)` on the inner training split so
    categorical OOF target encodings use 5-fold out-of-fold counts (zero target
    leakage). Call `transform(X_eval)` on validation and test splits.
    """

    def __init__(
        self,
        n_bins: int = 16,
        ohe_max_levels: int = 12,
        te_smoothing: float = 10.0,
        te_folds: int = 5,
        use_ple_t: bool = True,
        seed: int = 0,
    ) -> None:
        self.n_bins = n_bins
        self.ohe_max_levels = ohe_max_levels
        self.te_smoothing = te_smoothing
        self.te_folds = te_folds
        self.use_ple_t = use_ple_t
        self.seed = seed

        self.is_df_: bool = False
        self.num_cols_: list[object] = []
        self.cat_cols_: list[object] = []
        self.n_classes_: int = 2

        # Numeric state
        self.medians_: np.ndarray = np.array([], dtype=np.float64)
        self.missing_num_idx_: np.ndarray = np.array([], dtype=np.int64)
        self.cont_idx_: np.ndarray = np.array([], dtype=np.int64)
        self.bin_idx_: np.ndarray = np.array([], dtype=np.int64)
        self.bin_centers_: np.ndarray = np.array([], dtype=np.float64)
        self.bin_scales_: np.ndarray = np.array([], dtype=np.float64)

        # Continuous midrank + linear tail + PLE_t state
        self.cont_u_vals_: list[np.ndarray] = []
        self.cont_u_cdf_: list[np.ndarray] = []
        self.cont_tail_scale_: np.ndarray = np.array([], dtype=np.float64)
        self.cont_ple_edges_: list[np.ndarray] = []
        self.n_train_: int = 0

        # Categorical state
        self.cat_vocab_: list[dict[str, int]] = []
        self.cat_mode_: list[str] = []
        self.cat_bin_pos_tok_: list[str] = []
        self.cat_bin_center_: list[float] = []
        self.cat_bin_scale_: list[float] = []
        self.cat_priors_: np.ndarray = np.array([], dtype=np.float64)
        self.cat_full_te_: list[np.ndarray] = []
        self.cat_unk_te_: np.ndarray = np.array([], dtype=np.float64)
        self.cat_freq_map_: list[np.ndarray] = []
        self.cat_freq_mean_: list[float] = []
        self.cat_freq_std_: list[float] = []
        self.cat_ohe_mask_: list[bool] = []
        self.cat_ohe_centers_: list[np.ndarray] = []
        self.cat_ohe_scales_: list[np.ndarray] = []

        # Diagnostics
        self.d_cont_: int = 0
        self.d_compact_: int = 0
        self.n_raw_features_: int = 0
        self.raw_col_names_: list[object] = []
        self.num_raw_idx_: list[int] = []
        self.cat_raw_idx_: list[int] = []
        self.cont_raw_idx_: list[int] = []
        self.compact_raw_idx_: list[int] = []
        self.gated_col_to_raw_idx_: list[int] = []

    def _split_input(
        self,
        X: object,
        cat_cols: Sequence[object] | None = None,
        fit_mode: bool = False,
    ) -> tuple[np.ndarray, list[np.ndarray]]:
        is_df = hasattr(X, "columns") and hasattr(X, "iloc")
        if fit_mode:
            self.is_df_ = is_df
            if is_df:
                all_cols = list(X.columns)
                self.n_raw_features_ = len(all_cols)
                self.raw_col_names_ = list(all_cols)
                self.cat_cols_ = []
                self.num_cols_ = []
                self.cat_raw_idx_ = []
                self.num_raw_idx_ = []
                if cat_cols is not None:
                    cat_set = set(cat_cols)
                    for idx, c in enumerate(all_cols):
                        if c in cat_set:
                            self.cat_cols_.append(c)
                            self.cat_raw_idx_.append(idx)
                        else:
                            self.num_cols_.append(c)
                            self.num_raw_idx_.append(idx)
                else:
                    for idx, c in enumerate(all_cols):
                        dt = X[c].dtype
                        dt_s = str(dt).lower()
                        if (
                            dt_s in ("object", "category", "string", "bool", "boolean")
                            or getattr(dt, "name", "") == "category"
                        ):
                            self.cat_cols_.append(c)
                            self.cat_raw_idx_.append(idx)
                        else:
                            self.num_cols_.append(c)
                            self.num_raw_idx_.append(idx)
            else:
                arr = np.asarray(X)
                d = arr.shape[1]
                self.n_raw_features_ = int(d)
                self.raw_col_names_ = list(range(d))
                cat_set = set(int(c) for c in (cat_cols or []))
                self.cat_cols_ = [j for j in range(d) if j in cat_set]
                self.num_cols_ = [j for j in range(d) if j not in cat_set]
                self.cat_raw_idx_ = [int(j) for j in self.cat_cols_]
                self.num_raw_idx_ = [int(j) for j in self.num_cols_]

        if self.is_df_:
            n = len(X)
            if self.num_cols_:
                x_num = np.column_stack(
                    [_col_to_float64(X[c].to_numpy(dtype=object)) for c in self.num_cols_]
                )
            else:
                x_num = np.zeros((n, 0), dtype=np.float64)
            cat_arrays = [
                _col_to_str_tokens(X[c].to_numpy(dtype=object)) for c in self.cat_cols_
            ]
        else:
            arr = np.asarray(X)
            n = arr.shape[0]
            if self.num_cols_:
                x_num = np.column_stack(
                    [_col_to_float64(arr[:, int(j)]) for j in self.num_cols_]
                )
            else:
                x_num = np.zeros((n, 0), dtype=np.float64)
            cat_arrays = [
                _col_to_str_tokens(arr[:, int(j)]) for j in self.cat_cols_
            ]
        return x_num, cat_arrays

    def _fit_ple_edges(self, col: np.ndarray, y_idx: np.ndarray, u_vals: np.ndarray) -> np.ndarray:
        """Fit 1D shallow decision-tree cutpoints supplemented by distinct quantiles."""
        vmin = float(u_vals[0])
        vmax = float(u_vals[-1])
        if len(u_vals) <= 1 or vmax <= vmin + 1e-12:
            return np.array([vmin, vmin + 1.0], dtype=np.float64)

        max_cuts = min(self.n_bins - 1, len(u_vals) - 1)
        min_leaf = max(16, min(64, len(col) // max(3 * self.n_bins, 1)))
        cuts: list[float] = []
        if self.use_ple_t and len(col) >= 2 * min_leaf and len(np.unique(y_idx)) >= 2:
            tree = DecisionTreeClassifier(
                max_leaf_nodes=self.n_bins,
                min_samples_leaf=min_leaf,
                random_state=self.seed,
            )
            tree.fit(col.reshape(-1, 1), y_idx)
            t_arr = tree.tree_.threshold[tree.tree_.feature >= 0]
            if len(t_arr) > 0:
                valid = t_arr[(t_arr > vmin + 1e-12) & (t_arr < vmax - 1e-12)]
                cuts = sorted(float(c) for c in np.unique(valid))

        # Supplement with empirical quantiles if tree produced fewer cuts than budget
        if len(cuts) < max_cuts:
            q_pts = np.linspace(0.0, 1.0, self.n_bins + 1)[1:-1]
            q_cuts = np.quantile(col, q_pts)
            for qc in q_cuts:
                qc_f = float(qc)
                if qc_f <= vmin + 1e-12 or qc_f >= vmax - 1e-12:
                    continue
                if all(abs(qc_f - c) > 1e-10 for c in cuts):
                    cuts.append(qc_f)
                if len(cuts) >= max_cuts:
                    break
            cuts.sort()

        # Trim if somehow above max_cuts and ensure strictly increasing edges
        cuts = cuts[:max_cuts]
        edges = [vmin]
        for c in cuts:
            if c > edges[-1] + 1e-12 and c < vmax - 1e-12:
                edges.append(c)
        edges.append(vmax)
        return np.asarray(edges, dtype=np.float64)

    @staticmethod
    def _prob_to_centered_logit(p: np.ndarray, prior: np.ndarray) -> np.ndarray:
        p_c = np.clip(p, 1e-5, 1.0 - 1e-5)
        pr_c = np.clip(prior, 1e-5, 1.0 - 1e-5)
        logit = np.log(p_c / (1.0 - p_c)) - np.log(pr_c / (1.0 - pr_c))
        return np.clip(logit, -5.0, 5.0)

    def _encode_cont(self, x_cont: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n, d_cont = x_cont.shape
        if d_cont == 0:
            return (
                np.zeros((n, 0), dtype=np.float32),
                np.zeros((n, 0, self.n_bins), dtype=np.float32),
            )

        rg = np.empty((n, d_cont), dtype=np.float32)
        ple = np.zeros((n, d_cont, self.n_bins), dtype=np.float32)
        eps = 0.5 / max(self.n_train_ + 1, 2)
        sqrt2 = math.sqrt(2.0)

        for idx in range(d_cont):
            col = x_cont[:, idx]
            u_vals = self.cont_u_vals_[idx]
            u_cdf = self.cont_u_cdf_[idx]
            scale = float(self.cont_tail_scale_[idx])

            if len(u_vals) <= 1:
                rg[:, idx] = 0.0
            else:
                u = np.interp(col, u_vals, u_cdf)
                u_clip = np.clip(u, eps, 1.0 - eps)
                z = sqrt2 * erfinv(2.0 * u_clip - 1.0)
                # Smooth strictly-monotonic log1p tail extrapolation outside [v_min, v_max]
                low_mask = col < u_vals[0]
                if np.any(low_mask):
                    z_min = float(sqrt2 * erfinv(2.0 * np.clip(u_cdf[0], eps, 1.0 - eps) - 1.0))
                    z[low_mask] = z_min - np.log1p((u_vals[0] - col[low_mask]) / scale)
                high_mask = col > u_vals[-1]
                if np.any(high_mask):
                    z_max = float(sqrt2 * erfinv(2.0 * np.clip(u_cdf[-1], eps, 1.0 - eps) - 1.0))
                    z[high_mask] = z_max + np.log1p((col[high_mask] - u_vals[-1]) / scale)
                rg[:, idx] = np.clip(z, -6.0, 6.0).astype(np.float32)

            edges = self.cont_ple_edges_[idx]
            t_bins = len(edges) - 1
            if t_bins > 0:
                left = edges[:-1][None, :]
                width = np.maximum(edges[1:] - edges[:-1], 1e-12)[None, :]
                ramps = np.clip((col[:, None] - left) / width, 0.0, 1.0)
                ple[:, idx, :t_bins] = ramps.astype(np.float32)

        return rg, ple

    def _fit_core(
        self, X: object, y_idx: np.ndarray, cat_cols: Sequence[object] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        y_idx = np.asarray(y_idx, dtype=np.int64)
        self.n_classes_ = int(np.max(y_idx)) + 1 if len(y_idx) > 0 else 0
        if self.n_classes_ < 2:
            raise ValueError("TargetAwareTypedPreprocessor requires at least 2 classes.")
        x_num, cat_arrays = self._split_input(X, cat_cols=cat_cols, fit_mode=True)
        n = x_num.shape[0]
        self.n_train_ = n

        # 1) Numeric columns: missingness flags BEFORE imputation + typed split
        nan_mask = np.isnan(x_num)
        self.missing_num_idx_ = np.where(nan_mask.any(axis=0))[0]
        if x_num.shape[1] > 0:
            med = np.zeros(x_num.shape[1], dtype=np.float64)
            non_empty = ~nan_mask.all(axis=0)
            if np.any(non_empty):
                med[non_empty] = np.nanmedian(x_num[:, non_empty], axis=0)
            self.medians_ = med
            x_num_imp = np.where(nan_mask, self.medians_[None, :], x_num)
        else:
            self.medians_ = np.array([], dtype=np.float64)
            x_num_imp = x_num

        cont_idx = []
        bin_idx = []
        for j in range(x_num.shape[1]):
            # Check observed (non-NaN) unique count BEFORE median imputation so {0, 1, NaN}
            # does not receive an artificial 0.5 median and get misclassified as continuous.
            obs = x_num[~nan_mask[:, j], j]
            if len(np.unique(obs)) <= 2:
                bin_idx.append(j)
            else:
                cont_idx.append(j)
        self.cont_idx_ = np.asarray(cont_idx, dtype=np.int64)
        self.bin_idx_ = np.asarray(bin_idx, dtype=np.int64)

        # Fit continuous tie-aware midranks + linear tail scales + PLE_t cutpoints
        self.cont_u_vals_ = []
        self.cont_u_cdf_ = []
        self.cont_ple_edges_ = []
        tail_scales = []
        for j in self.cont_idx_:
            col = x_num_imp[:, j]
            u_vals, counts = np.unique(col, return_counts=True)
            cum = np.cumsum(counts)
            midrank = (cum - 0.5 * counts) / float(n)
            self.cont_u_vals_.append(u_vals.astype(np.float64))
            self.cont_u_cdf_.append(midrank.astype(np.float64))

            q25, q75 = np.quantile(col, [0.25, 0.75])
            sc = max(float(q75 - q25), float(np.std(col)), 1e-6)
            tail_scales.append(sc)
            self.cont_ple_edges_.append(self._fit_ple_edges(col, y_idx, u_vals))
        self.cont_tail_scale_ = np.asarray(tail_scales, dtype=np.float64)

        if len(self.bin_idx_) > 0:
            xb = x_num_imp[:, self.bin_idx_]
            self.bin_centers_ = xb.mean(axis=0)
            sc = xb.std(axis=0)
            self.bin_scales_ = np.where(sc > 1e-8, sc, 1.0)
        else:
            self.bin_centers_ = np.array([], dtype=np.float64)
            self.bin_scales_ = np.array([], dtype=np.float64)

        # 2) Categorical columns: vocab, full-train & 5-fold OOF target encoding,
        #    log-frequency, and compact OHE for low-cardinality columns
        class_counts = np.bincount(y_idx, minlength=self.n_classes_).astype(np.float64)
        priors_all = class_counts / max(float(n), 1.0)
        te_targets = [1] if self.n_classes_ == 2 else list(range(self.n_classes_))
        self.cat_priors_ = priors_all[te_targets]
        self.cat_unk_te_ = np.zeros(len(te_targets), dtype=np.float64)

        self.cat_vocab_ = []
        self.cat_mode_ = []
        self.cat_bin_pos_tok_ = []
        self.cat_bin_center_ = []
        self.cat_bin_scale_ = []
        self.cat_full_te_ = []
        self.cat_freq_map_ = []
        self.cat_freq_mean_ = []
        self.cat_freq_std_ = []
        self.cat_ohe_mask_ = []
        self.cat_ohe_centers_ = []
        self.cat_ohe_scales_ = []

        # Build OOF splits once if we have any categorical columns
        oof_splits: list[tuple[np.ndarray, np.ndarray]] = []
        if cat_arrays:
            min_class = int(class_counts.min())
            k_eff = min(self.te_folds, min_class)
            if k_eff >= 2:
                skf = StratifiedKFold(n_splits=k_eff, shuffle=True, random_state=self.seed + 37)
                oof_splits = list(skf.split(np.zeros(n), y_idx))

        compact_parts: list[np.ndarray] = []
        compact_raw_idx: list[int] = []
        if len(self.bin_idx_) > 0:
            xb = (x_num_imp[:, self.bin_idx_] - self.bin_centers_) / self.bin_scales_
            compact_parts.append(xb.astype(np.float32))
            compact_raw_idx.extend(self.num_raw_idx_[int(j)] for j in self.bin_idx_)
        if len(self.missing_num_idx_) > 0:
            mf = 2.0 * nan_mask[:, self.missing_num_idx_].astype(np.float32) - 1.0
            compact_parts.append(mf)
            compact_raw_idx.extend(self.num_raw_idx_[int(j)] for j in self.missing_num_idx_)

        y_oh = np.eye(self.n_classes_, dtype=np.float64)[y_idx][:, te_targets]
        m_smooth = float(self.te_smoothing)
        log_denom = math.log(float(n) + 1.0)

        for c_i, tokens in enumerate(cat_arrays):
            raw_c_idx = self.cat_raw_idx_[c_i]
            uniq_toks, inv, tok_counts = np.unique(
                tokens, return_inverse=True, return_counts=True
            )
            vocab = {tok: i for i, tok in enumerate(uniq_toks)}
            k_cat = len(uniq_toks)
            self.cat_vocab_.append(vocab)

            # Fix Review 24 §1.2 #8: binary/constant categoricals (k_cat <= 2) emit ONE
            # clean standardized indicator instead of 4 collinear columns (TE + freq + 2 OHE).
            if k_cat <= 2:
                self.cat_mode_.append("binary")
                pos_tok = str(uniq_toks[-1])
                ind = (inv == (k_cat - 1)).astype(np.float64)
                bc = float(ind.mean())
                bs = float(ind.std())
                bs = bs if bs > 1e-8 else 1.0
                self.cat_bin_pos_tok_.append(pos_tok)
                self.cat_bin_center_.append(bc)
                self.cat_bin_scale_.append(bs)
                self.cat_full_te_.append(np.empty((0, len(te_targets)), dtype=np.float64))
                self.cat_freq_map_.append(np.array([], dtype=np.float64))
                self.cat_freq_mean_.append(0.0)
                self.cat_freq_std_.append(1.0)
                self.cat_ohe_mask_.append(False)
                self.cat_ohe_centers_.append(np.array([], dtype=np.float64))
                self.cat_ohe_scales_.append(np.array([], dtype=np.float64))
                compact_parts.append(((ind - bc) / bs)[:, None].astype(np.float32))
                compact_raw_idx.append(raw_c_idx)
                continue

            use_ohe = 3 <= k_cat <= self.ohe_max_levels
            self.cat_mode_.append("low_card" if use_ohe else "high_card")
            self.cat_bin_pos_tok_.append("")
            self.cat_bin_center_.append(0.0)
            self.cat_bin_scale_.append(1.0)

            # Full-train smoothed TE lookup table (for val/test)
            sum_y = np.zeros((k_cat, len(te_targets)), dtype=np.float64)
            np.add.at(sum_y, inv, y_oh)
            full_prob = (sum_y + m_smooth * self.cat_priors_[None, :]) / (
                tok_counts[:, None] + m_smooth
            )
            full_te_tbl = self._prob_to_centered_logit(full_prob, self.cat_priors_[None, :])
            self.cat_full_te_.append(full_te_tbl)

            # OOF TE for training rows (strictly excluding each row's fold)
            oof_te = np.zeros((n, len(te_targets)), dtype=np.float64)
            if oof_splits:
                for tr_f, va_f in oof_splits:
                    c_tr = np.bincount(inv[tr_f], minlength=k_cat).astype(np.float64)
                    sy_tr = np.zeros((k_cat, len(te_targets)), dtype=np.float64)
                    np.add.at(sy_tr, inv[tr_f], y_oh[tr_f])
                    pr_tr = y_oh[tr_f].mean(axis=0)
                    p_va = (sy_tr[inv[va_f]] + m_smooth * pr_tr[None, :]) / (
                        c_tr[inv[va_f], None] + m_smooth
                    )
                    oof_te[va_f] = self._prob_to_centered_logit(p_va, pr_tr[None, :])
            else:
                # Strict leave-one-out fallback excluding each row from BOTH category counts and prior
                c_loo = np.maximum(tok_counts[inv] - 1.0, 0.0)
                sy_loo = sum_y[inv] - y_oh
                pr_loo = (y_oh.sum(axis=0, keepdims=True) - y_oh) / max(float(n - 1), 1.0)
                p_loo = (sy_loo + m_smooth * pr_loo) / (c_loo[:, None] + m_smooth)
                oof_te = self._prob_to_centered_logit(p_loo, pr_loo)
            compact_parts.append(oof_te.astype(np.float32))
            compact_raw_idx.extend([raw_c_idx] * len(te_targets))

            # Smoothed log-frequency encoding
            freq_tbl = np.log1p(tok_counts.astype(np.float64)) / max(log_denom, 1e-6)
            self.cat_freq_map_.append(freq_tbl)
            f_tr = freq_tbl[inv]
            fm = float(f_tr.mean())
            fs = float(f_tr.std())
            fs = fs if fs > 1e-8 else 1.0
            self.cat_freq_mean_.append(fm)
            self.cat_freq_std_.append(fs)
            compact_parts.append(((f_tr - fm) / fs)[:, None].astype(np.float32))
            compact_raw_idx.append(raw_c_idx)

            # Compact OHE only for low-cardinality categoricals (3 <= k_cat <= ohe_max_levels)
            self.cat_ohe_mask_.append(use_ohe)
            if use_ohe:
                ohe = np.zeros((n, k_cat), dtype=np.float64)
                ohe[np.arange(n), inv] = 1.0
                oc = ohe.mean(axis=0)
                os_ = ohe.std(axis=0)
                os_ = np.where(os_ > 1e-8, os_, 1.0)
                self.cat_ohe_centers_.append(oc)
                self.cat_ohe_scales_.append(os_)
                compact_parts.append(((ohe - oc) / os_).astype(np.float32))
                compact_raw_idx.extend([raw_c_idx] * k_cat)
            else:
                self.cat_ohe_centers_.append(np.array([], dtype=np.float64))
                self.cat_ohe_scales_.append(np.array([], dtype=np.float64))

        x_cont = (
            x_num_imp[:, self.cont_idx_]
            if len(self.cont_idx_) > 0
            else np.zeros((n, 0), dtype=np.float64)
        )
        rg, ple = self._encode_cont(x_cont)
        x_compact = (
            np.hstack(compact_parts).astype(np.float32, copy=False)
            if compact_parts
            else np.zeros((n, 0), dtype=np.float32)
        )
        self.d_cont_ = int(rg.shape[1])
        self.d_compact_ = int(x_compact.shape[1])
        self.cont_raw_idx_ = [self.num_raw_idx_[int(j)] for j in self.cont_idx_]
        self.compact_raw_idx_ = compact_raw_idx
        self.gated_col_to_raw_idx_ = self.cont_raw_idx_ + self.compact_raw_idx_
        if len(self.gated_col_to_raw_idx_) != self.d_cont_ + self.d_compact_:
            # Diagnostic only: leave the mapping empty instead of aborting the fit.
            self.gated_col_to_raw_idx_ = []
        return rg, ple, x_compact

    def fit_transform(
        self, X: object, y_idx: np.ndarray, cat_cols: Sequence[object] | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fit on inner train and return OOF-encoded tensors (zero target leakage)."""
        return self._fit_core(X, y_idx, cat_cols=cat_cols)

    def fit(
        self, X: object, y_idx: np.ndarray, cat_cols: Sequence[object] | None = None
    ) -> "TargetAwareTypedPreprocessor":
        self._fit_core(X, y_idx, cat_cols=cat_cols)
        return self

    def transform(self, X: object) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Transform validation/test splits using frozen inner-train statistics."""
        x_num, cat_arrays = self._split_input(X, fit_mode=False)
        n = x_num.shape[0]
        nan_mask = np.isnan(x_num)
        x_num_imp = (
            np.where(nan_mask, self.medians_[None, :], x_num)
            if x_num.shape[1] > 0
            else x_num
        )

        x_cont = (
            x_num_imp[:, self.cont_idx_]
            if len(self.cont_idx_) > 0
            else np.zeros((n, 0), dtype=np.float64)
        )
        rg, ple = self._encode_cont(x_cont)

        compact_parts: list[np.ndarray] = []
        if len(self.bin_idx_) > 0:
            xb = (x_num_imp[:, self.bin_idx_] - self.bin_centers_) / self.bin_scales_
            compact_parts.append(xb.astype(np.float32))
        if len(self.missing_num_idx_) > 0:
            mf = 2.0 * nan_mask[:, self.missing_num_idx_].astype(np.float32) - 1.0
            compact_parts.append(mf)

        n_te = len(self.cat_priors_)
        for c_i, tokens in enumerate(cat_arrays):
            if self.cat_mode_[c_i] == "binary":
                pos_tok = self.cat_bin_pos_tok_[c_i]
                ind = np.array([1.0 if tok == pos_tok else 0.0 for tok in tokens], dtype=np.float64)
                ind_std = (ind - self.cat_bin_center_[c_i]) / self.cat_bin_scale_[c_i]
                compact_parts.append(ind_std[:, None].astype(np.float32))
                continue

            vocab = self.cat_vocab_[c_i]
            full_te_tbl = self.cat_full_te_[c_i]
            freq_tbl = self.cat_freq_map_[c_i]
            k_cat = len(vocab)

            te_out = np.zeros((n, n_te), dtype=np.float64)
            freq_out = np.zeros(n, dtype=np.float64)
            ohe_out = (
                np.zeros((n, k_cat), dtype=np.float64)
                if self.cat_ohe_mask_[c_i]
                else None
            )
            for r_i, tok in enumerate(tokens):
                code = vocab.get(tok, -1)
                if code >= 0:
                    te_out[r_i] = full_te_tbl[code]
                    freq_out[r_i] = freq_tbl[code]
                    if ohe_out is not None:
                        ohe_out[r_i, code] = 1.0
                else:
                    te_out[r_i] = self.cat_unk_te_
                    freq_out[r_i] = 0.0

            compact_parts.append(te_out.astype(np.float32))
            f_std = (freq_out - self.cat_freq_mean_[c_i]) / self.cat_freq_std_[c_i]
            compact_parts.append(f_std[:, None].astype(np.float32))
            if ohe_out is not None:
                ohe_std = (ohe_out - self.cat_ohe_centers_[c_i]) / self.cat_ohe_scales_[c_i]
                compact_parts.append(ohe_std.astype(np.float32))

        x_compact = (
            np.hstack(compact_parts).astype(np.float32, copy=False)
            if compact_parts
            else np.zeros((n, 0), dtype=np.float32)
        )
        return rg, ple, x_compact


def prepare_native_catboost_dfs(
    X_tr: object,
    X_val: object,
    X_te: object,
    cat_cols: Sequence[object],
) -> tuple[object, object, object]:
    """Crash-proof CatBoost DataFrames: pure Python str tokens with '__MISSING__' for cats,
    nullable-safe float32 (native NaN preserved) for numerics."""
    import pandas as pd

    cat_set = set(cat_cols)
    out = []
    for df in (X_tr, X_val, X_te):
        cols = {}
        for c in df.columns:
            arr = df[c].to_numpy(dtype=object)
            if c in cat_set:
                cols[c] = pd.Series(_col_to_str_tokens(arr), index=df.index, dtype=object)
            else:
                cols[c] = pd.Series(_col_to_float64(arr).astype(np.float32), index=df.index)
        out.append(pd.DataFrame(cols, index=df.index))
    return out[0], out[1], out[2]


def prepare_native_tree_category_dfs(
    X_tr: object,
    X_val: object,
    X_te: object,
    cat_cols: Sequence[object],
) -> tuple[object, object, object]:
    """Crash-proof LightGBM & XGBoost native-categorical DataFrames.

    Fits a frozen CategoricalDtype strictly on X_tr (zero val/test leakage);
    unseen val/test levels map to NaN and route natively.
    """
    import pandas as pd

    cat_set = set(cat_cols)
    cat_dtypes: dict[object, pd.CategoricalDtype] = {}
    tr_str_cache: dict[object, np.ndarray] = {}
    for c in cat_cols:
        toks = _col_to_str_tokens(X_tr[c].to_numpy(dtype=object))
        tr_str_cache[c] = toks
        vocab = sorted(set(toks.tolist()))
        cat_dtypes[c] = pd.CategoricalDtype(categories=vocab, ordered=False)

    out = []
    for split_i, df in enumerate((X_tr, X_val, X_te)):
        cols = {}
        for c in df.columns:
            if c in cat_set:
                toks = (
                    tr_str_cache[c]
                    if split_i == 0
                    else _col_to_str_tokens(df[c].to_numpy(dtype=object))
                )
                cols[c] = pd.Categorical(toks, dtype=cat_dtypes[c])
            else:
                cols[c] = _col_to_float64(df[c].to_numpy(dtype=object)).astype(np.float32)
        out.append(pd.DataFrame(cols, index=df.index))
    return out[0], out[1], out[2]
