# Kaggle GPU LOO Causal Ablation: DendroGateNet v0.4 (8 Arms × 11 Datasets)

- **Hardware:** Kaggle Tesla T4 (`GPU T4 x2`), total runtime `3290.9s` (54m 51s)
- **Protocol:** Paired Leave-One-Component-Out causal ablation — disabled parameters are completely omitted from the module/optimizer (`- KRF` evaluated for free via `apply_krf=False` on the exact same fitted Full v0.4 trunk). Identical 3-fold stratified splits (`random_state=42`, 20k row cap) on 7 real OpenML archetypes (zero TabReD-flagged leakage tasks) + 2-seed average on 4 synthetic stress tests.
- **Sign convention:** Negative $\Delta\text{Acc}$ and positive $\Delta\text{NLL}$ mean **removing the component HURT** $\implies$ **KEEP**. Positive $\Delta\text{Acc}$ and negative $\Delta\text{NLL}$ mean **removing the component HELPED** $\implies$ **CUT**.

---

## 1. Real 7-Archetype Causal Scorecard (`covertype`, `Higgs`, `jannis`, `california`, `Bioresponse`, `credit`, `albert`)

| Arm | Mean Acc | $\Delta$ Acc vs Full | $\Delta$ NLL (+ = worse) | Hurt / Tie / Help | Non-Bioresponse 6-Task $\Delta$ Acc | Decision for **v0.5** |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| **Full v0.4** | 77.74% | base | base | — | base | REF |
| **`- Diversity`** *(DNOF + Rademacher)* | 76.80% | **-0.95%** | **+0.0152** | **7H / 0T / 0W** | **-1.06%** (`6H/0T/0W`) | **KEEP (Undisputed MVP #1)** |
| **`- PLE_t`** *(1D tree cutpoints)* | 77.61% | **-0.13%** | **+0.0015** | **4H / 3T / 0W** | **-0.14%** (`3H/3T/0W`) | **KEEP (0 regressions)** |
| **`- MCP Gate`** *(Prox-SGD)* | 77.64% | **-0.10%** | **+0.0021** | **5H / 1T / 1W** | **-0.29%** (`5H/1T/0W`) | **KEEP (MVP #2; soften wide-$d$ init)** |
| **`- KRF`** *(Conf-Gated LOO Boost)* | 77.65% | **-0.09%** | **+0.0010** | **2H / 5T / 0W** | **-0.10%** (`2H/4T/0W`) | **KEEP (0 regressions, ~0.2s cost)** |
| **`- GAM Skip`** *(Post-gate linear)* | 77.77% | +0.02% | +0.0004 | **4H / 2T / 1W** | **-0.13%** (`4H/2T/0W`) | **KEEP + Dropout (disable wide-$d$)** |
| **`- PLR`** *(Periodic embeddings)* | 77.83% | +0.09% | +0.0002 | 3H / 1T / 3W | **-0.17%** (`3H/1T/2W`) | **REGIME-GATE (off when wide-$d$/small-$N$)** |
| **`- Dendritic AND`** *(100% SwiGLU)* | **77.94%** | **+0.19%** | **-0.0023** | 2H / 3T / 2W | +0.03% (`2H/2T/2W`) | **CUT (Dead weight on real tables!)** |

### Per-Dataset Real Breakdown ($\Delta$ Acc vs Full v0.4)

| Dataset | Full v0.4 | `- Diversity` | `- MCP Gate` | `- PLE_t` | `- KRF` | `- GAM Skip` | `- PLR` | `- Dendritic AND` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `covertype (337)` | 85.29% | **-3.36%** | **-0.67%** | -0.18% | **-0.44%** | -0.24% | -0.39% | **+0.48%** *(85.77%)* |
| `Higgs (337)` | 71.55% | **-0.77%** | **-0.29%** | -0.09% | +0.05% | -0.22% | **-0.52%** | +0.05% *(71.60%)* |
| `jannis (337)` | 78.49% | **-0.90%** | **-0.33%** | +0.03% | -0.11% | -0.17% | **-0.31%** | -0.12% |
| `california (337)` | 89.88% | **-0.89%** | -0.17% | -0.17% | -0.05% | +0.01% | +0.10% | -0.01% |
| `Bioresponse (337)` | 75.16% | -0.26% | **+1.05%** | -0.09% | -0.06% | **+0.96%** | **+1.63%** | **+1.19%** *(76.35%)* |
| `credit (337)` | 78.03% | **-0.28%** | -0.05% | **-0.29%** | +0.02% | -0.16% | -0.02% | -0.02% |
| `albert (334)` | 65.80% | -0.17% | **-0.25%** | -0.14% | -0.05% | -0.02% | +0.12% | -0.23% |

---

## 2. Synthetic 4-Task Causal Scorecard (2-Seed Mean)

| Arm | Mean Acc | $\Delta$ Acc vs Full | $\Delta$ NLL | Hurt / Tie / Help |
| --- | ---: | ---: | ---: | --- |
| **Full v0.4** | 93.94% | base | base | — |
| **`- MCP Gate`** | 90.08% | **-3.85%** | **+0.0833** | **4H / 0T / 0W** |
| **`- Diversity`** | 92.71% | **-1.23%** | **+0.0261** | **4H / 0T / 0W** |
| **`- PLR`** | 93.31% | **-0.63%** | +0.0061 | **3H / 1T / 0W** |
| **`- Dendritic AND`** | 93.40% | -0.54% | +0.0133 | 3H / 1T / 0W |
| **`- PLE_t`** | 93.56% | **-0.37%** | +0.0013 | **3H / 1T / 0W** |
| **`- GAM Skip`** | 93.88% | -0.06% | +0.0040 | 2H / 1T / 1W |
| **`- KRF`** | 93.88% | -0.06% | +0.0007 | 1H / 2T / 1W |

---

## 3. Exact Pruned Blueprint for **v0.5**

1. **CUT `Dendritic AND` (`sigmoid(u/tau)*sigmoid(v/tau)`) and delete `tau_c` annealing:** Switching to 100% SwiGLU (`F.silu(u) * v`) improved BOTH real accuracy (`+0.19%`) AND real NLL (`-0.0023`) while eliminating an entire hyperparameter schedule.
2. **KEEP the 4 proven core pillars:**
   - **DNOF + TabM Rademacher Diversity** (`11/11` hurt when removed; `-0.95%` real / `-1.23%` synthetic).
   - **Prox-SGD MCP Global Gate** (`9/11` hurt; `-0.29%` on non-Bioresponse real / `-3.85%` on synthetics).
   - **Target-Aware `PLE_t` + Tie-Aware Midranks + OOF Categorical TE** (`7/11` hurt, `0` regressions).
   - **Validation-Calibrated Confidence-Gated `KRF`** (`0` regressions on real data, ~0.2s cost).
3. **Fix wide small-$N$ (`Bioresponse`) cleanly via regime gating:**
   - Disable `PLR` periodic channels when `d_cont > 60` or `n_tr / d_total < 25` (`+1.63%` on Bioresponse while preserving PLR's `-0.31%..-0.52%` gains on dense `Higgs`/`jannis`/`covertype`).
   - Apply `Dropout(dropout)` to `x_gated` before `GAM Skip` (and disable `GAM Skip` when `d_total > 100` and `ratio < 25`).
   - Soften MCP init on wide small-$N$ (`g_init = 0.60, mcp_lam = 0.05` when `d_total > 100` and `ratio < 25`) so weak features aren't choked before epoch 15.
