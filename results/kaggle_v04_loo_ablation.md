# v0.4 leave-one-out ablation

This Kaggle T4 study compared component-removal variants on the 7 real OpenML archetypes and 4 synthetic stress tests. It used paired 3-fold stratified splits for real tasks and a 2-seed average for synthetic tasks. The tables report accuracy and NLL changes relative to the full v0.4 model. The GBDT baselines in this run used one-hot encoding and a fixed number of trees. Run 4 replaced them with native-categorical early-stopped versions, so read the rankings here in that context.

| Arm | Mean Acc | $\Delta$ Acc vs Full | $\Delta$ NLL (+ = worse) | Hurt / Tie / Help | Non-Bioresponse 6-Task $\Delta$ Acc | Decision for v0.5 |
| --- | ---: | ---: | ---: | --- | ---: | --- |
| Full v0.4 | 77.74% | base | base | - | base | Reference |
| `- Diversity` *(DNOF + Rademacher)* | 76.80% | -0.95% | +0.0152 | 7H / 0T / 0W | -1.06% (`6H/0T/0W`) | Keep (retained) |
| `- PLE_t` *(1D tree cutpoints)* | 77.61% | -0.13% | +0.0015 | 4H / 3T / 0W | -0.14% (`3H/3T/0W`) | Keep (0 regressions) |
| `- MCP Gate` *(Prox-SGD)* | 77.64% | -0.10% | +0.0021 | 5H / 1T / 1W | -0.29% (`5H/1T/0W`) | Keep (retained; soften wide-$d$ init) |
| `- KRF` *(Conf-Gated LOO Boost)* | 77.65% | -0.09% | +0.0010 | 2H / 5T / 0W | -0.10% (`2H/4T/0W`) | Keep (0 regressions, ~0.2s cost) |
| `- GAM Skip` *(Post-gate linear)* | 77.77% | +0.02% | +0.0004 | 4H / 2T / 1W | -0.13% (`4H/2T/0W`) | KEEP + Dropout (disable wide-$d$) |
| `- PLR` *(Periodic embeddings)* | 77.83% | +0.09% | +0.0002 | 3H / 1T / 3W | -0.17% (`3H/1T/2W`) | Regime gate (off when wide-$d$/small-$N$) |
| `- Dendritic AND` *(100% SwiGLU)* | 77.94% | +0.19% | -0.0023 | 2H / 3T / 2W | +0.03% (`2H/2T/2W`) | CUT (removed after the real-table ablation) |

| Dataset | Full v0.4 | `- Diversity` | `- MCP Gate` | `- PLE_t` | `- KRF` | `- GAM Skip` | `- PLR` | `- Dendritic AND` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `covertype (337)` | 85.29% | -3.36% | -0.67% | -0.18% | -0.44% | -0.24% | -0.39% | +0.48% *(85.77%)* |
| `Higgs (337)` | 71.55% | -0.77% | -0.29% | -0.09% | +0.05% | -0.22% | -0.52% | +0.05% *(71.60%)* |
| `jannis (337)` | 78.49% | -0.90% | -0.33% | +0.03% | -0.11% | -0.17% | -0.31% | -0.12% |
| `california (337)` | 89.88% | -0.89% | -0.17% | -0.17% | -0.05% | +0.01% | +0.10% | -0.01% |
| `Bioresponse (337)` | 75.16% | -0.26% | +1.05% | -0.09% | -0.06% | +0.96% | +1.63% | +1.19% *(76.35%)* |
| `credit (337)` | 78.03% | -0.28% | -0.05% | -0.29% | +0.02% | -0.16% | -0.02% | -0.02% |
| `albert (334)` | 65.80% | -0.17% | -0.25% | -0.14% | -0.05% | -0.02% | +0.12% | -0.23% |

| Arm | Mean Acc | $\Delta$ Acc vs Full | $\Delta$ NLL | Hurt / Tie / Help |
| --- | ---: | ---: | ---: | --- |
| Full v0.4 | 93.94% | base | base | - |
| `- MCP Gate` | 90.08% | -3.85% | +0.0833 | 4H / 0T / 0W |
| `- Diversity` | 92.71% | -1.23% | +0.0261 | 4H / 0T / 0W |
| `- PLR` | 93.31% | -0.63% | +0.0061 | 3H / 1T / 0W |
| `- Dendritic AND` | 93.40% | -0.54% | +0.0133 | 3H / 1T / 0W |
| `- PLE_t` | 93.56% | -0.37% | +0.0013 | 3H / 1T / 0W |
| `- GAM Skip` | 93.88% | -0.06% | +0.0040 | 2H / 1T / 1W |
| `- KRF` | 93.88% | -0.06% | +0.0007 | 1H / 2T / 1W |

## Notes

- Component-removal results describe this implementation and these tasks. They do not establish effects beyond this setting.
- These are single-run numbers without significance tests. They were used only to choose the v0.5 design.
