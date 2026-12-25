# results/ — aggregated result tables

All files are derived from the per-run `predictions.npz` and `metrics.json` under `../predictions/`
(and from the raw OULAD tables through `code/p2_exp.py`). They are provided so the numbers in the
paper’s tables and figures can be checked without re-running any experiment.

| File | Contents |
|---|---|
| `E0_summary.csv` … `E4_summary.csv` | One row per run of the corresponding stage: tag, architecture, prior (`rules`), optimiser, calibration, split, seed, fold, accuracy, macro-F1, AUC, κ, high-risk recall, CiR, D_β, D_θ, wall time. E1 is the structural × component ablation (7 configurations per fold, five seeds); E2/E2G are the λ scans (single / grouped-share parameterisation); E3 is decision-layer threshold calibration; E4 is the 5×2 CV replication. |
| `v4_baselines_summary.csv` | Six black-box baselines on the same module-grouped folds (MLP, histogram gradient boosting, logistic regression, LightGBM, XGBoost, SVM-RBF): mean accuracy / macro-F1 / AUC. |
| `p2_cv5x2_summary.csv`, `p2_cv5x2_ttests.csv` | 5×2 CV summary and paired tests (Stage E4). |
| `p2_lambda_scan.csv`, `p2_ablation_multiseed.csv`, `p2_improvements.csv` | λ scan and ablation aggregates from the preliminary stages. |
| `v2_d_sweep_summary.csv`, `d050/summary.csv`, `dsweep/summary.csv`, `sigma/summary.csv` | Fidelity-cap sweeps at D_β ≤ 0.30 / 0.40 / 0.50 / 0.60 / 0.80 (Figure 7) and cap–calibration scan at λ = 0.5 (Figure S1). |
| `v2_grouped_multiseed_byfold.csv`, `v2_e0_l1_runs.csv` | Fold-level multi-seed tables used in the hierarchical and Wang-split replications. |
| `v8_selfeval_matrix.csv`, `v9_selfeval_matrix.csv` | Machine-rated readability matrices (Appendix S6): agent self-ratings and external rater scores on the 60 texts. |
| `model_substitution/` | Second-model check (Sections 5.1 and S8, DeepSeek-V4-Pro zero-shot base): `alt_rows_v4pro*.csv` per-fold metrics, `alt_vs_baselines_v4pro*.csv` paired tests against the original prior, Dirichlet and uniform controls, `alt_calibration_gain_v4pro.csv`, and `SUMMARY_v4pro.md`. |

Notes

- Deterministic priors (LLM, uniform, expert, hierarchical) have identical results across seeds
  within a fold; Dirichlet priors are redrawn per seed. The paper therefore reports fold-level
  means (n = 5) for paired tests involving deterministic priors; the minimal attainable two-sided
  Wilcoxon p at n = 5 is 0.0625.
- `E1_summary.csv` was assembled from the sharded `summary_{0,1,2}.csv` files of `p2_exp.py`;
  duplicate re-runs of a tag (cached wall-clock differences only) were collapsed, leaving one row
  per 175 runs.
- Stage files use the tag conventions `flat|ibrnet_<prior>_<optimiser>_<calibration>_<split>_s<seed>_f<fold>`.
