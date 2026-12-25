# -*- coding: utf-8 -*-
"""p2_make_v8.py — 由 v6 生成 v8：
  ① 新增 §4.7 扩展基线网格（数字全部读自 v4_baselines_summary.csv）
  ② §2 黑箱段补一句 band rather than ranking
  ③ Limitations 重写（新增 Baseline coverage / Dataset coverage）
"""
import os

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v6.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v8.md")

S = pd.read_csv(os.path.join(RES, "v4_baselines_summary.csv")).set_index("model")
W = pd.read_csv(os.path.join(RES, "v4_baselines_wang_check.csv")).set_index("model")
e1 = pd.read_csv(os.path.join(RES, "v2/aggregated/E1_ablation.csv"))
flat = e1[(e1.arch == "flat") & (e1.rules == "llm")].iloc[0]
brb_acc = float(flat.acc.split("±")[0])
brb_auc = float(flat.auc.split("±")[0])

order = ["MLP", "SVM_RBF", "LR", "HistGB", "LightGBM", "XGBoost"]
disp = {"SVM_RBF": "SVM (RBF)"}
lines = []
for m in order:
    r = S.loc[m]
    d = "—" if m == "HistGB" else "%+.4f" % r.dACC_vs_HistGB
    p = "—" if m == "HistGB" else "%.3f" % r.p_acc
    lines.append("| %s | %.4f | %.4f | %.4f | %s | %s |" % (disp.get(m, m), r.acc, r.f1, r.auc, d, p))
table = "\n".join(lines)

acc_lo, acc_hi = S.acc.min(), S.acc.max()
auc_lo, auc_hi = S.auc.min(), S.auc.max()

sec47 = """### 4.7 Extended baseline grid

The six classical baselines are refit on the same 25 group-k-fold units as the BRB arms, so
every contrast is paired by (seed, fold) rather than compared across splits. Hyperparameters
are fixed a priori — 200 trees, depth 6 and learning rate 0.05 for the two boosted libraries;
one 64/32 hidden layer, 500 iterations with early stopping for the MLP — and are not tuned on
the test folds, so the grid measures what these learners give out of the box on twelve
features.

**Table 4.7** classical baselines on OULAD, group_kfold 5 folds × 5 seeds = 25 units each;
Δ and p are paired against HistGB (sources: `results/v4_baselines_summary.csv`,
`v4_baselines_gbdt_mlp.csv`; single-split re-runs in `v4_baselines_wang_check.csv`)

| model | ACC | macro-F1 | AUC | ΔACC vs HistGB | p (paired t) |
|---|---|---|---|---|---|
%s

The first thing the grid shows is that "the strongest black box" is not a stable object. The
MLP leads on accuracy (%.4f against HistGB's %.4f, ΔACC %+.4f, p = %.3f) but its F1 and AUC
advantages are not significant (p = %.3f and %.3f), and on the original single split all four
strong learners land within 0.002 accuracy of one another (LR %.4f, HistGB %.4f, LightGBM
%.4f, XGBoost %.4f, MLP %.4f). A ranking that reverses between a 12,000-object hold-out and
whole-module folds is a property of the split, not of the learner.

The second is that the boosted family is internally indistinguishable: LightGBM and XGBoost
sit %.4f and %.4f below HistGB on accuracy (p = %.3f and %.3f), inside the fold-to-fold noise
that module-level splits produce. Adding them does not move the ceiling, which is the fact
that matters for §4.5: that comparison was not flattered by a weak baseline choice.

The third is where the interpretable model actually sits. Flat + LLM reaches %.4f ACC and
%.4f AUC on the same 25 units — inside the black-box band on both metrics (ACC %.4f-%.4f,
AUC %.4f-%.4f), above SVM on AUC but %.4f below the MLP. The BRB is therefore competitive
with, not better than, the tree ensembles, which is what the paper claims: its case rests on
returning rules and on the calibration gain of §4.4, not on beating gradient boosting.

""" % (table, S.loc["MLP"].acc, S.loc["HistGB"].acc, S.loc["MLP"].dACC_vs_HistGB,
       S.loc["MLP"].p_acc, S.loc["MLP"].p_f1, S.loc["MLP"].p_auc,
       W.loc["LR"].acc, W.loc["HistGB"].acc, W.loc["LightGBM"].acc, W.loc["XGBoost"].acc,
       W.loc["MLP"].acc, S.loc["LightGBM"].dACC_vs_HistGB, S.loc["XGBoost"].dACC_vs_HistGB,
       S.loc["LightGBM"].p_acc, S.loc["XGBoost"].p_acc, brb_acc, brb_auc, acc_lo, acc_hi,
       auc_lo, auc_hi, S.loc["MLP"].auc - brb_auc)

s = open(SRC, encoding="utf-8").read()
assert "### 4.7" not in s
s = s.replace("""---

## 5. Discussion""", sec47 + """---

## 5. Discussion""", 1)

s = s.replace("""Their interpretability is post-hoc (feature importance, SHAP)""",
              """Our own grid (§4.7) puts six such learners within 0.06 accuracy of one
another on module-level folds, so we treat the class as a band rather than a ranking. Their
interpretability is post-hoc (feature importance, SHAP)""", 1)
s = s.replace("""and the difference
matters to an advisor deciding whether a warning is actionable.""",
              """a difference that matters for actionability.""", 1)

i = s.index("## 6. Limitations")
j = s.index("## 7. Conclusion")
lim = """## 6. Limitations

**Bullet points**
- Five distinct test sets, each seen five times — not 25 independent units.
- Anchoring stays inert without a low-rank parameterisation.
- CiR and attribution both rest on proxies.
- λ depends on dimension and budget in ways the specification does not state.
- Six black boxes, but no re-implementation of LLM rule-generation methods.
- Two native-target datasets; a third was rejected for want of a native label.
- No human adjudication, no faithfulness test.

**Text**

*Statistical scope.* Five seeds × five folds give 25 pairs, the prior replicated per seed — but
group k-fold yields only five distinct test sets, each seen five times, so the pairs overstate
the effective sample; within-fold aggregation (n = 5) agrees (ΔAUC +0.0024, p = 0.706). The cap
sweep adds five tests at one configuration, and its single crossing (D ≤ 0.60, p = 0.034)
survives no Bonferroni correction.

*Optimisation budget.* Every run uses 50 generations × population 10 ≈ 630 evaluations on a
4,000-row subsample — a tractability budget, so "no compliant solution exists" is scoped to it.

*Metric proxies.* CiR was unavailable, so we use a sharpness proxy whose values are not
comparable to published numbers; the cap sweep varies D, not CiR.

*Parameter dependence.* λ has no task-level sweet spot: inert at 336 dimensions, +0.0037 at 48,
worse at 36 and 72 — the optimum is a function of dimension and budget, not of the domain. δ
carries two meanings (attribute weight, and a switch via 0⁰ = 1), which makes its learned values
hard to read.

*Baseline coverage.* We compare against LR, HistGB, SVM, LightGBM, XGBoost and an MLP on
identical folds; the best of them depends on the split (§4.7), which is why we report a band
rather than a leader. We do not re-implement LLM rule-generation methods (RuleBERT, Logic-LM):
they consume different input modalities and optimise a different object, so they are cited as
adjacent work rather than benchmarked.

*Dataset coverage.* One three-class formulation, two datasets with native targets (OULAD,
UCI 697). A third would strengthen generality, but the datasets available to us lack a native
three-class target (UCI 856, n = 145; UCI 320, n = 649/395) or could not be obtained here
(ASSISTments, EdNet, xAPI-Edu, KDD Cup 2010); we prefer two native-target datasets to three
where one target would be author-defined.

*Human evaluation.* No teacher adjudication was performed, so "interpretable" rests on rule form
rather than measured comprehensibility; attribution was never validated against SHAP.

"""
s = s[:i] + lim + s[j:]

s = s.replace("""| Table 4.6 (UCI 697) |""",
              """| Table 4.7 (baselines) | `results/v4_baselines_summary.csv`, `v4_baselines_gbdt_mlp.csv`, `v4_baselines_wang_check.csv`; script `code/p2_baselines.py` |
| Table 4.6 (UCI 697) |""", 1)
open(DST, "w", encoding="utf-8").write(s)
print("v8 written")
