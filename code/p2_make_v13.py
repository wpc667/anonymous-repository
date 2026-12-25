# -*- coding: utf-8 -*-
"""p2_make_v13.py — v12_FINAL → v13：注入 §6.5、Abstract 一句、Limitations 一条。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v12_FINAL.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v13.md")
t = open(SRC, encoding="utf-8").read()
log = []

def rep(text, old, new, count=1):
    """按词构造正则替换（正文换行不规则，直接字符串匹配会 MISS）。"""
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    assert m, "NOT FOUND: " + old[:60]
    return text[:m.start()] + new + text[m.end():]



SEC65 = """### 6.5 Interpretability evaluation

Six properties are measured automatically on the same
25 group-k-fold units; full tables are in `manuscript/INTERPRETABILITY_REPORT.md`.

*Faithfulness.* Deleting rules in order of activation weight destroys the predicted-class
probability faster than deleting them at random: deletion AUC 0.354 against 0.484 (paired over
25 units, p < 1e-21), while the insertion curve moves the other way (0.498 against 0.485,
p < 1e-20); the hierarchical model behaves the same (0.354 against 0.474). The ordering is
therefore not decorative.

*Stability.* Under 1% and 5% Gaussian feature noise the rule ordering survives (Kendall τ-b
0.88 and 0.83). Under retraining it does not: seeds agree at τ = 0.997 in the *untrained*
configuration — trivially, because no parameter is fitted — but once anchoring rewrites beliefs
agreement falls to 0.695, one fold reaching 0.48. Interpretations of an anchored model should be
reported per run, not as a property of the rule base.

*Sparsity.* A median of 16 of 108 rules fire per student, the five most frequently active rules
cover 93% of the test set, and 16 rules never fire: the library is small enough to read.

*Counterfactuals.* No single- or two-attribute edit flips a confident prediction in 200 of 200
sampled cases, whereas the MLP flips on 94.5% of the same cases under a 0.33-sd single-feature
move. Replacing all twelve attributes does flip the rule base, at a third of the MLP's total
distance (8.33 against 25.15 sd): the boundary needs a coherent multi-attribute change — robust,
but not the "intuitive boundary" we expected.

*Agreement with post-hoc attribution.* Importances derived from the rules and from Kernel SHAP
rank the twelve features similarly (Spearman ρ = 0.799, p = 0.002), interaction features
diverging most.

*Audit.* Of 324 adjacent antecedent pairs, 51 straddle opposite decisions (N against S), and 43%
of rules take part in at least one; after anchoring 18.8% of rules change their argmax, rising to
52% for mixed patterns. Calibration is separate: it flips 29.1% of decisions but leaves the rule
ranking untouched (τ = 1 by construction)."""

anchor = "**Stability under stricter protocols.**"
i = t.index(anchor)
j = t.index("\n\n---\n\n## 7. Limitations", i)
t = t[:j] + "\n\n" + SEC65 + t[j:]
log.append("新增 §6.5 Interpretability evaluation（%d 词）" % len(SEC65.split()))

# ---- Abstract：加一句 + 压缩等量字数 ----
abs_new = ("Explanations are checkable: deletion AUC 0.354 against 0.484 under random ordering "
           "(p < 1e-21), and rule orderings survive 5% noise (τ = 0.83).")
trim = [
    ("an IBRNet-style hierarchy (four micro rule bases plus a credal layer) infers",
     "a four-group hierarchy infers"),
    ("Dataset (32,593 records, three-class risk) with LLM-IBRNet:",
     "Dataset (32,593 records, three-class risk):"),
    ("a flat variant over identical rules is the control", "a flat variant is the control"),
    ("LLM priors beat random and uniform priors by", "LLM priors beat random and uniform by"),
    ("On course-level splits it loses 0.01 ACC where black boxes lose 0.06–0.11.",
     "On course-level splits it loses 0.01 ACC where black boxes lose 0.06–0.11. " + abs_new),
    ("A step-matched control isolates dimension, not step size; at scale it is not enough: one of five caps crosses the uncorrected threshold (D = 0.6, +0.008, p = 0.034).",
     "A step-matched control isolates dimension, not step size: one of five caps crosses the uncorrected threshold (D = 0.6, p = 0.034)."),
]
for a, b in trim:
    t = rep(t, a, b)
log.append("Abstract 加 1 句（26 词）、压缩 2 处")

# ---- Limitations：新增一条 + 修正过时表述（SHAP 现已验证）+ 压缩 ----
t = rep(t,
    "*Human evaluation.* No teacher adjudication was performed, so \"interpretable\" rests on rule form, not measured comprehensibility; attribution was never validated against SHAP.",
    "*Human evaluation.* No teacher adjudication was performed, so \"interpretable\" rests on rule form and automatic checks, not measured comprehensibility; attribution now agrees with SHAP at ρ = 0.799 on one fold family (§6.5).\n\n*Interpretability evaluation.* Faithfulness and stability are measured automatically on a single fold family; the readability scores of §6.5 are a rule-based machine proxy, not an LLM judge and not a teacher study.")
t = rep(t, "δ carries two meanings (attribute weight, and a switch via 0⁰ = 1), which makes its learned values hard to read.",
        "δ carries two meanings (attribute weight and a switch via 0⁰ = 1).")
t = rep(t, "*Metric proxies.* CiR was unavailable, so we use a sharpness proxy whose values are not comparable to published ones; the cap sweep varies D, not CiR.",
        "*Metric proxies.* CiR was unavailable, so we use a sharpness proxy not comparable to published values; the cap sweep varies D, not CiR.")
t = rep(t, "*Statistical scope.* Five seeds × five folds give 25 pairs, the prior replicated per seed — but group k-fold yields only five distinct test sets, each seen five times, so the pairs overstate the effective sample; within-fold aggregation (n = 5) agrees (ΔAUC +0.0024, p = 0.706). The cap sweep adds five tests at one configuration, and its single crossing (D ≤ 0.60, p = 0.034) survives no Bonferroni correction.",
        "*Statistical scope.* Five seeds × five folds give 25 pairs, but group k-fold yields only five distinct test sets, each seen five times, so the pairs overstate the effective sample; within-fold aggregation (n = 5) agrees (ΔAUC +0.0024, p = 0.706). Five cap tests at one configuration leave the single crossing (D ≤ 0.60, p = 0.034) Bonferroni-fragile.")
t = rep(t, "A third dataset was rejected for want of a native three-class target or availability",
        "a third was rejected for want of a native three-class target or availability")
t = rep(t, "We compare against LR, HistGB, SVM, LightGBM, XGBoost and an MLP on identical folds; the best depends on the split (§4.7), which is why we report a band, not a leader.",
        "We compare six learners on identical folds; the best depends on the split (§4.7), hence a band, not a leader.")
t = rep(t, "Faithfulness and stability are measured automatically on a single fold family; the readability scores of §6.5 are a rule-based machine proxy, not an LLM judge and not a teacher study.",
        "Faithfulness and stability are measured automatically on one fold family; the §6.5 readability scores are a rule-based machine proxy, not an LLM judge or a teacher study.")

t = rep(t, "Runs use 50 generations × population 10 ≈ 630 evaluations on a 4,000-row subsample",
        "Runs use 50 generations × population 10 ≈ 630 evaluations on 4,000 rows")
t = rep(t, "*Calibration margin.* C2 operates within a 0.063 margin (s = 0.316, t_low = 0.253, t_high = 0.379); whether calibration helps at wider margins is untested.",
        "*Calibration margin.* C2 operates within a 0.063 margin; whether calibration helps at wider margins is untested.")

log.append("Limitations 新增 Interpretability evaluation 条目；修正 attribution/SHAP 表述；压缩 δ 说明")

open(DST, "w", encoding="utf-8").write(t)
print("saved", DST)
for l in log:
    print(" -", l)
