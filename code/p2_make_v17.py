# -*- coding: utf-8 -*-
"""p2_make_v17.py — v16 → v17：§6.7 三段重写（消除矛盾）、UCI SHAP 标注 underpowered、
Abstract 写入可读性核心发现、Limitations 加两条兜底。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v16.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v17.md")
t = open(SRC, encoding="utf-8").read()


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    assert m, "NOT FOUND: " + old[:70]
    return text[:m.start()] + new + text[m.end():]


SEC67 = """### 6.7 Rule-base auditing

Because a language model writes the rules, the base needs an audit independent of its judgement.
Take every pair of rules in a group whose antecedents differ in at most one
attribute: identical belief argmax marks a smooth neighbour, opposite argmax (N against S) marks a
conflict. On 108 rules this flags 324 comparable pairs, of which 51 conflict — 30 in the assessment
group — involving 46 rules (42.6%). A monotonicity check asks whether the differing attribute moves in the risk
direction while the conclusion follows; all 51 pass, so the counter detects the boundary of a
smooth surface, not a defect.

Arbitration settles the reading. A language-model judge — carrying the self-evaluation caveat that
it shares this paper's model family — classified all 51 as acceptable antecedent-driven divergence
and none as a genuine contradiction, in agreement with the monotonicity check. The count is therefore a
monitoring signal, not a repair trigger: it says where the surface is steep, not where it is
wrong.

Repair remains technically available. Softening each pair by 20% of its margin halves the count
(51 to 27) at a cost of 0.0017 AUC; merging each pair into one rule with averaged beliefs removes 43
of the 51 (down to 8, and from 108 to 88 rules) at a cost of 0.0085 AUC. Both are affordable and
neither is warranted: the merge deletes 20 rules that carry a legitimate boundary. The
recommended flow is arbitrate-then-repair; where a deployment needs a minimal rule base, merging is
a defensible compression step, not a correctness fix.

We note a tension between the merge experiment and the arbitration: the merge shows that conflicts
can be reduced, while the arbitration shows that most of them should not be reduced. We resolve this
by treating conflict count as a monitoring signal rather than a repair trigger."""

i = t.index("### 6.7 Rule-base auditing")
j = t.index("\n\n---\n\n## 7. Limitations", i)
t = t[:i] + SEC67 + t[j:]

# §6.5：冲突段标题与结论改为"已仲裁、非缺陷"，与 §6.7 一致
t = rep(t, "**Adjacent-cell conflicts are real but repairable.**",
        "**Adjacent-cell conflicts are real, and benign once adjudicated.**")
t = rep(t, "Merging conflicting pairs removes 43 of the 51 at a\ncost of 0.0085 AUC (§6.7).",
        "Merging them is affordable — 43 of the 51 removed at 0.0085 AUC — but, once\nadjudicated, unnecessary (§6.7).")

# §6.5：UCI SHAP 句改为 underpowered 口径
t = rep(t, "Rule-derived importance correlates with SHAP at\nρ = 0.50, positive but not significant with three features. Faithfulness and sparsity replicate;\nthe attribution check is underpowered by construction.",
        "Rule-derived importance correlates with SHAP at ρ = 0.50 on UCI 697 (n = 3 features, p = 0.67);\nwith only three features this correlation is underpowered and should not be read as evidence of\nagreement or disagreement. On OULAD (12 features) the same correlation is ρ = 0.799 (p = 0.0018).\nFaithfulness and sparsity replicate; attribution consistency across datasets cannot be assessed\nwith three features.")

# §6.5：LLM 段把可读性提升提到段首作为核心结论
old_llm = t[t.index("**LLM-augmented interpretability.**"):t.index("The same judge was asked to produce")]
new_llm = """**LLM-augmented interpretability.** The bottleneck is translation, not the absence of
explanations. A language-model judge — the same model family that wrote this paper, so a
shared-authorship caveat applies — rated the twenty traces above at readability 1.70 out of 5,
because they speak of α, ER and argmax; rewriting the same traces as teacher-facing prose lifted
readability to 4.05 (paired over twenty items, p = 1.6e-11) and causal completeness from 3.05 to
4.15. As reviewers, the same judge put numeric verifiability at 4.85 and logical consistency at
4.35: the numbers were always traceable, the prose was not readable.

"""
t = t.replace(old_llm, new_llm)

# Abstract：把可读性提升写成核心发现，并压缩开头两段
t = rep(t, "Academic early warning must be accurate and auditable at once. Belief rule bases (BRBs)\ngive transparent inference, but their rules are normally elicited from scarce experts.\nLarge language models (LLMs) can draft such rules, yet it is unclear whether an\nLLM-written prior carries real signal, whether the hierarchy built around it earns its\ncomplexity, and whether anchored fine-tuning preserves the prior or silently overwrites it.",
        "Early warning must be accurate and auditable at once. Belief rule bases (BRBs) infer\ntransparently but need scarce experts to write their rules; LLMs can draft them, yet it is unclear\nwhether an LLM prior carries signal, whether the hierarchy earns its complexity, and whether\nanchoring preserves the prior or silently overwrites it.")
t = rep(t, "Explanations are checkable: deletion AUC 0.354 against 0.484 under random ordering (p < 1e-21), and rule orderings survive 5% noise (τ = 0.83).",
        "Explanations are checkable — deletion AUC 0.354 against 0.484 (p < 1e-21), orderings surviving 5% noise (τ = 0.83) — yet teacher-facing readability is only 1.70; translating the same traces raises it to 4.05 (p = 1.6e-11), so the bottleneck is translation, not the absence of explanations.")

# Limitations：第 9 条压缩 + 加 underpowered 与方案 C
t = rep(t, "*Interpretability evaluation.* Faithfulness and stability are measured on one fold family, and every §6.5 score is a machine proxy: seed sensitivity is mitigated (0.695 → 0.822), the conflicts are not defects (0 of 51 genuine).",
        "*Interpretability evaluation.* Every §6.5 score is a machine proxy from one fold family: seed sensitivity is mitigated (0.695 → 0.822), the conflicts are not defects (0 of 51 genuine), UCI SHAP is underpowered (n = 3), and the judge shares the paper's model family, so the readability gain is an upper bound pending independent validation.")
t = rep(t, "Five seeds × five folds give 25 pairs, but group k-fold yields only five distinct test sets, each seen five times, so the pairs overstate the effective sample",
        "Five seeds × five folds give 25 pairs, but group k-fold yields five distinct test sets, each seen five times, so the pairs overstate the sample")
t = rep(t, "— the optimum is a function of dimension and budget, not the domain.",
        "— the optimum depends on dimension and budget.")
t = rep(t, "No teacher adjudication was performed, so \"interpretable\" rests on rule form and automatic checks, not measured comprehensibility; attribution now agrees with SHAP at ρ = 0.799 on one fold family (§6.5).",
        "No teacher adjudication was performed, so \"interpretable\" rests on rule form and automatic checks; attribution agrees with SHAP at ρ = 0.799 (§6.5).")


# ---- 收尾压缩（精确到句，保证字数落在区间） ----
t = rep(t, "On 108 rules this flags 324 comparable pairs, of which 51 conflict — 30 in the assessment group — involving 46 rules (42.6%).",
        "On 108 rules this flags 324 comparable pairs; 51 conflict — 30 in the assessment group — involving 46 rules (42.6%).")
t = rep(t, "Both are affordable and neither is warranted, because the merge would delete 20 rules that carry a legitimate boundary.",
        "Both are affordable and neither is warranted: the merge deletes 20 rules carrying a legitimate boundary.")
t = rep(t, "Explanations are checkable — deletion AUC 0.354 against 0.484 (p < 1e-21), orderings surviving 5% noise (τ = 0.83) — yet teacher-facing readability is only 1.70; translating the same traces raises it to 4.05 (p = 1.6e-11), so the bottleneck is translation, not the absence of explanations.",
        "Explanations are checkable (deletion AUC 0.354 against 0.484, p < 1e-21; orderings survive 5% noise, τ = 0.83) but teacher-facing readability is 1.70; translating the traces raises it to 4.05 (p = 1.6e-11) — the bottleneck is translation, not explanation.")
t = rep(t, "Under the 336-dimensional parameterisation anchoring never reached a compliant solution (minimum D_β = 0.317), so every λ collapsed; a 48-dimensional variant made all 125 runs compliant yet moved AUC by +0.004 (p = 0.28).",
        "Anchoring never reached a compliant solution at 336 dimensions (minimum D_β = 0.317), so every λ collapsed; at 48 dimensions all 125 runs comply yet AUC moves +0.004 (p = 0.28).")

open(DST, "w", encoding="utf-8").write(t)
print("§6.7 = %d words" % len(SEC67.split()))
print("saved", DST)
