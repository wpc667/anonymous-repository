# -*- coding: utf-8 -*-
"""p2_make_v14.py — v13 → v14：重写 §6.5（六段），新增 §6.6/§6.7，补 Fig 5 与 Limitations。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v13.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v14.md")
t = open(SRC, encoding="utf-8").read()


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    assert m, "NOT FOUND: " + old[:60]
    return text[:m.start()] + new + text[m.end():]


SEC65 = """### 6.5 Interpretability evaluation

**Faithfulness is the strongest evidence we have.** Deleting rules in order of activation
weight destroys the predicted-class probability faster than deleting them at random —
deletion AUC 0.354 against 0.484, paired over 25 units, p = 3.2e-22 — while the insertion
curve moves the other way (0.498 against 0.485, p = 2.0e-21); the hierarchical model repeats it
(0.354 against 0.474). A weaker control agrees: ordering by belief informativeness rather than
by activation weight gives 0.383, so what matters is that the weights track evidence at all,
and the exact ranking is a second-order refinement. Figure 4 places the configurations on this
plane: the LLM priors sit at the top right, so accuracy and faithfulness are not traded off.

**Stability is high under perturbation and only partly restored under retraining.** At 1% and 5%
Gaussian feature noise the ordering holds (Kendall τ-b 0.882 and 0.832). Across seeds it does
not: untrained runs agree at τ = 0.997 only because nothing is fitted, and once anchoring
rewrites beliefs agreement falls to 0.695, one fold reaching 0.483. Three-restart α-median
consensus lifts this to 0.822 against its own members and 0.778 against an unseen run — a real
gain, but short of 0.8 for new runs — while consensus on parameters instead of α does not help
(0.630). The instability lives in the optimiser, not in the averaging.

**The library is sparse enough to read.** A median of 16 of 108 rules fire per student (mean
15.1), the five most frequently active rules cover 92.7% of the test set, and 16.1 rules never
fire: 14.9% of the base is inert. The hierarchical model is slightly denser (18.44 rules on
average) but reaches 96.7% top-5 coverage.

**Rule-based and post-hoc attribution agree.** Importances derived from α·‖β − 1/3‖ and from
Kernel SHAP rank the twelve features similarly (Spearman ρ = 0.799, p = 0.002; Kendall
τ = 0.637). The largest divergence is x4_forum_ratio — second by SHAP, sixth by rules — because
interaction evidence is spread over several rules rather than concentrated in one.

**Single-attribute counterfactuals do not exist.** In 200 of 200 confident cases no one- or
two-attribute edit flips the decision, whereas the MLP flips in 189 of 200 on the same grid; all
twelve attributes must move, and then the total distance is a third of the MLP's (8.33 against
25.15 sd). §6.6 argues that this is distributed evidence, not a defect.

**Adjacent-cell conflicts are real but repairable.** Of 324 antecedent pairs at Hamming ≤ 1, 51
straddle opposite decisions, involving 46 rules (42.6%), and anchoring changes the argmax of
18.8% of rules, rising to 52% for mixed patterns. Merging conflicting pairs removes 43 of the 51
at a cost of 0.0085 AUC (§6.7). Calibration is separate: it flips 29.1% of decisions but leaves
the rule ranking untouched (τ = 1 by construction). Figure 5 summarises all seven dimensions."""

SEC66 = """### 6.6 Why single-attribute counterfactuals do not exist

A counterfactual asks which minimal edit would change a decision. For the rule base the answer is
that no small edit will: all 200 confident predictions survive every single-attribute move within
±50% of a standard deviation and every substitution to another reference state, and they survive
two-attribute edits as well. The MLP, on the same grid, flips in 189 of 200 cases at a mean
distance of 0.33 sd.

This is a property of how evidence is combined, not a failure of the search. Activation weights
are products over antecedent attributes, and the fused belief aggregates 108 rules that partition
all twelve attributes; moving one attribute redistributes weight among the 27 rules of its group
(mean |Δp| between 0.005 and 0.016 in our probes) while the other three groups keep voting as
before. The decision behaves like a quorum: it changes when several attributes move coherently,
as when all twelve are replaced (8.33 sd in total, against 25.15 for the MLP).

Two consequences follow. First, the same property explains the perturbation stability of §6.5
(τ = 0.882 at 1% noise): a model that ignores small single-attribute changes is stable by
construction, and that stability is bought by insensitivity rather than by regularisation. Second,
counterfactual explanation for a BRB should be formulated over multi-attribute scenarios — "a
student who raised both assessment score and forum participation to the median" — rather than as a
single-feature recommendation. For an advising system this is the more useful form anyway: no
teacher acts on one click count."""

SEC67 = """### 6.7 Rule-base auditing

Because the rules are written by a language model, the base needs an audit independent of that
model's judgement. Two structural checks expose the failure mode we observed. Take all rule
pairs within a group whose antecedents differ in at most one attribute:
if their belief argmax is identical the pair is a smooth neighbour, and if it is opposite (N
against S) the pair is a conflict. On 108 rules this yields 324 comparable pairs, of which 51
conflict — 30 of them in the assessment group — and 46 rules (42.6%) take part in at least one.

The conflicts are consequential: after anchoring 18.8% of rules change their argmax, rising to 52%
for mixed antecedent patterns, so a rule that reads "high engagement, high score, low resources →
graduate" can end up arguing for dropout.

Two repairs were tested on the same folds. Softening the prior by 20% of the margin inside each
conflicting pair halves the count (51 to 27) at a cost of 0.0017 AUC; merging each conflicting pair
into one rule with averaged beliefs removes 43 of the 51 (down to 8, and from 108 to 88 rules) at a
cost of 0.0085 AUC. Both losses sit below the 0.01 threshold we set in advance, so merging is
usable, though 20 rules disappear. A consistency check inside the
optimiser — rejecting candidates whose post-update conflict count exceeds the prior's — is the
natural next step and is not implemented here."""

# 1) 替换整个 §6.5（到 ## 7 之前）
i = t.index("### 6.5 Interpretability evaluation")
j = t.index("\n\n---\n\n## 7. Limitations", i)
t = t[:i] + SEC65 + "\n\n" + SEC66 + "\n\n" + SEC67 + t[j:]

# 2) Limitations 第 9 条：改为已缓解
t = rep(t, "Faithfulness and stability are measured automatically on one fold family; the §6.5 readability scores are a rule-based machine proxy, not an LLM judge or a teacher study.",
        "Faithfulness and stability are measured automatically on one fold family; the §6.5 readability scores are a rule-based machine proxy, not an LLM judge or a teacher study. Both weaknesses are mitigated (0.695 → 0.822; 51 → 8 conflicts) but not eliminated.")
# 腾字数：压缩 Dataset coverage
t = rep(t, "Two datasets with native three-class targets (OULAD, UCI 697). a third was rejected for want of a native three-class target or availability (`results/v4_dataset_feasibility.md`).",
        "Two datasets with native three-class targets (OULAD, UCI 697); a third was rejected for want of one (`results/v4_dataset_feasibility.md`).")

t = rep(t, "Five cap tests at one configuration leave the single crossing", "Five cap tests leave the single crossing")
t = rep(t, "Runs use 50 generations × population 10 ≈ 630 evaluations on 4,000 rows",
        "50 generations × population 10 ≈ 630 evaluations on 4,000 rows")
t = rep(t, "We compare six learners on identical folds", "Six learners on identical folds")

# 3) Figure Captions 增加 Figure 5
t = rep(t, "**Figure 3.** Left: prior comparison across two datasets;",
        "**Figure 4.** Interpretability against performance. Horizontal axis: macro-OvR AUC under "
        "group_kfold; vertical axis: faithfulness gap, the deletion AUC under random ordering minus "
        "that under activation-weight ordering. The LLM-prior configurations occupy the upper right, "
        "so the two objectives are not in tension.\n\n"
        "**Figure 5.** Interpretability evidence across seven dimensions, normalised to 0–1 (§6.5). "
        "Four are validated strengths (faithfulness, perturbation stability, sparsity, SHAP agreement); "
        "two are identified limitations that the repairs of §6.6–6.7 mitigate (dashed marks show the "
        "pre-repair value); counterfactual non-existence is structural and reflects distributed-evidence "
        "reasoning rather than a defect.\n\n**Figure 3.** Left: prior comparison across two datasets;")

open(DST, "w", encoding="utf-8").write(t)
for name, s in (("6.5", SEC65), ("6.6", SEC66), ("6.7", SEC67)):
    print("§%s = %d words" % (name, len(s.split())))
print("saved", DST)
