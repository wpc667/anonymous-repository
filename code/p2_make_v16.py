# -*- coding: utf-8 -*-
"""p2_make_v16.py — v14 → v16：§6.5 扩写（含 LLM 与 UCI 两段）、§6.6/§6.7 补结果、Limitations。"""
import os, re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v14.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v16.md")
t = open(SRC, encoding="utf-8").read()


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    assert m, "NOT FOUND: " + old[:70]
    return text[:m.start()] + new + text[m.end():]


SEC65 = """### 6.5 Interpretability evaluation

**Faithfulness is the strongest evidence we have.** Deleting rules in order of activation weight
destroys the predicted-class probability faster than deleting them at random — deletion AUC 0.354
against 0.484 (25 paired units, p = 3.2e-22) — and insertion moves the other way (0.498 against
0.485, p = 2.0e-21); the hierarchical model repeats it. Ordering by belief informativeness instead
of activation gives 0.383, so what matters is that the weights track evidence at all. Figure 4
places the configurations on this plane: the LLM priors sit at the top right, so accuracy and
faithfulness are not traded off.

**Stability is high under perturbation and only partly restored under retraining.** At 1% and 5%
Gaussian feature noise the ordering holds (Kendall τ-b 0.882 and 0.832). Across seeds it does not:
untrained runs agree at τ = 0.997 only because nothing is fitted, and once anchoring rewrites
beliefs agreement falls to 0.695, one fold reaching 0.483. Three-restart α-median consensus lifts
this to 0.822 against its own members and 0.778 against an unseen run — real, but short of 0.8 for
new runs — while consensus on parameters instead of α does not help (0.630).

**The library is sparse enough to read.** A median of 16 of 108 rules fire per student (mean
15.1), the five most frequently active rules cover 92.7% of the test set, and 16.1 rules never
fire: 14.9% of the base is inert.

**Rule-based and post-hoc attribution agree.** Importances derived from α·‖β − 1/3‖ and from
Kernel SHAP rank the twelve features similarly (Spearman ρ = 0.799, p = 0.002; Kendall τ = 0.637),
with interaction features diverging most.

**Single-attribute counterfactuals do not exist.** In 200 of 200 confident cases no one- or
two-attribute edit flips the decision, whereas the MLP flips in 189 of 200; all twelve attributes
must move, at a third of the MLP's total distance (8.33 against 25.15 sd). §6.6 argues that this is
distributed evidence rather than a defect.

**Adjacent-cell conflicts are real but repairable.** Of 324 antecedent pairs at Hamming ≤ 1, 51
straddle opposite decisions, involving 46 rules (42.6%), and anchoring changes the argmax of 18.8%
of rules, rising to 52% for mixed patterns. Merging conflicting pairs removes 43 of the 51 at a
cost of 0.0085 AUC (§6.7). Calibration is separate: it flips 29.1% of decisions but leaves the rule
ranking untouched (τ = 1 by construction). Figure 5 summarises all seven dimensions.

**LLM-augmented interpretability.** A language-model judge — the same model family that wrote this
paper, so a shared-authorship caveat applies — scored the twenty explanations above on a 1–5
rubric. As reviewers, it rated causal completeness 3.05, numeric verifiability 4.85 and logical
consistency 4.35; as a teacher, it rated readability only 1.70, because the narratives speak of α,
ER and argmax. Rewriting the same traces as teacher-facing prose raised readability to 4.05 and
causal completeness to 4.15 (paired over twenty items, p = 1.6e-11 for readability): the trace
contains the explanation, but it does not communicate it.

The same judge was asked to produce two-to-four-attribute counterfactuals and to arbitrate the 51
conflicts. Both results are informative and neither is flattering. Of 150 generated counterfactuals
(at most four attributes), none flipped the model, and neither did 150 random multi-attribute
perturbations; a sweep shows why — validity is zero up to five attributes, then 0.78 at six
attributes moved to the 90th percentile and 0.78 at ten moved to the median. On conflicts, the
judge called all 51 acceptable antecedent-driven divergence and none a genuine contradiction, and a
mechanical monotonicity check agrees in 51 of 51 cases. All of this is machine-generated, not human
evaluation.

**Cross-dataset interpretability.** On UCI 697 (three features, 27 rules) the same measurements
replicate in direction. Deletion AUC is 0.536 against 0.575 for a random ordering (25 paired runs,
p = 2.2e-24) and insertion is 0.515 against 0.426; only 3.99 of 27 rules activate per student, and
the five most active cover 88.2% of the test set. Rule-derived importance correlates with SHAP at
ρ = 0.50, positive but not significant with three features. Faithfulness and sparsity replicate;
the attribution check is underpowered by construction."""

SEC66 = """### 6.6 Why single-attribute counterfactuals do not exist

A counterfactual asks which minimal edit would change a decision. For the rule base the answer is
that no small edit will: all 200 confident predictions survive every single-attribute move within
±50% of a standard deviation and every substitution to another reference state, and they survive
two-attribute edits as well. The MLP, on the same grid, flips in 189 of 200 cases at a mean
distance of 0.33 sd.

A sweep over the number of edited attributes makes the threshold explicit. Moving the weakest k
attributes up to the 50th percentile never flips a prediction for k up to nine, and reaches 0.78
validity only at k = 10; moving them to the 90th percentile flips nothing until k = 6, then 0.78.
The boundary is not a surface with a nearby normal: it is a ridge that six to ten attributes must
cross together.

This is a property of how evidence is combined, not a failure of the search. Activation weights are
products over antecedent attributes, and the fused belief aggregates 108 rules that partition all
twelve attributes; moving one attribute redistributes weight among the 27 rules of its group (mean
|Δp| between 0.005 and 0.016 in our probes) while the other three groups keep voting as before. The
decision behaves like a quorum.

Two consequences follow. First, the same property explains the perturbation stability of §6.5
(τ = 0.882 at 1% noise): a model that ignores small single-attribute changes is stable by
construction, and that stability is bought by insensitivity rather than by regularisation. Second,
counterfactual explanation for a BRB should be formulated over multi-attribute scenarios — "a
student who raised both assessment score and forum participation to the median" — rather than as a
single-feature recommendation. For an advising system this is the more useful form anyway: no
teacher acts on one click count."""

SEC67 = """### 6.7 Rule-base auditing

Because the rules are written by a language model, the base needs an audit independent of that
model's judgement. Two structural checks expose the failure mode. Take all rule pairs
within a group whose antecedents differ in at most one attribute: if their belief argmax is
identical the pair is a smooth neighbour, and if it is opposite (N against S) the pair is a
conflict. On 108 rules this yields 324 comparable pairs, of which 51 conflict — 30 of them in the
assessment group — and 46 rules (42.6%) take part in at least one.

The conflicts matter because they move: anchoring changes the argmax of 18.8% of rules, 52% for
mixed patterns.

Adjudication changes the reading of those 51 pairs. A language-model judge asked to separate genuine
contradictions from antecedent-driven divergence called all 51 acceptable and none genuine, and a
mechanical check agrees: in every pair the differing attribute moves in the risk direction and the
conclusion moves with it, 51 of 51. What the Hamming-plus-argmax rule detects is therefore the
monotone boundary of a smooth risk surface, not a defect.

Two repairs were still tested, on the same folds. Softening the prior by 20% of the margin inside
each pair halves the count (51 to 27) at a cost of 0.0017 AUC; merging each pair into one rule with
averaged beliefs removes 43 of the 51 (down to 8, from 108 to 88 rules) at a cost of 0.0085 AUC.
Both are affordable and, on this evidence, unnecessary: the merge would delete 20 rules that
carry a legitimate boundary. The audit is worth keeping as a monitor — it is the only check here
that runs without labels — but the repair should be triggered by adjudication, not by the count."""

i = t.index("### 6.5 Interpretability evaluation")
j = t.index("\n\n---\n\n## 7. Limitations", i)
t = t[:i] + SEC65 + "\n\n" + SEC66 + "\n\n" + SEC67 + t[j:]

t = rep(t, "Both weaknesses are mitigated (0.695 → 0.822; 51 → 8 conflicts) but not eliminated.",
        "Seed sensitivity is mitigated (0.695 → 0.822) and the conflicts are not defects (0 of 51 genuine); §6.5 scores are machine-generated, not human evaluation.")

t = re.sub(r"\*Interpretability evaluation\.\*.*?(?=\n\n)", "*Interpretability evaluation.* Faithfulness and stability are measured on one fold family, and every §6.5 score is a machine proxy: seed sensitivity is mitigated (0.695 → 0.822), the conflicts are not defects (0 of 51 genuine).", t, flags=re.S)
open(DST, "w", encoding="utf-8").write(t)
for name, s in (("6.5", SEC65), ("6.6", SEC66), ("6.7", SEC67)):
    print("§%s = %d words" % (name, len(s.split())))
print("saved", DST)
