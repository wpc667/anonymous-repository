# -*- coding: utf-8 -*-
"""由 v3_with_refs 生成 v4：并入 D∈{0.4,0.6,0.8} 扫描 + E0 flat+L1 空缺。
字数受区间约束（Disc≤500, Concl≤200, Abs≤250），故替换句一律按"等长或更短"改写。"""
import re

SRC = "../manuscript/PAPER2_DRAFT_v3_with_refs.md"
DST = "../manuscript/PAPER2_DRAFT_v4.md"
s = open(SRC, encoding="utf-8").read()
n_ok = 0


def rep(old, new, must=True):
    global s, n_ok
    if old not in s:
        if must:
            raise SystemExit("MISS: " + old[:80])
        return
    s = s.replace(old, new, 1)
    n_ok += 1


# ---------- 1. Abstract 要点行 ----------
rep("""  48-dimensional grouped one (125/125 compliant, but +0.004 AUC, p = 0.28; +0.005 at
  D ≤ 0.5, p = 0.089); calibration +0.056 macro-F1.""",
    """  48-dimensional grouped one (125/125 compliant, but +0.004 AUC, p = 0.28; +0.008 at
  D ≤ 0.6, p = 0.034, uncorrected); calibration +0.056 macro-F1.""")

# ---------- 2. Abstract 正文：把"gain 不成立"改成"仅在 D≤0.6 单点成立" ----------
rep("""reparameterisation made all 125 runs compliant, yet moved AUC by only +0.004
(p = 0.28, n = 25). A step-matched control shows dimensionality, not step size, is
the binding constraint on feasibility; at scale, it is not sufficient for gain.""",
    """reparameterisation made all 125 runs compliant, yet moved AUC by +0.004
(p = 0.28, n = 25). A step-matched control shows dimensionality, not step size, binds
feasibility; at scale it is not sufficient alone: a five-cap sweep reaches +0.008 at
D ≤ 0.6 (p = 0.034) and nowhere else.""")

# ---------- 3. §4.3 Table 4.3e 换成五档 ----------
rep("""**Table 4.3e** relaxing the fidelity cap at λ = 0.5: D ≤ 0.30 versus D ≤ 0.50, same 48
dimensions and same 25 seed-fold pairs (sources: `results/v2_grouped_multiseed_summary.csv`,
`results/v2_d050_summary.csv`)

| cap | mean D_β | compliant cand./run | ΔF1 | p_F1 | ΔAUC | p (t / W) | d_AUC | ∧ better |
|---|---|---|---|---|---|---|---|---|
| D ≤ 0.30 | 0.231 | 3.56 | −0.0067 | 0.311 | +0.0037 | 0.275 / 0.330 | +0.224 | 13/25 |
| **D ≤ 0.50** | **0.399** | **5.96** | −0.0083 | 0.280 | **+0.0054** | **0.089 / 0.114** | **+0.355** | **16/25** |""",
    """**Table 4.3e** sweeping the fidelity cap at λ = 0.5: five caps at 48 dimensions, 25
seed-fold pairs each, against the same per-seed prior (sources:
`results/v2_d_sweep_summary.csv`, `v2_d040_d060_d080_raw.csv`, `v2_d050_raw.csv`)

| cap | mean D_β | compliant cand./run | ΔF1 | p_F1 | ΔAUC | p (t / W) | d_AUC | ∧ better |
|---|---|---|---|---|---|---|---|---|
| D ≤ 0.30 | 0.231 | 3.56 | −0.0067 | 0.311 | +0.0037 | 0.275 / 0.330 | +0.224 | 13/25 |
| D ≤ 0.40 | 0.321 | 5.36 | **−0.0140** | **0.024** | +0.0015 | 0.631 / 0.670 | +0.097 | 15/25 |
| D ≤ 0.50 | 0.399 | 5.96 | −0.0083 | 0.280 | +0.0054 | 0.089 / 0.114 | +0.355 | 16/25 |
| **D ≤ 0.60** | **0.418** | **6.00** | −0.0089 | 0.130 | **+0.0076** | **0.034 / 0.037** | **+0.450** | **17/25** |
| D ≤ 0.80 | 0.445 | 6.00 | −0.0061 | 0.390 | +0.0061 | 0.064 / 0.096 | +0.389 | 17/25 |""")

# ---------- 4. §4.3 分析段整体重写 ----------
rep("""If the binding constraint were the tightness of D = 0.30 rather than the dimensionality, then
raising the cap should convert compliance into benefit. It partly does. The optimiser uses the
extra room (mean D_β 0.399, range 0.306–0.471) and finds 5.96 compliant candidates per run
instead of 3.56; the AUC effect grows from +0.0037 to **+0.0054**, its standardised size from
d = +0.224 to **+0.355**, p falls from 0.275 to **0.089**, and the number of runs that beat
their own prior rises from 13/25 to 16/25. Macro-F1 stays slightly negative (−0.0083,
p = 0.280). Relaxing D to 0.5 therefore does not change the verdict (ΔAUC +0.0054, p = 0.089,
n = 25): the absence of a demonstrated gain is not an artifact of the D = 0.30 constraint, and
tripling the allowance does not produce one either. What the relaxation does establish is that
the two knobs are not substitutes — dimension buys feasibility at a fixed budget, the cap buys
magnitude at a fixed dimension — and that even a cap of 0.5 leaves only a marginal effect on
this data.""",
    """If the binding constraint were the tightness of D = 0.30 rather than the dimensionality,
then raising the cap should convert compliance into benefit. Up to a point, it does. From
D = 0.30 to D = 0.60 the optimiser progressively uses the extra room (mean D_β 0.231 → 0.418,
compliant candidates 3.56 → 6.00, the latter saturated by the candidate budget), the AUC
effect grows from +0.0037 to **+0.0076**, its standardised size from d = +0.224 to
**d = +0.450**, and runs that beat their own prior go from 13/25 to 17/25. At D ≤ 0.60 the
comparison crosses the threshold (ΔAUC **+0.0076**, p = **0.034**, Wilcoxon 0.037, n = 25).
Three things temper that reading. The curve is not monotone: D ≤ 0.40 gives +0.0015
(p = 0.631) and D ≤ 0.80 falls back to +0.0061 (p = 0.064), so the crossing is a single point
rather than a trend. It is also one of five tests at one configuration and does not survive a
Bonferroni correction (5 × 0.034 = 0.17), so we report it as a signal, not as a demonstrated
gain. And the F1 cost is real where the cap is tight: at D ≤ 0.40 the base loses 0.0140
macro-F1 at p = 0.024, i.e. a looser cap trades a small classification loss for a small
ranking gain. What the sweep does establish is that the two knobs are not substitutes —
dimension buys feasibility at a fixed budget, the cap buys magnitude at a fixed dimension —
and that D = 0.30 is too tight for this data, with the tolerance region nearer 0.5–0.6 than
0.3.""")

# ---------- 5. §5 Discussion：改写"spending ≠ profiting" ----------
rep("""Spending it is not the same as profiting
from it, though: the five-seed replication leaves the AUC effect at +0.0037 (p = 0.275), and
the granularity sweep shows that going coarser halves it while going finer buys a significant
F1 loss. A looser cap moves both numbers in the right direction — at D ≤ 0.5 the AUC effect
rises to +0.0054 (p = 0.089) — but not across the line, so the ceiling is the data's
tolerance for prior-preserving correction rather than the value of D. Feasibility, not
accuracy, is what the parameterisation buys.""",
    """Spending it is not the same as profiting
from it, though: the five-seed replication leaves the AUC effect at +0.0037 (p = 0.275), and
the granularity sweep shows that going coarser halves it while going finer buys a significant
F1 loss. The allowance does matter, if not smoothly: raising the cap to 0.60 lifts the AUC
effect to +0.0076 (p = 0.034, d = +0.45), the only one of five caps to cross, while 0.40 and
0.80 sit at p = 0.63 and 0.064. Because that single crossing survives no multiplicity
correction, we read it as a weak ceiling — D = 0.30 is too tight, and the data's tolerance
for prior-preserving correction lies nearer 0.5–0.6 — rather than as a demonstration.
Feasibility, not accuracy, is what the parameterisation buys outright.""")

# ---------- 6. §4.5 补 flat+L1 wang ----------
rep("""The failure is dimensional rather than architectural: giving the
hierarchical model its own optimiser does not give it a feasible region either.""",
    """The failure is dimensional rather than architectural: giving the
hierarchical model its own optimiser does not give it a feasible region either. The last
missing cell of the E0 table — flat + L1 on the wang split — behaves identically: D_β = 0.0000,
zero compliant candidates, best D_β along the trajectory 0.426, and test metrics equal to the
unoptimised flat arm to four decimals (0.4394 macro-F1, 0.6964 AUC; ΔF1 = ΔAUC = 0.0000;
`results/v2_e0_flat_l1_wang.csv`). The E0 arm table is therefore complete.""")

# ---------- 7. Conclusion ----------
rep("""constraint, but improved AUC by only 0.004 (p = 0.28), or 0.005 with a looser cap (p = 0.089)
— feasibility, not accuracy.""",
    """constraint, but improved AUC by only 0.004 (p = 0.28) — or 0.008 at D ≤ 0.6 (p = 0.034),
one point of five and uncorrected. Feasibility, not accuracy.""")

# ---------- 8. Limitations：多重比较 ----------
rep("""- No human adjudication, no faithfulness test.""",
    """- No human adjudication, no faithfulness test.
- The single D-sweep crossing is uncorrected for multiplicity.""")
rep("""same verdict (ΔAUC +0.0024, p = 0.706).""",
    """same verdict (ΔAUC +0.0024, p = 0.706). The cap sweep adds five tests at one
configuration; the one crossing (D ≤ 0.60, p = 0.034) does not survive Bonferroni correction
and sits off a non-monotone curve, so it should not be read as a demonstrated gain.""")

# ---------- 9. Appendix 来源 ----------
rep("""| Table 4.3e (D ≤ 0.5) | `results/v2_d050_summary.csv`, `v2_d050_raw.csv` |""",
    """| Table 4.3e (D sweep) | `results/v2_d_sweep_summary.csv`, `v2_d040_d060_d080_raw.csv`, `v2_d050_raw.csv`; curve `v2_d_sweep_curve.png` |""")
rep("""| §4.5 optimised hierarchical arm | `results/v2_e0_l1_runs.csv`, `v2_e0_l1_paired.csv` |""",
    """| §4.5 optimised hierarchical arm | `results/v2_e0_l1_runs.csv`, `v2_e0_l1_paired.csv` |
| §4.5 flat + L1 on wang | `results/v2_e0_flat_l1_wang.csv` |""")

# ---------- 10. 状态行 ----------
rep("> Status: v3 —", "> Status: v4 — v3 plus (a) a five-point fidelity-cap sweep (D ∈ 0.3-0.8) that\n> localises the tolerance region, (b) the last missing E0 cell (flat + L1 on wang), and\n> (c) per-sentence citation markers with a References section. Supersedes v3.\n> Superseded text: v3 —", must=False)

open(DST, "w", encoding="utf-8").write(s)
print("v4 written; %d 处替换" % n_ok)
