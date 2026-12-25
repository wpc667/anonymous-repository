# -*- coding: utf-8 -*-
"""p2_make_v18.py — v17 → v18：按方案 A 的预注册判读注入结果。

三档（由 results/v8_selfeval_summary.csv 的 pre_registered_verdict 决定，不事后调整）：
  retain          ρ > 0.7   → §6.5 加"与两个外部模型相关"，Limitations 去掉 upper bound
  direction_only  0.5-0.7   → §6.5 只报方向，Abstract 标 magnitude 为上界，Limitations 保留 upper bound
  withdraw        ρ ≤ 0.5   → §6.5 降级为 case study，Abstract 去具体 p 值，Limitations 加一条
"""
import os
import re

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v17.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v18.md")
OUT = os.path.join(ROOT, "results")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


def load():
    d = pd.read_csv(os.path.join(OUT, "v8_selfeval_summary.csv"))
    v = [x for x in d.pre_registered_verdict.astype(str) if x and x != "nan"]
    verdict = v[0] if v else "undefined"
    r = {}
    for _, row in d[(d.dimension == "readability") & d.pair.str.startswith("agent_vs_")].iterrows():
        if pd.notna(row.rho):
            r[row.pair.replace("agent_vs_", "")] = row.rho
    return verdict, r


def main():
    verdict, rho = load()
    t = open(SRC, encoding="utf-8").read()
    names = sorted(rho, reverse=True)
    r1 = names[0] if names else "external-1"
    r2 = names[1] if len(names) > 1 else None
    v1 = "%.2f" % rho[r1] if r1 in rho else "n/a"
    v2 = "%.2f" % rho[r2] if r2 and r2 in rho else "n/a"
    print("verdict=%s  ρ(%s)=%s  ρ(%s)=%s" % (verdict, r1, v1, r2, v2))

    # ---- 统一：先把可压缩的句子收紧（腾出 ~22 词，供新增句使用）
    t = rep(t, "As reviewers, the same judge put numeric verifiability at 4.85 and logical consistency at 4.35: the numbers were always traceable, the prose was not readable.",
            "Numeric verifiability (4.85) and logical consistency (4.35) were always high: the numbers were traceable, the prose was not readable.")
    t = rep(t, "The same judge was asked to produce two-to-four-attribute counterfactuals and to arbitrate the 51 conflicts. Both results are informative and neither is flattering.",
            "The same judge also produced two-to-four-attribute counterfactuals and arbitrated the 51 conflicts; neither result flatters.")
    t = rep(t, "with only three features this correlation is underpowered and should not be read as evidence of agreement or disagreement.",
            "with three features it is underpowered and cannot be read as agreement or disagreement.")

    t = rep(t, "Ordering by belief informativeness instead of activation gives 0.383, so what matters is that the weights track evidence at all.",
            "Ordering by belief informativeness instead gives 0.383: what matters is that the weights track evidence.")
    t = rep(t, "Calibration is separate: it flips 29.1% of decisions but leaves the rule ranking untouched (τ = 1 by construction).",
            "Calibration flips 29.1% of decisions but leaves the rule ranking untouched (τ = 1 by construction).")

    anchor = "Numeric verifiability (4.85) and logical consistency (4.35) were always high: the numbers were traceable, the prose was not readable."

    if verdict == "retain":
        add = (" Agent ratings correlate with two independent external models (%s: ρ = %s; %s: ρ = %s), "
               "which mitigates the self-evaluation concern, though both raters used few distinct levels: the agreement is in ordering, not in magnitude." % (r1, v1, r2, v2))
        t = rep(t, anchor, anchor + add)
        t = rep(t, "and the judge shares the paper's model family, so the readability gain is an upper bound pending independent validation.",
                "and the judge shares the paper's model family, but its ratings are corroborated by two external models (ρ = %s and %s)." % (v1, v2))

    elif verdict == "direction_only":
        add = (" External models confirm the direction but not the magnitude of the readability gain "
               "(ρ = %s and %s); the absolute scores remain an upper bound." % (v1, v2))
        t = rep(t, anchor, anchor + add)
        t = rep(t, "translating the traces raises it to 4.05 (p = 1.6e-11) — the bottleneck is translation.",
                "translating the traces raises it to 4.05 (p = 1.6e-11; external raters confirm the direction, "
                "the magnitude is an upper bound) — the bottleneck is translation.")

    elif verdict == "withdraw":
        t = rep(t, "rewriting the same traces as teacher-facing prose lifted readability to 4.05 (paired over twenty items, p = 1.6e-11) and causal completeness from 3.05 to 4.15.",
                "in a case study, rewriting the same traces as teacher-facing prose raised judged readability to 4.05 and causal completeness from 3.05 to 4.15, but this is not independently validated (ρ = %s and %s against external raters)." % (v1, v2))
        t = rep(t, "translating the traces raises it to 4.05 (p = 1.6e-11) — the bottleneck is translation.",
                "a case study suggests that translating the traces helps — the bottleneck is translation.")
        t = rep(t, "UCI SHAP is underpowered (n = 3),",
                "UCI SHAP is underpowered (n = 3), the readability improvement is not independently validated,")
    else:
        print("!! verdict undefined — 保持 v17 表述")

    open(DST, "w", encoding="utf-8").write(t)
    print("saved", DST)


if __name__ == "__main__":
    main()
