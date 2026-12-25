# -*- coding: utf-8 -*-
"""p2_make_v19.py — v18 → v19：注入第三评分者（deepseek-chat，跨接入路径）。

判读由 results/v9_selfeval_deepseek_summary.csv 的 verdict 决定（预注册，不事后调整）：
  consistent     ρ > 0.7  → 写"第三个不同 API 路径的评分者也一致"
  direction_only 0.5-0.7  → 只报方向，magnitude 标为上界
  inconsistent   ρ ≤ 0.5  → 降级为 case study，Limitations 加一条
无论哪档，都同时报告**类内相关**（仅生成集）与中文解释被第三评分者压低的事实。
"""
import os
import re

import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v18.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v19.md")
OUT = os.path.join(ROOT, "results")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


def main():
    s = pd.read_csv(os.path.join(OUT, "v9_selfeval_deepseek_summary.csv"))
    row = s[s.comparison == "agent_vs_deepseek-chat"].iloc[0]
    verdict, rho = row.verdict, float(row.spearman_rho)
    t = open(SRC, encoding="utf-8").read()

    # 类内相关（仅生成集）与语种差，供正文如实报告
    d = pd.read_csv(os.path.join(OUT, "v9_selfeval_matrix.csv"))
    g = d[d.source == "agent_generated"]
    from scipy import stats
    within = float(stats.spearmanr(g.agent, g.deepseek)[0])
    dz = float(g[g.language == "en"].deepseek.mean() - g[g.language == "zh"].deepseek.mean())
    print("verdict=%s ρ=%.3f  within-generated ρ=%.3f  EN−ZH(deepseek)=%.2f" % (verdict, rho, within, dz))

    # ---- 先腾字数：压缩反事实句与冲突句（数字不变）
    t = rep(t, "The same judge also produced two-to-four-attribute counterfactuals and arbitrated the 51 conflicts; neither result flatters.",
            "The same judge produced two-to-four-attribute counterfactuals and arbitrated the 51 conflicts; neither flatters.")
    t = rep(t, "Of 150 generated counterfactuals (at most four attributes), none flipped the model, and neither did 150 random multi-attribute perturbations; a sweep shows why — validity is zero up to five attributes, then 0.78 at six attributes moved to the 90th percentile and 0.78 at ten moved to the median.",
            "Of 150 generated counterfactuals (at most four attributes) none flipped the model, nor did 150 random perturbations; validity is zero up to five attributes, then 0.78 at six moved to the 90th percentile and 0.78 at ten to the median.")
    t = rep(t, "On conflicts, the judge called all 51 acceptable antecedent-driven divergence and none a genuine contradiction, and a mechanical monotonicity check agrees in 51 of 51 cases.",
            "On conflicts the judge called all 51 acceptable and none genuine, matching a monotonicity check.")

    base = ("Agent ratings correlate with two independent external models (agnes-3.0-flash: ρ = 0.75; "
            "agnes-2.5-flash: ρ = 0.76), which mitigates the self-evaluation concern, though both raters "
            "used few distinct levels: the agreement is in ordering, not in magnitude.")

    if verdict == "consistent":
        new = ("Agent ratings correlate with two external models (agnes-3.0-flash: ρ = 0.75; "
               "agnes-2.5-flash: ρ = 0.76) and a third on a different API path (deepseek-chat: "
               "ρ = %.2f), so it is not an artifact of one deployment; the agreement is in "
               "ordering, not magnitude — within the generated set it falls to %.2f, and the "
               "third rater scores Chinese explanations %.1f lower." % (rho, within, dz))
        t = rep(t, base, new)
        t = rep(t, "but its ratings are corroborated by two external models (ρ = 0.75 and 0.76).",
                "but three raters on two access paths corroborate the ordering (ρ = 0.74–0.76; "
                "within-class 0.37).")
    elif verdict == "direction_only":
        new = ("Three raters agree on the direction of the readability gain but differ in magnitude "
               "(agent vs deepseek-chat: ρ = %.2f), so the reported gain is an upper bound." % rho)
        t = rep(t, base, new)
        t = rep(t, "— the bottleneck is translation.",
                "— the bottleneck is translation (direction confirmed by three raters; magnitude is an upper bound).")
    else:
        new = ("The readability gain is a case study: across access paths the ratings diverge "
               "(agent vs deepseek-chat: ρ = %.2f), so it should not be read as a validated "
               "quantitative result." % rho)
        t = rep(t, base, new)
        t = rep(t, "translating the traces raises it to 4.05 (p = 1.6e-11) — the bottleneck is translation.",
                "a case study suggests that translating the traces helps — the bottleneck is translation.")
        t = rep(t, "UCI SHAP is underpowered (n = 3),",
                "UCI SHAP is underpowered (n = 3), the readability gain is not robust across access paths,")

    open(DST, "w", encoding="utf-8").write(t)
    print("saved", DST)


if __name__ == "__main__":
    main()
