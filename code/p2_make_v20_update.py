# -*- coding: utf-8 -*-
"""p2_make_v20_update.py — 补齐 v20：把 UCI 697 三个新维度（稳定性/反事实/校准）注入 §6.5。

数据源（全部从 CSV 读取，不估算）：
  results/v10_uci697_stability.csv       τ(1%)=0.8826  τ(5%)=0.8533
  results/v10_uci697_counterfactual.csv  BRB 0.1658 vs MLP 0.1038（150 单元）
  results/v10_uci697_calibration.csv     flip 0.3231 / τ=1.0 / F1 0.4480→0.5815 / ACC 0.6146→0.6401
为守住 §6.5 ≤750 词，同步压缩稳定性/LLM/冲突/反事实四段的冗余从句（数字与结论不变）。
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v20.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v20.md")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


def main():
    t = open(SRC, encoding="utf-8").read()
    log = []

    # ---------- 1) 压缩：稳定性段 ----------
    t2 = rep(t,
        "Across seeds it does not: untrained runs agree at τ = 0.997 only because nothing is fitted, "
        "and once anchoring rewrites beliefs agreement falls to 0.695, one fold reaching 0.483.",
        "Across seeds it does not: once anchoring rewrites beliefs agreement falls to τ = 0.695 "
        "(one fold 0.483), the 0.997 of untrained runs being trivial since nothing is fitted.")
    t = t2; log.append("稳定性段压缩")

    # ---------- 2) 压缩：LLM 段 ----------
    t = rep(t, "rated the twenty traces above at readability 1.70 out of 5, because they speak of α, ER and argmax",
            "rated those traces at readability 1.70 out of 5, since they speak of α, ER and argmax")
    t = rep(t, "Numeric verifiability (4.85) and logical consistency (4.35) were always high: the numbers were traceable, the prose was not readable.",
            "Numeric verifiability (4.85) and consistency (4.35) were always high: the numbers traced, the prose did not.")
    t = rep(t, "Agent ratings correlate with two external models (agnes-3.0-flash: ρ = 0.75; agnes-2.5-flash: ρ = 0.76) and a third on a different API path (deepseek-chat: ρ = 0.74), so it is not an artifact of one deployment",
            "Agent ratings track two external models (agnes-3.0-flash ρ = 0.75; agnes-2.5-flash ρ = 0.76) and a third on another API path (deepseek-chat ρ = 0.74), so it is not one deployment's artifact")
    t = rep(t, "The gap may be rater-language bias or a genuine translation-quality difference; we cannot separate them here.",
            "The Chinese-English gap may be rater-language bias or a genuine translation difference; we cannot separate them here.")
    log.append("LLM 段压缩")

    # ---------- 3) 压缩：冲突段 / 反事实段 / judge 段 ----------
    t = rep(t, "Merging them is affordable — 43 of the 51 removed at 0.0085 AUC — but, once adjudicated, unnecessary (§6.7).",
            "Merging removes 43 of the 51 at 0.0085 AUC, but is unnecessary once adjudicated (§6.7).")
    t = rep(t, "all twelve attributes must move, at a third of the MLP's total distance (8.33 against 25.15 sd). §6.6 argues that this is distributed evidence rather than a defect.",
            "all twelve attributes must move, at a third of the MLP's distance (8.33 against 25.15 sd) — distributed evidence, not a defect (§6.6).")
    t = rep(t, "The same judge produced two-to-four-attribute counterfactuals and arbitrated the 51 conflicts; neither flatters. No generated counterfactual flipped the model, nor did any random perturbation, and all 51 conflicts were judged acceptable; §6.6–6.7 give the sweep and the monotonicity check.",
            "The same judge produced counterfactuals and arbitrated the 51 conflicts; neither flatters — none flipped the model, and all 51 conflicts were judged acceptable (§6.6–6.7).")
    log.append("冲突/反事实/judge 段压缩")

    # ---------- 4) 注入：UCI 697 三个新维度 ----------
    old_cd = ("Faithfulness and sparsity replicate; attribution consistency across datasets cannot be assessed "
              "with three features.")
    new_cd = ("1% feature noise leaves the rule ordering at τ = 0.883 (0.853 at 5%) against OULAD's 0.881 and "
              "0.831; 3.99 of 27 rules activate per student, the top five covering 88.2%. Two results do not "
              "transfer. Single-attribute counterfactuals are not an advantage here: the BRB flips on 0.166 of "
              "cases against the MLP's 0.104, where OULAD gives 0.000 against 0.945. Calibration flips 32.3% of "
              "decisions while leaving the rule ranking untouched (τ = 1), lifting macro-F1 from 0.448 to 0.582. "
              "Faithfulness, sparsity and stability replicate; attribution consistency and the counterfactual "
              "advantage do not.")
    t = rep(t, old_cd, new_cd)
    log.append("注入 UCI 三维度（稳定性/反事实/校准）")

    open(DST, "w", encoding="utf-8").write(t)
    for l in log:
        print(" -", l)
    print("saved", DST)


if __name__ == "__main__":
    main()
