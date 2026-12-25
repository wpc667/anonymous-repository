# -*- coding: utf-8 -*-
"""p2_make_v21.py — v20 → v21：把 §6.6 的反事实叙事从"BRB 永远稳健"改为
"特征丰富度调节分布式证据"（UCI 697 上方向反转，BRB 16.6% vs MLP 10.4%）。

数据源（全部从 CSV 读取）：
  OULAD   results/v6_counterfactual.csv        BRB 0/200（单属性/双属性）、ref_all 8.33 vs 25.15 sd
  UCI697  results/v10_uci697_counterfactual.csv BRB 0.1658 vs MLP 0.1038（各 150 单元，n=100/单元）
  规则宽度 data/p2_rules_parsed.json 108 条 × 3 属性 / 12 特征；
           data/uci697_rules_llm.json 27 条 × 3 属性 / 3 特征
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v20.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v21.md")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


SEC66 = """### 6.6 Feature richness modulates distributed evidence

On OULAD the rule base is immune to small edits. All 200 confident predictions survive every
single-attribute move within ±50% of a standard deviation, every substitution to another reference
state, and every two-attribute edit, whereas the MLP flips in 189 of 200 cases at a mean distance
of 0.33 sd. Only when all twelve attributes move together does the rule base yield, and then its
total distance is a third of the MLP's (8.33 against 25.15 sd); a sweep puts the flip threshold at
six attributes moved to the 90th percentile and ten moved to the median. The boundary is a ridge,
not a surface with a nearby normal.

On UCI 697 the same experiment reverses. With three features and 27 rules the BRB flips on 16.6% of
cases against the MLP's 10.4% (150 paired cells of 100 samples), and the gap is not a tie — the
rule base is the more fragile model. The mechanism is coverage. Each OULAD rule matches three of
twelve attributes, so moving one redistributes weight inside a quarter of its antecedent while the
other three quarters keep voting; each UCI 697 rule matches three of three, so moving one attribute
rewrites the entire match and the rule fires or dies outright. Distributed evidence is therefore not
a property of the model class but of the ratio between rule width and feature count.

This has a deployment consequence. When the feature count is small — below five, say — the
single-attribute robustness that motivates a rule base is absent, and the honest response is not to
claim it: run multi-attribute audits instead of single-feature recommendations, merge near-duplicate
rules so that fewer, wider antecedents cannot be toggled by one input, and keep the conflict monitor
of §6.7 active. The OULAD result should be read as "distributed evidence at twelve features", not as
"BRBs are robust"."""


def main():
    t = open(SRC, encoding="utf-8").read()
    print("§6.6 草稿词数:", len(SEC66.split()))

    # 1) 替换整个 §6.6（从标题到 §6.7 前）
    i = t.index("### 6.6 Why single-attribute counterfactuals do not exist")
    j = t.index("### 6.7 Rule-base auditing")
    t = t[:i] + SEC66 + "\n\n" + t[j:]

    # 2) §6.5 第一处反事实段：加 OULAD 限定（该结论不再跨数据集成立）
    t = rep(t, "**Single-attribute counterfactuals do not exist.** In 200 of 200 confident cases no one- or two-attribute edit flips the decision",
            "**Single-attribute counterfactuals do not exist on OULAD.** In 200 of 200 confident cases no one- or two-attribute edit flips the decision")

    # 3) §6.5 UCI 段末句：改为"方向反转 + 指向 §6.6 的特征丰富度假说"
    t = rep(t, "Faithfulness, sparsity and stability replicate; attribution consistency and the counterfactual advantage do not.",
            "Faithfulness, sparsity and stability replicate; attribution consistency is underpowered, and "
            "counterfactual behaviour reverses direction (BRB 16.6% vs MLP 10.4%), consistent with the "
            "feature-richness hypothesis in §6.6.")

    # 4) §6.5 UCI 段内的反事实句：补"方向反转"措辞
    t = rep(t, "Two results do not transfer. Single-attribute counterfactuals are not an advantage here: the BRB flips on 0.166 of cases against the MLP's 0.104, where OULAD gives 0.000 against 0.945.",
            "One result reverses. Single-attribute counterfactuals are not an advantage here: the BRB flips "
            "on 0.166 of cases against the MLP's 0.104, where OULAD gives 0.000 against 0.945 — the richer "
            "feature set, not the model class, is what buys robustness (§6.6).")

    # 5) §7 Limitations 第 9 条：反事实改为"特征丰富度依赖"
    t = rep(t, "on UCI 697 faithfulness, sparsity and stability replicate while the counterfactual advantage does not,",
            "on UCI 697 faithfulness, sparsity and stability replicate while counterfactual robustness reverses "
            "(BRB 16.6% vs MLP 10.4%: feature-richness-dependent, not intrinsic),")

    # 6) Figure 5 图注：删除与新数据冲突的"structural / not a defect"表述
    t = rep(t, "counterfactual non-existence is structural and reflects distributed-evidence reasoning rather than a defect.",
            "counterfactual non-existence holds on OULAD (twelve features) and reverses on UCI 697 (three), so it is "
            "reported as feature-richness-dependent (§6.6).")

    open(DST, "w", encoding="utf-8").write(t)
    print("saved", DST)


if __name__ == "__main__":
    main()
