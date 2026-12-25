# -*- coding: utf-8 -*-
"""p2_make_v22.py — v21 → v22：反事实表述一致性收尾。

一致性通读（任务二）发现唯一未限定处：§6.5 LLM 段
"none flipped the model" 未标数据集，而 §6.6 已确立"单属性反事实稳健性依赖特征丰富度"
（OULAD 0/200 vs UCI 697 BRB 16.6%）。按"以 §6.6 为准、其他位置向它对齐"的规则补限定。

为守住 §6.5 ≤ 750 词，同段等量压缩一处（数字不变）。
另补 UCI 697 数据集引用（此前全文未引用），Method 节等量压缩以维持词数。
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v21.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v22.md")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


def main():
    t = open(SRC, encoding="utf-8").read()

    # 1) 一致性修正：LLM 生成的反事实是 OULAD 实验，补数据集限定
    t = rep(t, "neither flatters — none flipped the model, and all 51 conflicts were judged acceptable (§6.6–6.7).",
            "neither flatters — none flipped the model on OULAD, and all 51 conflicts were judged acceptable (§6.6–6.7).")

    # 2) 等量压缩（不动数字）：§6.5 维持 750 词以内
    t = rep(t, "the BRB flips on 16.6% of cases against the MLP's 10.4%",
            "the BRB flips on 16.6% against the MLP's 10.4%")

    # 3) 补 UCI 697 数据集引用（此前全文未引用该数据集，属引用缺口）。
    #    DOI 10.24432/C5MC89 已于 2026-10-22 在 archive.ics.uci.edu 核实（CC BY 4.0）。
    #    +4 词，同节等量压缩 -4 词，Method 节维持 799。
    t = rep(t, "UCI 697 supplies 4,424 records in the same three classes",
            "UCI 697 [Realinho et al., 2021] supplies 4,424 records in the same three classes")
    t = rep(t, "the uniform and Dirichlet-random priors use the identical rule skeleton, so only the beliefs differ.",
            "uniform and Dirichlet-random priors use the same skeleton, so only beliefs differ.")
    t = rep(t, "are unchanged, and no optimisation is involved, which makes this a test of prior content alone.",
            "are unchanged; no optimisation is involved, making this a test of prior content alone.")

    open(DST, "w", encoding="utf-8").write(t)
    print("saved", DST)


if __name__ == "__main__":
    main()
