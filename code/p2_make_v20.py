# -*- coding: utf-8 -*-
"""p2_make_v20.py — v19 → v20：在 §6.5 补两句限定（类间稳健 / 中英差异不可归因）。

字数平衡：两句共约 37 词，同段压缩反事实句（约 38 词）以守住 650–750。
压缩后的反事实细节仍在 §6.6（k 扫描）与 §6.7（单调性校验）完整保留。
数值来自 results/v9_selfeval_matrix.csv：原始类 1.02–1.70、生成类 3.65–4.53。
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v19.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v20.md")


def rep(text, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, text)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:70])
    return text[:m.start()] + new + text[m.end():]


def main():
    t = open(SRC, encoding="utf-8").read()

    # 1) 类间分离稳健
    t = rep(t, "within the generated set it falls to 0.37, and the third rater scores Chinese explanations 0.6 lower.",
            "within the generated set it falls to 0.37, and the third rater scores Chinese explanations "
            "0.6 lower. Class separation is robust (raw 1.0–1.7 vs generated 3.7–4.5 across all four "
            "raters); only within-class ordering is noisy. The gap may be rater-language bias or a "
            "genuine translation-quality difference; we cannot separate them here.")

    # 1b) 为守住字数，压缩忠实度句（数字与结论不变）
    t = rep(t, "Deleting rules in order of activation weight destroys the predicted-class probability faster than deleting them at random",
            "Deleting rules in activation order destroys the predicted-class probability faster than random deletion")
    t = rep(t, "across all four raters", "across four raters")

    # 2) 压缩反事实段（细节保留在 §6.6/§6.7）
    t = rep(t, "Of 150 generated counterfactuals (at most four attributes) none flipped the model, nor did 150 random perturbations; validity is zero up to five attributes, then 0.78 at six moved to the 90th percentile and 0.78 at ten to the median. On conflicts the judge called all 51 acceptable and none genuine, matching a monotonicity check.",
            "No generated counterfactual flipped the model, nor did any random perturbation, and all 51 "
            "conflicts were judged acceptable; §6.6–6.7 give the sweep and the monotonicity check.")

    open(DST, "w", encoding="utf-8").write(t)
    print("saved", DST)


if __name__ == "__main__":
    main()
