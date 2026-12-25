# -*- coding: utf-8 -*-
"""p2_interp_p9.py — 阶段九：规则审计（CPU-only：规则层汉明距离与 argmax 比较，无张量计算价值）。

1. 近似冗余：前件汉明距离 ≤1 且 argmax(β) 相同；
2. 潜在冲突：距离 ≤1 但 argmax 相反（N=0 vs S=2）；
3. 语义漂移：锚定前后（先验 β → E2G λ0.5 的 β）argmax 翻转率，按前件 pattern 分组。
"""
import csv, glob, itertools, json, os
from collections import Counter, defaultdict
import numpy as np
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
NAMES = ["N", "M", "S"]


def main():
    rs = G.ruleset_for("llm")
    rules = rs.flat_rules()
    prior_beta = np.stack([r.belief for r in rules])
    levels = np.array([[r.antecedent[f] for f in r.antecedent] for r in rules])
    feats = [list(r.antecedent.keys()) for r in rules]
    argmax = prior_beta.argmax(1)

    pairs = []
    for i, j in itertools.combinations(range(len(rules)), 2):
        if feats[i] != feats[j]:
            continue                                  # 跨组不可比（属性不同）
        dist = int((levels[i] != levels[j]).sum())
        if dist > 1:
            continue
        kind = ("conflict" if {argmax[i], argmax[j]} == {0, 2}
                else ("redundant" if argmax[i] == argmax[j] else "near_miss"))
        pairs.append(dict(kind=kind, rule_a=rules[i].rule_id, rule_b=rules[j].rule_id,
                          group=rules[i].group, hamming=dist,
                          argmax_a=NAMES[argmax[i]], argmax_b=NAMES[argmax[j]],
                          belief_l1=float(np.abs(prior_beta[i] - prior_beta[j]).sum())))

    # 锚定后的语义漂移（E2G λ0.5, 25 run）
    flips, total = Counter(), Counter()
    for p_ in sorted(glob.glob(os.path.join(G.ROOT, "results/E2G/*lam0.5*gp3/predictions.npz"))):
        d = np.load(p_)
        b = d["beta"]
        am = b.argmax(1)
        for k, r in enumerate(rules):
            total[r.pattern] += 1
            flips[r.pattern] += int(am[k] != argmax[k])
    drift = {k: flips[k] / total[k] for k in total}

    with open(os.path.join(OUT, "v6_rule_audit.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(pairs[0].keys()) + ["drift_a", "drift_b"])
        w.writeheader()
        for p in pairs:
            p["drift_a"] = round(drift.get(next(r.pattern for r in rules if r.rule_id == p["rule_a"]), 0), 3)
            p["drift_b"] = round(drift.get(next(r.pattern for r in rules if r.rule_id == p["rule_b"]), 0), 3)
            w.writerow(p)

    c = Counter(p["kind"] for p in pairs)
    n = len(rules)
    print("规则 %d 条；距离 ≤1 的可比规则对 %d（占全部对 %.1f%%）" % (
        n, len(pairs), 100 * len(pairs) / (n * (n - 1) / 2)))
    print("  redundant（同 argmax）: %d" % c["redundant"])
    print("  conflict （argmax 相反）: %d" % c["conflict"])
    print("  near_miss（其他）: %d" % c["near_miss"])
    red_rules = {p_["rule_a"] for p_ in pairs if p_["kind"] == "redundant"} | \
                {p_["rule_b"] for p_ in pairs if p_["kind"] == "redundant"}
    con_rules = {p_["rule_a"] for p_ in pairs if p_["kind"] == "conflict"} | \
                {p_["rule_b"] for p_ in pairs if p_["kind"] == "conflict"}
    print("冗余规则占比（参与 ≥1 条同 argmax 近邻对的规则 / 108）: %.1f%% (%d 条)" % (
        100 * len(red_rules) / n, len(red_rules)))
    print("冲突规则占比: %.1f%% (%d 条)" % (100 * len(con_rules) / n, len(con_rules)))
    print("近邻对中 redundant 占 %.1f%%" % (100 * c["redundant"] / len(pairs)))
    print("\n锚定后 argmax 翻转率（按 pattern，25 run 平均）：")
    for k, v in sorted(drift.items(), key=lambda x: -x[1])[:8]:
        print("  %-10s %.1f%%  (n_rules=%d)" % (k, 100 * v, total[k] // 25))
    print("\n总体翻转率：%.1f%%" % (100 * sum(flips.values()) / max(1, sum(total.values()))))


if __name__ == "__main__":
    main()
