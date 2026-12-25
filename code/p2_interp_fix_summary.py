# -*- coding: utf-8 -*-
"""p2_interp_fix_summary.py — 两个修复实验的派生差值落盘（供论文数字溯源）。"""
import csv, os
import pandas as pd
from scipy import stats
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")


def main():
    c = pd.read_csv(os.path.join(OUT, "v6_interp_fix_conflict.csv"))
    base = c[c.repair == "baseline"].set_index(["seed", "fold"])
    rows = []
    for r in ("conflict_aware_prior", "rule_merging"):
        o = c[c.repair == r].set_index(["seed", "fold"])
        for m, col in (("dACC", "acc"), ("dF1", "f1"), ("dAUC", "auc")):
            d = float((o[col] - base[col]).mean())
            t, p = stats.ttest_rel(o[col], base[col])
            rows.append(dict(repair=r, metric=m, value=round(d, 4), p=float(p),
                             conflicts=int(o.n_conflict_pairs.iloc[0]),
                             n_rules=int(o.n_rules.iloc[0])))
    s = pd.read_csv(os.path.join(OUT, "v6_interp_fix_stability.csv"))
    g = s[s.strategy != "metrics"].groupby("strategy").tau_mean.mean()
    for k, v in g.items():
        rows.append(dict(repair=k, metric="tau", value=round(float(v), 3), p="", conflicts="", n_rules=""))
    m = s[s.strategy == "metrics"]
    rows.append(dict(repair="metrics", metric="auc_median_param",
                     value=round(float(m.auc.mean()), 4), p="", conflicts="", n_rules=""))
    rows.append(dict(repair="metrics", metric="auc_single_mean",
                     value=round(float(m.auc_single_mean.mean()), 4), p="", conflicts="", n_rules=""))
    p = os.path.join(OUT, "v6_interp_fix_summary.csv")
    pd.DataFrame(rows).to_csv(p, index=False)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
