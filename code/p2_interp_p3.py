# -*- coding: utf-8 -*-
"""p2_interp_p3.py — 阶段三：稀疏性与覆盖率（GPU，直接读落盘 α）。"""
import csv
import os
import time

import numpy as np
import torch

import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_sparsity_coverage.csv")
THR = 0.01


def main():
    t0 = time.perf_counter()
    rows = []
    for arch in ("flat", "ibrnet"):
        for seed in range(5):
            for fold in range(5):
                tag = "%s_llm_none_group_kfold_s%d_f%d" % (arch, seed, fold)
                d = np.load(os.path.join(G.ROOT, "results/E1", tag, "predictions.npz"))
                a = G.T(d["activations"])
                act = a > THR
                n_act = act.sum(1).to(torch.float64)
                mean_a = a.mean(0)                       # 全局规则重要性（均值 α）
                topk = torch.argsort(mean_a, descending=True)
                cov = {}
                for K in (1, 3, 5, 10):
                    sel = topk[:K]
                    cov["coverage_top%d" % K] = act[:, sel].any(1).to(torch.float64).mean().item()
                counts = act.sum(0)
                rows.append(dict(config="%s_llm" % arch, seed=seed, fold=fold,
                                 n_rules=a.shape[1], mean_active=n_act.mean().item(),
                                 median_active=n_act.median().item(),
                                 p90_active=torch.quantile(n_act, 0.9).item(),
                                 **cov,
                                 n_never_activated=int((counts == 0).sum().item()),
                                 frac_never=int((counts == 0).sum().item()) / a.shape[1]))
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby("config").agg(mean_active=("mean_active", "mean"), median_active=("median_active", "mean"),
                                p90=("p90_active", "mean"), cov1=("coverage_top1", "mean"),
                                cov3=("coverage_top3", "mean"), cov5=("coverage_top5", "mean"),
                                cov10=("coverage_top10", "mean"), never=("n_never_activated", "mean"))
    print(g.round(3).to_string())
    print("\nsaved", CSV, len(rows), "rows | %.1fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
