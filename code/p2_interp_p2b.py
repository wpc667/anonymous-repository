# -*- coding: utf-8 -*-
"""p2_interp_p2b.py — 阶段二补测：真正有随机性的配置（E2G 锚定 λ=0.5, gp3）的种子稳定性。
E1 无训练 → α 与种子无关（τ≈1 属构造性平凡），必须补一个 β 被优化的配置才算测到"种子敏感性"。
输出追加到 results/v6_stability.csv（追加前先删同名旧行不必要：本脚本写 v6_stability_e2g.csv）。
"""
import csv
import itertools
import os

import numpy as np
import torch

import p2_interp_gpu as G
from p2_interp_p2 import tau_mean

OUT = os.path.join(G.ROOT, "results")


def main():
    df, X, y = G.load_data()
    rs = G.ruleset_for("llm")
    rows = []
    for fold in range(5):
        alphas, idxs, betas = [], [], []
        for seed in range(5):
            tag = "flat_llm_l1_lam0.5_group_kfold_s%d_f%d_gp3" % (seed, fold)
            d = np.load(os.path.join(G.ROOT, "results/E2G", tag, "predictions.npz"))
            alphas.append(G.T(d["activations"]))
            idxs.append(d["test_idx"])
            betas.append(d["beta"])
        common = idxs[0]
        for i in range(1, 5):
            common = np.intersect1d(common, idxs[i])
        pos = [np.searchsorted(ix, common) for ix in idxs]
        A = [a[G.T(p).long()] for a, p in zip(alphas, pos)]
        for i, j in itertools.combinations(range(5), 2):
            tau = tau_mean(A[i], A[j])
            # 同时记录 β 的实际差异（证明种子确实改变了参数）
            dbeta = float(np.abs(betas[i] - betas[j]).max())
            rows.append(dict(config="flat_llm_l1_grouped", comparison_type="seed",
                             tau_mean=tau.mean().item(), tau_std=tau.std().item(),
                             n_pairs=len(common), max_abs_dbeta=dbeta))
        print("fold%d done  tau(s0,s1)=%.3f" % (fold, tau_mean(A[0], A[1]).mean().item()))

    p = os.path.join(OUT, "v6_stability_e2g.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print("\nE2G 种子稳定性：τ = %.4f ± %.4f（n=%d 对），β 最大差 %.4f" % (
        d.tau_mean.mean(), d.tau_mean.std(), len(d), d.max_abs_dbeta.max()))
    print("saved", p)


if __name__ == "__main__":
    main()
