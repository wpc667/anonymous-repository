# -*- coding: utf-8 -*-
"""p2_interp_fix_stability.py — 任务六：固定种子 + 3 次重启的规则重要性共识。

口径：E2G flat_llm_l1_lam0.5 gp3（同超参、同 group_kfold 划分、不同 CMA-ES 初始化）。
  重启组 R = {s0, s1, s2}；留出集 H = {s3, s4}（单次运行）。
  共识 1（α-median）：α 逐元素中位数（对每个样本、每条规则取 3 次的中位）。
  共识 2（β-median）：β 与 δ 逐元素中位数 → 用中位参数重算 α。
  指标：τ(共识, 每次重启)、τ(共识, 留出单次)、τ(重启两两) 作为基线。
"""
import csv, itertools, os
import numpy as np, torch
import p2_interp_gpu as G
from p2_interp_p2 import tau_mean

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_interp_fix_stability.csv")


def main():
    df, X, y = G.load_data()
    rs = G.ruleset_for("llm")
    refs_cache = {}
    rows = []
    for fold in range(5):
        alphas, betas, deltas, idxs = [], [], [], []
        for seed in range(5):
            tag = "flat_llm_l1_lam0.5_group_kfold_s%d_f%d_gp3" % (seed, fold)
            d = np.load(os.path.join(G.ROOT, "results/E2G", tag, "predictions.npz"))
            refs = refs_cache.setdefault(fold, G.build_refs(X, d["train_idx"]))
            alphas.append(G.T(d["activations"]))
            betas.append(G.T(d["beta"]))
            deltas.append(G.T(d["delta"]))
            idxs.append(d["test_idx"])
        common = idxs[0]
        for i in range(1, 5):
            common = np.intersect1d(common, idxs[i])
        pos = [np.searchsorted(ix, common) for ix in idxs]
        A = [a[G.T(p).long()] for a, p in zip(alphas, pos)]
        B = betas  # β 与样本无关
        D = deltas

        # 基线：重启组两两
        trio = [0, 1, 2]
        for i, j in itertools.combinations(trio, 2):
            t = tau_mean(A[i], A[j])
            rows.append(dict(fold=fold, strategy="pairwise_restart",
                             pair="s%d_s%d" % (i, j), tau_mean=t.mean().item(),
                             tau_std=t.std().item(), n=int(len(common))))
        # 共识 1：α 中位数
        a_med = torch.stack([A[i] for i in trio]).median(dim=0).values
        for j in trio:
            t = tau_mean(a_med, A[j])
            rows.append(dict(fold=fold, strategy="alpha_median_vs_restart",
                             pair="med_s%d" % j, tau_mean=t.mean().item(),
                             tau_std=t.std().item(), n=int(len(common))))
        for j in (3, 4):
            t = tau_mean(a_med, A[j])
            rows.append(dict(fold=fold, strategy="alpha_median_vs_heldout",
                             pair="med_s%d" % j, tau_mean=t.mean().item(),
                             tau_std=t.std().item(), n=int(len(common))))
        # 共识 2：中位参数重算 α
        b_med = torch.stack([B[i] for i in trio]).median(dim=0).values
        d_med = torch.stack([D[i] for i in trio]).median(dim=0).values
        p_ = os.path.join(G.ROOT, "results/E2G",
                          "flat_llm_l1_lam0.5_group_kfold_s0_f%d_gp3" % fold, "predictions.npz")
        u = G.Unit(p_, rs, refs_cache[fold])
        a_par = G.forward_alpha(G.T(X[common]), u.st, u.theta, d_med,
                                group_of=getattr(u.st, "group_of", None))
        for j in trio:
            t = tau_mean(a_par, A[j])
            rows.append(dict(fold=fold, strategy="beta_median_vs_restart",
                             pair="medparam_s%d" % j, tau_mean=t.mean().item(),
                             tau_std=t.std().item(), n=int(len(common))))
        for j in (3, 4):
            t = tau_mean(a_par, A[j])
            rows.append(dict(fold=fold, strategy="beta_median_vs_heldout",
                             pair="medparam_s%d" % j, tau_mean=t.mean().item(),
                             tau_std=t.std().item(), n=int(len(common))))
        # 下游指标（ACC/AUC）——中位参数的模型
        yt = np.load(p_)["labels"]
        ytc = yt[pos[0]]
        from sklearn.metrics import roc_auc_score
        pr = G.fuse(a_par, b_med, "flat").cpu().numpy()
        auc_par = roc_auc_score(ytc, pr, multi_class="ovr", average="macro")
        auc_single = float(np.mean([
            roc_auc_score(ytc, G.fuse(A[j], B[j], "flat").cpu().numpy(),
                          multi_class="ovr", average="macro") for j in trio]))
        rows.append(dict(fold=fold, strategy="metrics", pair="auc_median_param",
                         tau_mean="", tau_std="", n=int(len(common)), auc=auc_par,
                         auc_single_mean=auc_single))
        print("fold%d  α-med τ vs restarts %.3f / vs heldout %.3f | β-med vs restarts %.3f / heldout %.3f | AUC %.4f vs %.4f" % (
            fold,
            np.mean([r["tau_mean"] for r in rows if r["fold"] == fold and r["strategy"] == "alpha_median_vs_restart"]),
            np.mean([r["tau_mean"] for r in rows if r["fold"] == fold and r["strategy"] == "alpha_median_vs_heldout"]),
            np.mean([r["tau_mean"] for r in rows if r["fold"] == fold and r["strategy"] == "beta_median_vs_restart"]),
            np.mean([r["tau_mean"] for r in rows if r["fold"] == fold and r["strategy"] == "beta_median_vs_heldout"]),
            auc_par, auc_single))

    keys = sorted({k for r in rows for k in r})
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d[d.strategy != "metrics"].groupby("strategy").agg(
        tau=("tau_mean", "mean"), sd=("tau_mean", "std"), n=("tau_mean", "size"))
    print("\n" + g.round(4).to_string())
    mm = d[d.strategy == "metrics"]
    print("\nAUC：中位参数 %.4f vs 单次均值 %.4f" % (mm.auc.mean(), mm.auc_single_mean.mean()))
    print("saved", CSV)


if __name__ == "__main__":
    main()
