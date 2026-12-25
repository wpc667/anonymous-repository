# -*- coding: utf-8 -*-
"""p2_interp_p2.py — 阶段二：解释稳定性（Kendall-τ-b，GPU 批量）。

两条轴：
  1) 种子轴：同一 fold 的 5 个种子两两比较 α 的规则排序；
  2) 扰动轴：测试样本加 1% / 5% 高斯噪声（按特征标准差缩放）后重算 α，与无噪声比较。
τ 用 τ-b（处理 α 大量并列 0 的情况）；全部在 GPU 上按块计算，无逐样本循环。
"""
import csv
import itertools
import os
import time

import numpy as np
import torch

import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_stability.csv")
CHUNK = 400


def kendall_tau_b(A, B):
    """A,B:(B,L) -> τ-b (B,)。块内 (B,L,L) 比较矩阵。"""
    Bn, L = A.shape
    def signmat(M):
        return torch.sign(M.unsqueeze(2) - M.unsqueeze(1))        # (B,L,L)
    sa, sb = signmat(A), signmat(B)
    iu = torch.triu(torch.ones(L, L, device=A.device, dtype=torch.bool), diagonal=1)
    conc = (sa * sb)[:, iu]
    c_minus_d = conc.sum(1)
    n0 = L * (L - 1) / 2.0
    def ties(M):
        eq = (M.unsqueeze(2) == M.unsqueeze(1))[:, iu]
        t = eq.sum(1).to(A.dtype)
        return t * (t + 1) / 2.0 if False else t
    # τ-b 的并列校正：n1 = Σ t(t-1)/2，t 为并列组大小
    def tie_term(M):
        eqs = (M.unsqueeze(2) == M.unsqueeze(1))[:, iu]           # 对上是否并列
        # 每行的并列对数 = n1（两两并列的对数），这正是 τ-b 公式里的 n1
        return eqs.sum(1).to(A.dtype)
    n1, n2 = tie_term(A), tie_term(B)
    denom = torch.sqrt((n0 - n1).clamp(min=1e-12) * (n0 - n2).clamp(min=1e-12))
    return (c_minus_d / denom).clamp(-1, 1)


def tau_mean(A, B):
    taus = []
    for s in range(0, A.shape[0], CHUNK):
        e = min(A.shape[0], s + CHUNK)
        taus.append(kendall_tau_b(A[s:e], B[s:e]))
    return torch.cat(taus)


def main():
    t0 = time.perf_counter()
    df, X, y = G.load_data()
    sd = X.std(0)
    mu = X.mean(0)
    rs = G.ruleset_for("llm")
    rows = []
    detail = []

    for arch in ("flat", "ibrnet"):
        # ---------- 种子轴 ----------
        for fold in range(5):
            alphas, idxs = [], []
            for seed in range(5):
                p_ = os.path.join(G.ROOT, "results/E1",
                                  "%s_llm_none_group_kfold_s%d_f%d" % (arch, seed, fold),
                                  "predictions.npz")
                d = np.load(p_)
                alphas.append(G.T(d["activations"]))
                idxs.append(d["test_idx"])
            common = idxs[0]
            for i in range(1, 5):
                common = np.intersect1d(common, idxs[i])
            pos = [np.searchsorted(ix, common) for ix in idxs]
            A = [a[G.T(p).long()] for a, p in zip(alphas, pos)]
            for i, j in itertools.combinations(range(5), 2):
                tau = tau_mean(A[i], A[j])
                rows.append(dict(config="%s_llm" % arch, comparison_type="seed",
                                 tau_mean=tau.mean().item(), tau_std=tau.std().item(),
                                 n_pairs=len(common)))
                detail.append(dict(config="%s_llm" % arch, comparison_type="seed_s%d_vs_s%d" % (i, j),
                                   fold=fold, tau_mean=tau.mean().item(), tau_std=tau.std().item(),
                                   n_pairs=len(common)))

        # ---------- 扰动轴 ----------
        for fold in range(5):
            p_ = os.path.join(G.ROOT, "results/E1",
                              "%s_llm_none_group_kfold_s0_f%d" % (arch, fold), "predictions.npz")
            d = np.load(p_)
            refs = G.build_refs(X, d["train_idx"])
            u = G.Unit(p_, rs, refs)
            te = u.test_idx
            Xte = G.T(X[te])
            _, a_clean = u.forward(Xte)
            for pct in (1, 5):
                gen = torch.Generator(device=G.DEV)
                gen.manual_seed(1000 + pct)
                noise = torch.randn(Xte.shape, generator=gen, device=G.DEV, dtype=G.DT)
                Xn = Xte + (pct / 100.0) * G.T(sd) * noise
                _, a_noisy = u.forward(Xn)
                tau = tau_mean(a_clean, a_noisy)
                rows.append(dict(config="%s_llm" % arch, comparison_type="noise_%dpct" % pct,
                                 tau_mean=tau.mean().item(), tau_std=tau.std().item(),
                                 n_pairs=int(a_clean.shape[0])))
                detail.append(dict(config="%s_llm" % arch, comparison_type="noise_%dpct" % pct,
                                   fold=fold, tau_mean=tau.mean().item(),
                                   tau_std=tau.std().item(), n_pairs=int(a_clean.shape[0])))
            print("%s fold%d  clean vs noise done" % (arch, fold))

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "comparison_type", "tau_mean", "tau_std", "n_pairs"])
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "v6_stability_detail.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "comparison_type", "fold", "tau_mean",
                                          "tau_std", "n_pairs"])
        w.writeheader()
        w.writerows(detail)

    import pandas as pd
    dd = pd.DataFrame(detail)
    print("\n=== 聚合（detail 粒度）===")
    g = dd.groupby(["config", "comparison_type"]).agg(
        tau=("tau_mean", "mean"), sd=("tau_mean", "std"), n=("tau_mean", "size"))
    print(g.round(4).to_string())
    print("\nsaved", CSV)
    print("阶段二耗时 %.1f s" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
