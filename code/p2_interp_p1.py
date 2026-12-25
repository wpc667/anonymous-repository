# -*- coding: utf-8 -*-
"""p2_interp_p1.py — 阶段一：解释忠实度 deletion / insertion（GPU 批量 mask）。

公式
----
对样本 i，令 p_t(k) 为目标类（模型在完整规则集下的 argmax 类）概率：
  Deletion：按排序删除前 k 比例的规则后重算 p_t；AUC_del = ∫ p_t dk（k∈[0,1]），**越低越忠实**。
  Insertion：从空规则集开始按排序加入前 k 比例；AUC_ins = ∫ p_t dk，**越高越忠实**。
规则被删后在剩余规则内重新归一化 α（ER 要求 Σw=1）；全删时退化为均匀权重。

排序（三种 + 一个补充分解，见报告"自动决策"）：
  alpha            : α 本身（真实规则贡献）
  random           : 每样本独立随机排列（固定种子）
  beta_dev_prior   : |β − β_prior|（E1 无微调 → D_β=0，该排序全为 0，**退化**）
  belief_strength  : Σ|β − 1/3|（信念信息量），作为退化排序的替代对照
"""
import csv
import os
import sys

import numpy as np
import torch
from scipy import stats

import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_faithfulness_deletion_insertion.csv")
KS = np.linspace(0, 1, 11)
CHUNK = 2000
ORDERINGS = ["alpha", "random", "beta_dev_prior", "belief_strength"]


def score_matrix(u, kind, gen):
    """(B,L) 排序分数，越大越"重要"。"""
    B, L = u.alpha.shape
    if kind == "alpha":
        return u.alpha
    if kind == "random":
        return torch.rand(B, L, generator=gen, device=G.DEV, dtype=G.DT)
    if kind == "beta_dev_prior":
        prior = prior_beta(u)
        return (u.beta - prior).abs().sum(1).unsqueeze(0).expand(B, L)
    if kind == "belief_strength":
        s = (u.beta - 1.0 / 3.0).abs().sum(1)
        return s.unsqueeze(0).expand(B, L)
    raise ValueError(kind)


_PRIOR = {}


def prior_beta(u):
    """规则先验 β：E1 未微调 → 落盘 β 即先验；读规则集原始 β 更稳妥。"""
    key = u.kind
    if key not in _PRIOR:
        rs = G.ruleset_for("llm")
        rules = rs.flat_rules() if rs.groups else rs.baseline
        _PRIOR[key] = G.T(np.stack([r.belief for r in rules]))
    return _PRIOR[key]


def masks_from_order(order, kind):
    """order (B,L) 规则索引（按重要性降序）-> mask (B,K,L)。"""
    B, L = order.shape
    rank = torch.empty_like(order)
    ar = torch.arange(L, device=G.DEV, dtype=order.dtype).expand(B, L)
    rank.scatter_(1, order, ar)                     # rank[b,l] = 该规则的名次
    k_cut = torch.as_tensor(KS, dtype=G.DT, device=G.DEV) * L     # (K,)
    if kind == "deletion":
        keep = rank.unsqueeze(1) >= k_cut.view(1, -1, 1)          # 删掉前 k 比例
    else:
        keep = rank.unsqueeze(1) < k_cut.view(1, -1, 1)           # 只保留前 k 比例
    return keep.to(G.DT)


def auc_curve(probs_k):
    """probs_k (B,K) -> trapezoid over KS, (B,)。"""
    x = torch.as_tensor(KS, dtype=G.DT, device=G.DEV)
    return torch.trapz(probs_k, x, dim=1)


def run_unit(u, cfg_name, gen):
    B = u.alpha.shape[0]
    pred = u.probs.argmax(1)
    base = u.probs.gather(1, pred.unsqueeze(1)).squeeze(1)          # (B,)
    rows = []
    for kind in ORDERINGS:
        sc = score_matrix(u, kind, gen)
        order = torch.argsort(sc, dim=1, descending=True)
        rec = dict(config=cfg_name, seed=u.seed, fold=u.fold, ordering=kind)
        for mode in ("deletion", "insertion"):
            aucs = []
            for s in range(0, B, CHUNK):
                e = min(B, s + CHUNK)
                mask = masks_from_order(order[s:e], mode)           # (b,K,L)
                pk = u.fuse_mask(mask, alpha=u.alpha[s:e])          # (b,K,3)
                pt = pk.gather(2, pred[s:e].view(-1, 1, 1).expand(-1, pk.shape[1], 1)).squeeze(2)
                aucs.append(auc_curve(pt))
            rec["deletion_auc" if mode == "deletion" else "insertion_auc"] = \
                torch.cat(aucs).mean().item()
        rec["base_prob_mean"] = base.mean().item()
        rows.append(rec)
        G.sync()
    # 退化检查
    dev = (u.beta - prior_beta(u)).abs().max().item()
    return rows, dev


def main():
    df, X, y = G.load_data()
    gen = torch.Generator(device=G.DEV)
    gen.manual_seed(20261022)
    all_rows, degen = [], {}
    t_start = __import__("time").perf_counter()

    for arch in ("flat", "ibrnet"):
        for seed in range(5):
            for fold in range(5):
                tag = "%s_llm_none_group_kfold_s%d_f%d" % (arch, seed, fold)
                p_ = os.path.join(G.ROOT, "results/E1", tag, "predictions.npz")
                rs = G.ruleset_for("llm")
                refs = G.build_refs(X, np.load(p_)["train_idx"])
                u = G.Unit(p_, rs, refs)
                rows, dev = run_unit(u, "%s_llm" % arch, gen)
                all_rows += rows
                degen["%s_llm" % arch] = dev
                print("%-40s B=%5d  del(alpha)=%.4f  del(rand)=%.4f  ins(alpha)=%.4f  |β-β0|max=%.2e" % (
                    tag, u.alpha.shape[0],
                    rows[0]["deletion_auc"], rows[1]["deletion_auc"], rows[0]["insertion_auc"], dev))

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["config", "seed", "fold", "ordering",
                                          "deletion_auc", "insertion_auc", "base_prob_mean"])
        w.writeheader()
        w.writerows(all_rows)
    print("\nsaved", CSV, len(all_rows), "rows")
    print("退化排序 |β−β_prior| 最大值：", degen)

    # 聚合 + 配对检验（同 seed、同 fold）
    import pandas as pd
    d = pd.DataFrame(all_rows)
    agg = d.groupby(["config", "ordering"]).agg(
        del_mean=("deletion_auc", "mean"), del_sd=("deletion_auc", "std"),
        ins_mean=("insertion_auc", "mean"), ins_sd=("insertion_auc", "std"), n=("deletion_auc", "size"))
    print("\n=== 聚合（25 单元）===")
    print(agg.round(4).to_string())
    for cfg in d.config.unique():
        sub = d[d.config == cfg].pivot_table(index=["seed", "fold"], columns="ordering",
                                            values="deletion_auc")
        for other in ("random", "belief_strength"):
            t, p = stats.ttest_rel(sub["alpha"], sub[other])
            print("%-12s deletion: alpha %.4f vs %-15s %.4f  Δ=%+.4f  p=%.3g" % (
                cfg, sub["alpha"].mean(), other, sub[other].mean(),
                (sub["alpha"] - sub[other]).mean(), p))
        subi = d[d.config == cfg].pivot_table(index=["seed", "fold"], columns="ordering",
                                             values="insertion_auc")
        t, p = stats.ttest_rel(subi["alpha"], subi["random"])
        print("%-12s insertion: alpha %.4f vs random %.4f  Δ=%+.4f  p=%.3g" % (
            cfg, subi["alpha"].mean(), subi["random"].mean(),
            (subi["alpha"] - subi["random"]).mean(), p))
    print("\n阶段一耗时 %.1f s" % (__import__("time").perf_counter() - t_start))


if __name__ == "__main__":
    main()
