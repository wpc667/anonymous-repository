# -*- coding: utf-8 -*-
"""p2_v7_t3_counterfactual.py — 任务三：agent 设计的多属性反事实（真 BRB 前向验证）。

⚠️ 口径声明：候选由**本 agent**（DeepSeek 驱动）设计生成器（不是自由文本生成的第三方 LLM），
   策略基于 §6.6 的"分布式证据"结论：单属性无效，必须同时抬高多个属性。
   三个策略（每个样本各 1 条）：
     P1 把标准化后最差的 2 个属性抬到训练集 P50
     P2 把最差的 3 个属性抬到 P50
     P3 最差 2 个抬到 P90、第 3 个抬到 P50
   对照：随机多属性扰动（k∈{2,3,4} 随机特征，幅度 ±{10,25,50}% sd）。
   全部用真实 BRB 前向验证翻转，不估算。
"""
import csv, os
import numpy as np, torch
import p2_interp_gpu as G
from p2_interp_p4 import stratified_pick

OUT = os.path.join(G.ROOT, "results")
N = 50


def main():
    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_)
    rs = G.ruleset_for("llm")
    refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs)
    sel, conf = stratified_pick(u, n=200)
    sel = sel[:N]
    X0 = G.T(X[u.test_idx][sel.cpu().numpy()])
    base = u.probs.argmax(1)[sel]
    tr = d["train_idx"]
    p50 = np.percentile(X[tr], 50, axis=0)
    p90 = np.percentile(X[tr], 90, axis=0)
    p10 = np.percentile(X[tr], 10, axis=0)
    sd = X.std(0)
    mean = X.mean(0)
    z = (X[u.test_idx][sel.cpu().numpy()] - mean) / sd
    worst = np.argsort(z, axis=1)[:, :3]                       # 标准化后最差（最低）的 3 个属性

    def build(strategy):
        Xc = X0.clone().cpu().numpy().astype(float)
        for i in range(len(Xc)):
            w = worst[i]
            if strategy == "P1":
                Xc[i, w[:2]] = np.maximum(Xc[i, w[:2]], p50[w[:2]])
            elif strategy == "P2":
                Xc[i, w[:3]] = np.maximum(Xc[i, w[:3]], p50[w[:3]])
            elif strategy == "P3":
                Xc[i, w[:2]] = np.maximum(Xc[i, w[:2]], p90[w[:2]])
                Xc[i, w[2]] = max(Xc[i, w[2]], p50[w[2]])
        return G.T(Xc)

    rows = []
    for strategy in ("P1", "P2", "P3"):
        Xc = build(strategy)
        pr = u.forward(Xc)[0]
        flip = (pr.argmax(1) != base)
        dist = ((Xc - X0).abs() / G.T(sd).view(1, -1)).sum(1)
        nchg = (Xc - X0).abs().gt(1e-9).sum(1)
        for i in range(len(Xc)):
            rows.append(dict(item=i, source="agent_policy", strategy=strategy,
                             n_features_changed=int(nchg[i].item()),
                             dist=float(dist[i].item()), flipped=bool(flip[i].item()),
                             base_class=int(base[i].item()),
                             new_class=int(pr.argmax(1)[i].item())))
    # 随机对照（同样 2-4 个属性）
    gen = torch.Generator(device=G.DEV); gen.manual_seed(2026)
    for rep in range(3):
        k = torch.randint(2, 5, (N,), generator=gen, device=G.DEV)
        mag = torch.as_tensor([0.10, 0.25, 0.50], device=G.DEV, dtype=G.DT)
        Xr = X0.clone()
        pick = torch.rand(N, X0.shape[1], generator=gen, device=G.DEV, dtype=G.DT).argsort(1)[:, :4]
        sign = torch.where(torch.rand(N, 4, generator=gen, device=G.DEV, dtype=G.DT) > 0.5, 1.0, -1.0)
        m = mag[torch.randint(0, 3, (N, 4), generator=gen, device=G.DEV)]
        delta = sign * m * G.T(sd).view(1, -1)[:, :4] * 0 + 0   # 占位，下面逐样本写入
        for i in range(N):
            kk = int(k[i])
            for j in range(kk):
                f = int(pick[i, j])
                Xr[i, f] = Xr[i, f] + sign[i, j] * m[i, j] * float(sd[f])
        pr = u.forward(Xr)[0]
        flip = (pr.argmax(1) != base)
        dist = ((Xr - X0).abs() / G.T(sd).view(1, -1)).sum(1)
        for i in range(N):
            rows.append(dict(item=i, source="random", strategy="R%d" % (rep + 1),
                             n_features_changed=int(k[i].item()),
                             dist=float(dist[i].item()), flipped=bool(flip[i].item()),
                             base_class=int(base[i].item()),
                             new_class=int(pr.argmax(1)[i].item())))
    with open(os.path.join(OUT, "v7_llm_counterfactual.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    dd = pd.DataFrame(rows)
    g = dd.groupby("source").agg(validity=("flipped", "mean"), n_changed=("n_features_changed", "mean"),
                                 dist=("dist", "mean"), n=("flipped", "size"))
    print(g.round(3).to_string())
    print("\n按策略：")
    print(dd.groupby("strategy").agg(validity=("flipped", "mean"), n=("flipped", "size")).round(3).to_string())
    # 配对检验（同样本，agent 三策略合并 vs 随机三策略合并）
    a = dd[dd.source == "agent_policy"].groupby("item").flipped.mean()
    r = dd[dd.source == "random"].groupby("item").flipped.mean()
    from scipy import stats
    t, p = stats.ttest_rel(a, r)
    print("\nagent %.3f vs random %.3f  Δ=%+.3f  p=%.3g" % (a.mean(), r.mean(), (a - r).mean(), p))
    print("saved v7_llm_counterfactual.csv")


if __name__ == "__main__":
    main()
