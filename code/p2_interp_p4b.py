# -*- coding: utf-8 -*-
"""p2_interp_p4b.py — 阶段四补测：双属性反事实（单属性在 BRB 上 0/200）。
候选：每对特征各取 3 个参考状态（3×3=9 组合），距离 = (|Δf|+|Δg|)/sd。
输出追加到 v6_counterfactual.csv（grid=ref_pair）。
"""
import csv
import itertools
import os
import time

import numpy as np
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import p2_interp_gpu as G
from p2_interp_p4 import stratified_pick

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_counterfactual.csv")


def main():
    t0 = time.perf_counter()
    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_)
    rs = G.ruleset_for("llm")
    refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs)
    sel, conf = stratified_pick(u)
    X0 = G.T(X[u.test_idx][sel.cpu().numpy()])
    base = u.probs.argmax(1)[sel]
    sd_t = G.T(X.std(0))
    refs_t = G.T(np.stack([refs[f] for f in G.p2_data.FEATURES]))
    n, dim = X0.shape

    tr, te = d["train_idx"], d["test_idx"]
    sc = StandardScaler().fit(X[tr])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                        random_state=0).fit(sc.transform(X[tr]), y[tr])
    Ws = [G.T(w) for w in mlp.coefs_]
    Bs = [G.T(b) for b in mlp.intercepts_]
    mu_t, sd_sc = G.T(sc.mean_), G.T(sc.scale_)

    def mlp_fwd(Xb):
        h = (Xb - mu_t) / sd_sc
        for i, (W, b) in enumerate(zip(Ws, Bs)):
            h = h @ W + b
            if i < len(Ws) - 1:
                h = torch.relu(h)
        return torch.softmax(h, 1)

    pairs = list(itertools.combinations(range(dim), 2))
    P2 = len(pairs)
    K = 9
    eye = torch.eye(dim, device=G.DEV, dtype=G.DT)
    rows = []
    mlp_base = mlp_fwd(X0).argmax(1)

    for name, fwd, basep in (("low_rank_BRB", lambda Xb: u.forward(Xb)[0], base),
                             ("MLP", mlp_fwd, mlp_base)):
        # 构造 (n, P2, 9, dim)
        Xc = X0.view(n, 1, 1, dim).expand(n, P2, K, dim).clone()
        dist = torch.zeros(n, P2, K, device=G.DEV, dtype=G.DT)
        for pi, (f, g) in enumerate(pairs):
            for k in range(K):
                vf = refs_t[f, k // 3]
                vg = refs_t[g, k % 3]
                Xc[:, pi, k, f] = vf
                Xc[:, pi, k, g] = vg
            df_ = ((refs_t[f].view(1, 3) - X0[:, f].view(n, 1)).abs() / sd_t[f])
            dg_ = ((refs_t[g].view(1, 3) - X0[:, g].view(n, 1)).abs() / sd_t[g])
            dist[:, pi, :] = df_.view(n, 3, 1).expand(n, 3, 3).reshape(n, 9) \
                + dg_.view(n, 1, 3).expand(n, 3, 3).reshape(n, 9)
        flat = Xc.reshape(n * P2 * K, dim)
        Pr = torch.cat([fwd(flat[s:s + 200000]) for s in range(0, flat.shape[0], 200000)], 0)
        fl = Pr.argmax(1).reshape(n, P2, K) != basep.view(n, 1, 1)
        dd = torch.where(fl, dist, torch.full_like(dist, 1e9)).reshape(n, -1)
        best, arg = dd.min(1)
        found = best < 1e8
        feat = (arg // K)
        print("%-13s pair found %3d/%d  mean dist %.3f" % (
            name, int(found.sum()), n, best[found].mean().item() if found.any() else float("nan")))
        for i in range(n):
            fi = int(feat[i])
            rows.append(dict(model=name, grid="ref_pair", sample_rank=i, found=bool(found[i]),
                             dist=best[i].item() if found[i] else np.nan,
                             feature=("%s+%s" % (G.p2_data.FEATURES[pairs[fi][0]],
                                                 G.p2_data.FEATURES[pairs[fi][1]])) if found[i] else "",
                             base_class=int(basep[i]),
                             flip_class=-1, base_conf=float(conf[sel][i])))
    # 追加写
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "grid", "sample_rank", "found", "dist",
                                          "feature", "base_class", "flip_class", "base_conf"])
        w.writerows(rows)
    import pandas as pd
    from scipy import stats
    dd = pd.DataFrame(rows)
    piv = dd.pivot(index="sample_rank", columns="model", values="dist").dropna()
    t, p = stats.ttest_rel(piv["low_rank_BRB"], piv["MLP"])
    print("ref_pair 配对 n=%d：BRB %.3f vs MLP %.3f  Δ=%+.3f  p=%.3g" % (
        len(piv), piv["low_rank_BRB"].mean(), piv["MLP"].mean(),
        (piv["low_rank_BRB"] - piv["MLP"]).mean(), p))
    print("BRB 双属性对分布：")
    print(dd[dd.model == "low_rank_BRB"].feature.value_counts().head(5).to_string())
    print("%.1fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
