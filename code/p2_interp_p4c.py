# -*- coding: utf-8 -*-
"""p2_interp_p4c.py — 阶段四补测 2：全属性参考状态替换（ref_all）。
单属性/双属性在 BRB 上都不能翻转（0/200），全属性替换才能翻转 → 记录该口径的距离。
"""
import csv, os
import numpy as np, torch
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
import p2_interp_gpu as G
from p2_interp_p4 import stratified_pick

OUT = os.path.join(G.ROOT, "results"); CSV = os.path.join(OUT, "v6_counterfactual.csv")


def main():
    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_); rs = G.ruleset_for("llm"); refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs); sel, conf = stratified_pick(u)
    X0 = G.T(X[u.test_idx][sel.cpu().numpy()]); base = u.probs.argmax(1)[sel]
    sd_t = G.T(X.std(0)); rt = G.T(np.stack([refs[f] for f in G.p2_data.FEATURES]))

    tr, te = d["train_idx"], d["test_idx"]
    sc = StandardScaler().fit(X[tr])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                        random_state=0).fit(sc.transform(X[tr]), y[tr])
    Ws = [G.T(w) for w in mlp.coefs_]; Bs = [G.T(b) for b in mlp.intercepts_]
    mu_t, sd_sc = G.T(sc.mean_), G.T(sc.scale_)
    def mlp_fwd(Xb):
        h = (Xb - mu_t) / sd_sc
        for i, (W, b) in enumerate(zip(Ws, Bs)):
            h = h @ W + b
            if i < len(Ws) - 1: h = torch.relu(h)
        return torch.softmax(h, 1)

    n, dim = X0.shape
    rows = []
    for name, fwd, basep in (("low_rank_BRB", lambda Xb: u.forward(Xb)[0], base),
                             ("MLP", mlp_fwd, mlp_fwd(X0).argmax(1))):
        best = torch.full((n,), 1e9, device=G.DEV, dtype=G.DT)
        bestk = torch.zeros(n, dtype=torch.long, device=G.DEV)
        for k in range(3):                                  # P10 / P50 / P90 全替换
            Xp = rt[:, k].view(1, dim).expand(n, dim).clone()
            pr = fwd(Xp)
            dist = ((Xp - X0).abs() / sd_t.view(1, dim)).sum(1)
            fl = pr.argmax(1) != basep
            cand = torch.where(fl, dist, torch.full_like(dist, 1e9))
            upd = cand < best
            best = torch.where(upd, cand, best); bestk = torch.where(upd, torch.full_like(bestk, k), bestk)
        found = best < 1e8
        print("%-13s all-attribute found %3d/%d  mean dist %.3f" % (
            name, int(found.sum()), n, best[found].mean().item() if found.any() else float("nan")))
        for i in range(n):
            rows.append(dict(model=name, grid="ref_all", sample_rank=i, found=bool(found[i]),
                             dist=best[i].item() if found[i] else np.nan,
                             feature="all12:P%d0" % (int(bestk[i]) + 1) if found[i] else "",
                             base_class=int(basep[i]), flip_class=-1,
                             base_conf=float(conf[sel][i])))
    with open(CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["model", "grid", "sample_rank", "found", "dist",
                                          "feature", "base_class", "flip_class", "base_conf"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
