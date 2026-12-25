# -*- coding: utf-8 -*-
"""p2_v7_t3b_ksweep.py — 反事实的"改动属性数"扫描：k=2..12（agent 策略：最差 k 个抬到 P50/P90）。
目的：验证 §6.6 的"分布式证据"论断——翻转所需的属性数是否远大于 2–4。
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
    d = np.load(p_); rs = G.ruleset_for("llm"); refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs)
    sel, _ = stratified_pick(u, n=200); sel = sel[:N]
    X0 = G.T(X[u.test_idx][sel.cpu().numpy()]); base = u.probs.argmax(1)[sel]
    tr = d["train_idx"]; sd = X.std(0); mean = X.mean(0)
    p50 = np.percentile(X[tr], 50, 0); p90 = np.percentile(X[tr], 90, 0)
    z = (X[u.test_idx][sel.cpu().numpy()] - mean) / sd
    order = np.argsort(z, 1)                       # 最差在前
    rows = []
    for k in range(2, 13):
        for tgt, name in ((p50, "P50"), (p90, "P90")):
            Xc = X0.clone().cpu().numpy().astype(float)
            for i in range(N):
                f = order[i, :k]
                Xc[i, f] = np.maximum(Xc[i, f], tgt[f])
            Xc = G.T(Xc)
            pr = u.forward(Xc)[0]
            flip = (pr.argmax(1) != base)
            dist = ((Xc - X0).abs() / G.T(sd).view(1, -1)).sum(1)
            rows.append(dict(k=k, target=name, validity=float(flip.float().mean().item()),
                             dist=float(dist.mean().item()), n=N))
            print("k=%2d %s  validity %.2f  dist %.2f" % (k, name, flip.float().mean().item(), dist.mean().item()))
    with open(os.path.join(OUT, "v7_counterfactual_ksweep.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["k", "target", "validity", "dist", "n"])
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
