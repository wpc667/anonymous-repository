# -*- coding: utf-8 -*-
"""p2_interp_p8.py — 阶段八：可解释性-性能 Pareto（7 配置 × AUC / Deletion AUC / 噪声 τ）。"""
import csv, os, time
import numpy as np, torch
from sklearn.metrics import roc_auc_score
import p2_interp_gpu as G
from p2_interp_p1 import masks_from_order, auc_curve
from p2_interp_p2 import tau_mean

OUT = os.path.join(G.ROOT, "results")
CHUNK = 2000
CONFIGS = [("flat_llm", "flat", "llm", "E1"), ("flat_random", "flat", "random", "E1"),
           ("flat_uniform", "flat", "uniform", "E1"), ("flat_expert", "flat", "expert", "E1"),
           ("ibrnet_llm", "ibrnet", "llm", "E1"), ("ibrnet_random", "ibrnet", "random", "E1")]
KS = np.linspace(0, 1, 11)


def del_auc_alpha(u, ordering="alpha"):
    pred = u.probs.argmax(1)
    if ordering == "alpha":
        order = torch.argsort(u.alpha, dim=1, descending=True)
    else:
        gen = torch.Generator(device=G.DEV); gen.manual_seed(11)
        order = torch.argsort(torch.rand(u.alpha.shape, generator=gen, device=G.DEV, dtype=G.DT), dim=1, descending=True)
    outs = []
    for s in range(0, u.alpha.shape[0], CHUNK):
        e = min(u.alpha.shape[0], s + CHUNK)
        mask = masks_from_order(order[s:e], "deletion")
        pk = u.fuse_mask(mask, alpha=u.alpha[s:e])
        pt = pk.gather(2, pred[s:e].view(-1, 1, 1).expand(-1, pk.shape[1], 1)).squeeze(2)
        outs.append(auc_curve(pt))
    return torch.cat(outs).mean().item()


def main():
    t0 = time.perf_counter()
    df, X, y = G.load_data()
    sd = X.std(0)
    rows = []
    for name, arch, src, base in CONFIGS:
        rs = G.ruleset_for(src, seed=42)
        for seed in range(5):
            for fold in range(5):
                tag = "%s_%s_none_group_kfold_s%d_f%d" % (arch, src, seed, fold)
                p_ = os.path.join(G.ROOT, "results", base, tag, "predictions.npz")
                if not os.path.exists(p_):
                    continue
                d = np.load(p_)
                refs = G.build_refs(X, d["train_idx"])
                u = G.Unit(p_, rs, refs)
                auc = roc_auc_score(d["labels"], d["probs"], multi_class="ovr", average="macro")
                dauc = del_auc_alpha(u, "alpha")
                dauc_r = del_auc_alpha(u, "random")
                # 噪声 τ（1%）
                te = u.test_idx
                Xte = G.T(X[te])
                _, a0 = u.forward(Xte)
                gen = torch.Generator(device=G.DEV); gen.manual_seed(7)
                Xn = Xte + 0.01 * G.T(sd) * torch.randn(Xte.shape, generator=gen, device=G.DEV, dtype=G.DT)
                _, a1 = u.forward(Xn)
                tau = tau_mean(a0, a1).mean().item()
                rows.append(dict(config=name, seed=seed, fold=fold, auc=auc,
                                 deletion_auc=dauc, deletion_auc_random=dauc_r,
                                 faith_gap=dauc_r - dauc, tau_noise1=tau,
                                 n=int(len(d["labels"]))))
        print("%-14s done" % name)

    # 校准配置（E3，10 run；α 不变，τ 与 flat_llm 相同）
    import json, glob
    for mp in sorted(glob.glob(os.path.join(G.ROOT, "results/E3/*/metrics.json"))):
        d = json.load(open(mp))
        npz = np.load(os.path.join(os.path.dirname(mp), "predictions.npz"))
        rows.append(dict(config="flat_llm_calibrated", seed=int(d["config"]["seed"]),
                         fold=int(d["config"]["fold"]), auc=float(d["calibrated"]["belief_weighted"]["auc"]),
                         deletion_auc=float("nan"), deletion_auc_random=float("nan"),
                         faith_gap=float("nan"), tau_noise1=float("nan"),
                         n=int(len(npz["labels"]))))

    with open(os.path.join(OUT, "v6_pareto.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    g = d.groupby("config").agg(auc=("auc", "mean"), del_alpha=("deletion_auc", "mean"),
                                del_rand=("deletion_auc_random", "mean"),
                                gap=("faith_gap", "mean"), tau=("tau_noise1", "mean"),
                                n=("auc", "size"))
    print(g.round(4).to_string())
    print("%.1fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
