# -*- coding: utf-8 -*-
"""p2_interp_p4.py — 阶段四：反事实解释（GPU 向量化）+ MLP 黑箱对照。

两种候选网格（都在 GPU 上一次前向）：
  pct : 每特征 ±5%…±50% 的标准化改动（任务书指定口径）
  ref : 每特征取三个参考状态 P10/P50/P90 及其 ±5% 邻域（**规则模型的自然反事实**：
        BRB 的决策只在跨越隶属度拐点时才改变，连续小幅扰动在同一隶属单元内不产生任何效果）
距离统一用 |Δ|/sd（标准化 L1）。抽样按真实类别分层（各类约 1/3），避免"全零不活跃学生"主导样本。
"""
import csv
import os
import time

import numpy as np
import torch
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_counterfactual.csv")
STEPS = np.array([0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50])
N_SAMPLES = 200


def stratified_pick(u, n=N_SAMPLES):
    pred = u.probs.argmax(1)
    conf = u.probs.gather(1, pred.unsqueeze(1)).squeeze(1)
    ok = (pred == u.labels) & (conf > 0.6)
    picks = []
    per = n // 3
    for c in (0, 1, 2):
        idx = torch.nonzero(ok & (pred == c)).squeeze(1)
        idx = idx[torch.argsort(conf[idx], descending=True)]
        picks.append(idx[:per])
    rest = torch.nonzero(ok).squeeze(1)
    used = torch.cat(picks)
    extra = rest[~torch.isin(rest, used)][:max(0, n - used.numel())]
    sel = torch.cat(picks + [extra])
    return sel, conf


def candidates_pct(X0, sd_t):
    n, d = X0.shape
    dirs = torch.cat([torch.as_tensor(STEPS), -torch.as_tensor(STEPS)]).to(X0.device)
    K = dirs.numel()
    deltas = dirs.view(1, -1) * sd_t.view(-1, 1)                    # (d,K)
    eye = torch.eye(d, device=X0.device, dtype=X0.dtype)
    Xc = X0.view(n, 1, 1, d) + deltas.view(1, d, K, 1) * eye.view(1, d, 1, d)
    dist = torch.as_tensor(np.abs(STEPS), device=X0.device).view(1, 1, -1) \
        .expand(n, d, K // 2).repeat(1, 1, 2)
    return Xc.reshape(n * d * K, d), dist.reshape(n, d, K), d, K


def candidates_ref(X0, refs_t, sd_t):
    """值网格 = 三个参考状态 × {1, 1±5%}，距离按 sd 归一。"""
    n, d = X0.shape
    vals = []
    for i in range(3):
        r = refs_t[:, i]                                            # (d,)
        vals += [r, r * 1.05, r * 0.95]
    V = torch.stack(vals, 1)                                        # (d,9)
    K = V.shape[1]
    eye = torch.eye(d, device=X0.device, dtype=X0.dtype)
    Xc = X0.view(n, 1, 1, d) + (V.view(1, d, K, 1) - X0.view(n, 1, 1, d)) * eye.view(1, d, 1, d)
    dist = ((V.view(1, d, K) - X0.view(n, d, 1)) / sd_t.view(1, d, 1)).abs()
    return Xc.reshape(n * d * K, d), dist, d, K


def search(fwd, X0, base_pred, Xc, dist, d, K, chunk=200000):
    n = X0.shape[0]
    P = torch.cat([fwd(Xc[s:s + chunk]) for s in range(0, Xc.shape[0], chunk)], 0)
    P = P.reshape(n, d, K, -1)
    flip = P.argmax(-1) != base_pred.view(n, 1, 1)
    big = torch.full_like(dist, 1e9)
    dd = torch.where(flip, dist, big).reshape(n, -1)
    best, arg = dd.min(1)
    feat = arg // K
    flip_cls = P.reshape(n, -1, P.shape[-1]).gather(
        1, arg.view(n, 1, 1).expand(n, 1, P.shape[-1])).squeeze(1).argmax(1)
    found = best < 1e8
    return best, feat, flip_cls, found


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
    base_pred = u.probs.argmax(1)[sel]
    sd_t = G.T(X.std(0))
    refs_t = G.T(np.stack([refs[f] for f in G.p2_data.FEATURES]))

    tr, te = d["train_idx"], d["test_idx"]
    sc = StandardScaler().fit(X[tr])
    mlp = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500, early_stopping=True,
                        random_state=0)
    mlp.fit(sc.transform(X[tr]), y[tr])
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

    mlp_base = mlp_fwd(X0).argmax(1)
    agree = (mlp_base == base_pred)
    print("抽样 %d（分层）；MLP 与 BRB 同判 %d；MLP test acc %.4f" % (
        len(sel), int(agree.sum()), float((mlp.predict(sc.transform(X[te])) == y[te]).mean())))

    rows = []
    grids = {
        "pct": lambda: candidates_pct(X0, sd_t),
        "ref": lambda: candidates_ref(X0, refs_t, sd_t),
    }
    for gname, mk in grids.items():
        Xc, dist, dd_, K = mk()
        for name, fwd, base in (("low_rank_BRB", u.forward and (lambda Xb: u.forward(Xb)[0]), base_pred),
                                ("MLP", mlp_fwd, mlp_base)):
            best, feat, flipc, found = search(fwd, X0, base, Xc, dist, dd_, K)
            nf = int(found.sum())
            print("%-4s %-13s found %3d/%d  mean dist %.3f" % (
                gname, name, nf, len(found), best[found].mean().item() if nf else float("nan")))
            for i in range(len(best)):
                rows.append(dict(model=name, grid=gname, sample_rank=i,
                                 found=bool(found[i]),
                                 dist=best[i].item() if found[i] else np.nan,
                                 feature=G.p2_data.FEATURES[int(feat[i])] if found[i] else "",
                                 base_class=int(base[i]), flip_class=int(flipc[i]) if found[i] else -1,
                                 base_conf=float(conf[sel][i])))
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    import pandas as pd
    from scipy import stats
    dd = pd.DataFrame(rows)
    for gname in ("pct", "ref"):
        piv = dd[dd.grid == gname].pivot(index="sample_rank", columns="model", values="dist").dropna()
        if len(piv):
            t, p = stats.ttest_rel(piv["low_rank_BRB"], piv["MLP"])
            print("%s 配对 n=%d：BRB %.3f vs MLP %.3f  Δ=%+.3f  p=%.3g" % (
                gname, len(piv), piv["low_rank_BRB"].mean(), piv["MLP"].mean(),
                (piv["low_rank_BRB"] - piv["MLP"]).mean(), p))
    print("BRB(ref) 最短改动特征：")
    print(dd[(dd.model == "low_rank_BRB") & (dd.grid == "ref")].feature.value_counts().head(6).to_string())
    print("\nsaved", CSV, "| %.1fs" % (time.perf_counter() - t0))


if __name__ == "__main__":
    main()
