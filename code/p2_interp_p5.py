# -*- coding: utf-8 -*-
"""p2_interp_p5.py — 阶段五：SHAP 一致性（KernelExplainer 底层包装成 GPU 批量前向）。

特征级 SHAP（12 维，三类取平均 |SHAP|） vs 规则推导的特征重要性
（imp[f] = 该特征所属规则的 α·‖β−1/3‖₁ 之和，按样本平均）。
两种 12 维重要性向量的 Spearman ρ 与 Kendall τ。
"""
import csv, os, time
import numpy as np, torch
import shap
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
N_BG, N_TEST = 100, 500


def main():
    t0 = time.perf_counter()
    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_); rs = G.ruleset_for("llm"); refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs); te = u.test_idx

    rng = np.random.RandomState(0)
    bg_idx = rng.choice(d["train_idx"], N_BG, replace=False)
    ex_idx = rng.choice(te, N_TEST, replace=False)
    Xbg, Xex = X[bg_idx], X[ex_idx]

    def f(Xn):
        with torch.no_grad():
            out = []
            for s in range(0, len(Xn), 4096):
                p = u.forward(G.T(Xn[s:s + 4096]))[0]
                out.append(p.cpu().numpy())
        return np.concatenate(out, 0)

    print("GPU 前向自检：max|f(X)-probs| = %.2e" % np.abs(f(Xex) - u.probs[
        G.T(np.searchsorted(te, ex_idx)).long()].cpu().numpy()).max())

    expl = shap.KernelExplainer(f, Xbg)
    t1 = time.perf_counter()
    sv = expl.shap_values(Xex, nsamples=2 * X.shape[1] + 256, l1_reg=0)
    print("SHAP 完成：%d 样本 × %d 特征，用时 %.1fs" % (len(tex := Xex), X.shape[1], time.perf_counter() - t1))
    sv = np.stack([np.asarray(s) for s in sv], 0) if isinstance(sv, list) else np.asarray(sv)
    # sv: (classes, n, d) 或 (n, d, classes)
    if sv.shape[0] == 3:
        imp_shap = np.abs(sv).mean(0).mean(0)
    elif sv.ndim == 3:
        imp_shap = np.abs(sv).mean(2).mean(0)
    else:
        imp_shap = np.abs(sv).mean(0)
    imp_shap = np.asarray(imp_shap).ravel()

    # 规则推导的特征重要性
    rules = rs.flat_rules()
    feat_of_rule = []
    for r in rules:
        fs = [G.p2_data.FEATURES.index(f) for f in r.antecedent.keys()]
        feat_of_rule.append(fs)
    dev = (u.beta - 1.0 / 3.0).abs().sum(1)                     # (L,) 信念信息量
    contrib = u.alpha * dev.unsqueeze(0)                         # (B,L)
    imp_rule = np.zeros(X.shape[1])
    for k, fs in enumerate(feat_of_rule):
        for f in fs:
            imp_rule[f] += contrib[:, k].mean().item() / len(fs)

    from scipy import stats
    rho, p_rho = stats.spearmanr(imp_shap, imp_rule)
    tau, p_tau = stats.kendalltau(imp_shap, imp_rule)
    print("Spearman ρ = %.3f (p=%.3g) | Kendall τ = %.3f (p=%.3g)" % (rho, p_rho, tau, p_tau))

    with open(os.path.join(OUT, "v6_shap_agreement.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["feature", "shap_importance", "rule_importance", "rank_shap", "rank_rule"])
        o1 = np.argsort(-imp_shap); o2 = np.argsort(-imp_rule)
        r1 = np.empty_like(o1); r1[o1] = np.arange(1, len(o1) + 1)
        r2 = np.empty_like(o2); r2[o2] = np.arange(1, len(o2) + 1)
        for i, f in enumerate(G.p2_data.FEATURES):
            w.writerow([f, imp_shap[i], imp_rule[i], int(r1[i]), int(r2[i])])
        w.writerow(["SPEARMAN_RHO", rho, "", "", ""])
        w.writerow(["KENDALL_TAU", tau, "", "", ""])
        w.writerow(["N_BACKGROUND", N_BG, "", "", ""])
        w.writerow(["N_EXPLAINED", N_TEST, "", "", ""])
    print("saved v6_shap_agreement.csv | 总耗时 %.1fs" % (time.perf_counter() - t0))
    for i in np.argsort(-imp_shap):
        print("  %-18s shap %.4f (rank %d) | rule %.4f (rank %d)" % (
            G.p2_data.FEATURES[i], imp_shap[i], r1[i], imp_rule[i], r2[i]))


if __name__ == "__main__":
    main()
