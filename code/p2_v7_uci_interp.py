# -*- coding: utf-8 -*-
"""p2_v7_uci_interp.py — 任务五：UCI 697 可解释性三件套（GPU）。
忠实度 / 稀疏性 / SHAP 一致性；与 OULAD 同口径（α 排序 vs 随机排序的删除曲线）。
"""
import csv, json, os
import numpy as np, torch
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
import shap
import p2_interp_gpu as G

ROOT = G.ROOT
OUT = os.path.join(ROOT, "results")
DATA = os.path.join(os.path.dirname(ROOT), "data", "uci697.csv")
FEATS = ["Curricular units 2nd sem (approved)", "Curricular units 2nd sem (grade)",
         "Curricular units 2nd sem (evaluations)"]
KS = np.linspace(0, 1, 11)


def load():
    import pandas as pd
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    X = df[FEATS].to_numpy(float)
    y = df["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2}).to_numpy()
    return X, y


def rules_llm():
    d = json.load(open(os.path.join(ROOT, "data", "uci697_rules_llm.json"), encoding="utf-8"))
    R = d["rules"]
    B = np.array([[r["belief"]["Dropout"], r["belief"]["Enrolled"], r["belief"]["Graduate"]] for r in R])
    H = np.array([r["ignorance"] for r in R])
    lev = np.array([[{"L": 0, "M": 1, "H": 2}[x] for x in r["levels"]] for r in R])
    return B, H, lev


def refs_from(tr):
    return np.array([[np.percentile(tr[:, j], q) for q in (10, 50, 90)] for j in range(tr.shape[1])])


def memb(X, refs):
    """X:(n,3) refs:(3,3) -> (n,9) 每属性三档隶属度（与 p2_uci697.membership 同式）。"""
    n = X.shape[0]
    out = []
    for j in range(3):
        a, b, c = refs[j]
        b = max(b, a + 1e-9); c = max(c, b + 1e-9)
        v = X[:, j]
        m0 = np.where(v <= a, 1.0, np.clip((b - v) / (b - a), 0, 1))
        m1 = np.clip(np.minimum((v - a) / (b - a), (c - v) / (c - b)), 0, 1)
        m2 = np.where(v <= b, 0.0, np.clip((v - b) / (c - b), 0, 1))
        s = (m0 + m1 + m2)[:, None]
        out.append(np.stack([m0, m1, m2], 1) / np.where(s > 0, s, 1.0))
    return np.concatenate(out, 1)                       # (n,9)


def alpha_from(mu, lev):
    """w 未归一化（27 条，等于各档隶属度乘积）。"""
    T = G.T(mu)
    levT = G.T(lev).long()
    cols = torch.arange(3, device=G.DEV).unsqueeze(0) * 3 + levT      # (27,3)
    logm = torch.log(T.clamp(min=1e-300))
    a = torch.ones(T.shape[0], lev.shape[0], dtype=G.DT, device=G.DEV)
    for i in range(3):
        oh = (cols[:, i].unsqueeze(1) == torch.arange(9, device=G.DEV, dtype=G.DT).unsqueeze(0)).to(G.DT)
        a = a * (logm @ oh.t()).exp()
    return a


def er_torch(w, B, H):
    """p2_uci697.er_scores 的 torch 版（w 未归一化，内部归一化）。"""
    s = w.sum(1, keepdim=True)
    w = torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.full_like(w, 1.0 / w.shape[1]))
    m_n = w.unsqueeze(2) * B.unsqueeze(0)
    m_H = (1.0 - w) + w * H.unsqueeze(0)
    pnH = (m_n + m_H.unsqueeze(2)).prod(1)
    pH = m_H.prod(1)
    den = pnH.sum(1) - 2.0 * pH                       # ER 的分母（= Σ m_n + 2·m_H 的正则项）
    ok = den > 1e-9
    K = torch.where(ok, 1.0 / den.clamp(min=1e-9), torch.zeros_like(den))
    m_n2 = K.unsqueeze(1) * (pnH - pH.unsqueeze(1))
    m_H2 = (K * pH).clamp(max=1.0 - 1e-9)
    beta = m_n2 / (1.0 - m_H2.unsqueeze(1)).clamp(min=1e-9)
    beta = beta.clamp(min=0.0)
    beta = beta / beta.sum(1, keepdim=True).clamp(min=1e-12)
    uni = torch.full_like(beta, 1.0 / 3.0)
    return torch.where(ok.unsqueeze(1), beta, uni)


def masks(score, kind, KSx, active):
    """删除/插入按**活跃规则集**计比例（UCI 每样本仅约 4/27 条非零；
    若按全部 27 条计比例，k=0.1 时几乎必然把全部活跃规则删光，曲线退化为常数）。"""
    order = torch.argsort(score, dim=1, descending=True)
    B_, L = order.shape
    rank = torch.empty_like(order)
    rank.scatter_(1, order, torch.arange(L, device=G.DEV).expand(B_, L))
    n_act = active.sum(1, keepdim=True).clamp(min=1.0).to(G.DT)          # (B,1)
    kk = torch.as_tensor(KSx, device=G.DEV, dtype=G.DT).view(1, -1)      # (1,K)
    m = (kk * n_act).round()                                             # (B,K)
    if kind == "deletion":
        keep = ~(active.unsqueeze(1) & (rank.unsqueeze(1).to(G.DT) < m.unsqueeze(2)))
    else:
        keep = active.unsqueeze(1) & (rank.unsqueeze(1).to(G.DT) < m.unsqueeze(2))
    return keep.to(G.DT)


def curve_auc(w, B, H, pred, KSx, kind, score=None):
    m = masks(w if score is None else score, kind, KSx, w > 1e-9)
    b, k, L = m.shape
    out = []
    for i in range(0, b, 400):
        wm = (w[i:i + 400].unsqueeze(1) * m[i:i + 400]).reshape(-1, L)
        pr = er_torch(wm, B, H).reshape(wm.shape[0] // k, k, 3)
        pt = pr.gather(2, pred[i:i + 400].view(-1, 1, 1).expand(-1, k, 1)).squeeze(2)
        out.append(pt)
    pt = torch.cat(out)
    x = torch.as_tensor(KSx, device=G.DEV, dtype=G.DT)
    full = torch.trapz(pt, x, dim=1)
    # UCI 每样本仅 ~4/27 条规则有非零 α，删除到 50% 时已把全部活跃规则删光、曲线饱和；
    # 因此额外报 k≤0.3 的截断 AUC（信息量集中在前段）
    n30 = int(np.searchsorted(KSx, 0.3 + 1e-9))
    part = torch.trapz(pt[:, :n30 + 1], x[:n30 + 1], dim=1) / x[n30]
    return full, part


def main():
    X, y = load()
    Bn, Hn, lev = rules_llm()
    B, H = G.T(Bn), G.T(Hn)
    rows_f, rows_s = [], []
    store = {}
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            refs = refs_from(X[tr])
            mu = memb(X[te], refs)
            a = alpha_from(mu, lev)
            beta = er_torch(a, B, H)
            pred = beta.argmax(1)
            gen = torch.Generator(device=G.DEV); gen.manual_seed(1000 + seed * 10 + fold)
            rnd = torch.rand(a.shape, generator=gen, device=G.DEV, dtype=G.DT)
            for name, sc in (("alpha", a), ("random", rnd)):
                dfull, dpart = curve_auc(a, B, H, pred, KS, "deletion", score=sc)
                ifull, ipart = curve_auc(a, B, H, pred, KS, "insertion", score=sc)
                rows_f.append(dict(prior="llm", seed=seed, fold=fold, ordering=name,
                                   deletion_auc=dfull.mean().item(),
                                   deletion_auc_03=dpart.mean().item(),
                                   insertion_auc=ifull.mean().item(),
                                   insertion_auc_03=ipart.mean().item(),
                                   n_test=int(len(te))))
            w = a / a.sum(1, keepdim=True).clamp(min=1e-12)
            act = w > 0.01
            n_act = act.sum(1).float()
            mean_w = w.mean(0)
            top = torch.argsort(mean_w, descending=True)[:5]
            rows_s.append(dict(prior="llm", seed=seed, fold=fold, n_rules=27,
                               mean_active=n_act.mean().item(),
                               median_active=n_act.median().item(),
                               p90_active=torch.quantile(n_act, 0.9).item(),
                               coverage_top5=act[:, top].any(1).float().mean().item(),
                               n_never=int((act.sum(0) == 0).sum().item()),
                               frac_never=float((act.sum(0) == 0).sum().item()) / 27))
            if seed == 0 and fold == 0:
                store = dict(mu=mu, a=a, w=w, B=B, H=H, pred=pred, X=X[te], y=y[te], tr=tr)
        print("seed %d done" % seed)

    with open(os.path.join(OUT, "v7_uci697_faithfulness.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_f[0].keys())); w.writeheader(); w.writerows(rows_f)
    with open(os.path.join(OUT, "v7_uci697_sparsity.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows_s[0].keys())); w.writeheader(); w.writerows(rows_s)

    import pandas as pd
    d = pd.DataFrame(rows_f)
    piv = d.pivot_table(index=["seed", "fold"], columns="ordering", values="deletion_auc")
    ins = d.pivot_table(index=["seed", "fold"], columns="ordering", values="insertion_auc")
    from scipy import stats
    t, p = stats.ttest_rel(piv["alpha"], piv["random"])
    print("\nDeletion AUC: alpha %.4f vs random %.4f  Δ=%+.4f  p=%.3g" % (
        piv.alpha.mean(), piv.random.mean(), (piv.alpha - piv.random).mean(), p))
    piv3 = d.pivot_table(index=["seed", "fold"], columns="ordering", values="deletion_auc_03")
    t3, p3 = stats.ttest_rel(piv3["alpha"], piv3["random"])
    print("Deletion AUC(k<=0.3): alpha %.4f vs random %.4f  Δ=%+.4f  p=%.3g" % (
        piv3.alpha.mean(), piv3.random.mean(), (piv3.alpha - piv3.random).mean(), p3))
    t2, p2 = stats.ttest_rel(ins["alpha"], ins["random"])
    print("Insertion AUC: alpha %.4f vs random %.4f  Δ=%+.4f  p=%.3g" % (
        ins.alpha.mean(), ins.random.mean(), (ins.alpha - ins.random).mean(), p2))
    s = pd.DataFrame(rows_s)
    print("稀疏：mean_active %.2f/27, median %.1f, p90 %.1f, top5 覆盖 %.3f, 死规则 %.2f (%.1f%%)" % (
        s.mean_active.mean(), s.median_active.mean(), s.p90_active.mean(),
        s.coverage_top5.mean(), s.n_never.mean(), 100 * s.frac_never.mean()))

    # SHAP（3 特征，GPU 批量）
    Xte, Xtr = store["X"], X[store["tr"]]
    rng = np.random.RandomState(0)
    bg = Xtr[rng.choice(len(Xtr), 100, replace=False)]

    def f(Xn):
        mu_ = memb(np.asarray(Xn, float), refs_from(Xtr))
        a_ = alpha_from(mu_, lev)
        return er_torch(a_, B, H).cpu().numpy()

    idx = rng.choice(len(Xte), 400, replace=False)
    sv = shap.KernelExplainer(f, bg).shap_values(Xte[idx], nsamples=2 * 3 + 64, l1_reg=0)
    sv = np.stack([np.asarray(x) for x in sv], 0) if isinstance(sv, list) else np.asarray(sv)
    if sv.ndim == 3:
        imp_shap = np.abs(sv).mean(0).mean(0) if sv.shape[0] == 3 else np.abs(sv).mean(2).mean(0)
    else:
        imp_shap = np.abs(sv).mean(0)
    imp_shap = np.asarray(imp_shap).ravel()

    # 规则侧特征重要性：imp[f] = mean_k α_k · |μ_{f,level_k} − 1/3| · ‖β_k − 1/3‖₁
    # （UCI 每条规则都含全部 3 属性，若按 OULAD 的等分口径会退化为常数，故用属性隶属度偏离度加权）
    mu_all = store["mu"]                                     # (n,9) numpy
    w_all = store["w"]                                       # (n,27)
    dev = (store["B"] - 1.0 / 3.0).abs().sum(1)              # (27,)
    imp_rule = np.zeros(3)
    mu_t = G.T(mu_all)
    for j in range(3):
        col = lev[:, j]                                      # (27,) 该属性档位
        idx = torch.as_tensor(j * 3, device=G.DEV) + torch.as_tensor(col, device=G.DEV)
        mj = mu_t[:, idx]                                    # (n,27)
        imp_rule[j] = float((w_all * (mj - 1.0 / 3.0).abs() * dev.unsqueeze(0)).mean().item())
    rho, prho = stats.spearmanr(imp_shap, imp_rule)
    tau, ptau = stats.kendalltau(imp_shap, imp_rule)
    with open(os.path.join(OUT, "v7_uci697_shap.csv"), "w", newline="") as fh:
        wcsv = csv.writer(fh)
        wcsv.writerow(["feature", "shap_importance", "rule_importance", "rank_shap", "rank_rule"])
        o1 = np.argsort(-imp_shap); r1 = np.empty(3, int); r1[o1] = np.arange(1, 4)
        o2 = np.argsort(-imp_rule); r2 = np.empty(3, int); r2[o2] = np.arange(1, 4)
        for i, fname in enumerate(FEATS):
            wcsv.writerow([fname, imp_shap[i], imp_rule[i], int(r1[i]), int(r2[i])])
        wcsv.writerow(["SPEARMAN_RHO", rho, "", "", ""])
        wcsv.writerow(["KENDALL_TAU", tau, "", "", ""])
    print("SHAP ρ=%.3f (p=%.3g) τ=%.3f" % (rho, prho, tau))
    print("shap", np.round(imp_shap, 4), "rule", np.round(imp_rule, 4))


if __name__ == "__main__":
    main()
