# -*- coding: utf-8 -*-
"""p2_v10_uci_interp.py — UCI 697 补三个可解释性维度（GPU）。

1) 扰动稳定性：特征标准化后加 1%/5% 高斯噪声，规则排序的 Kendall τ-b
2) 反事实：100 个测试样本，单属性 ±50% sd，统计翻转率；对照同折 MLP
3) 校准影响：决策层校准（风险分数 + 双阈值，阈值与权重在训练折上按 macro-F1 拟合），
   统计决策翻转比例与规则排序 τ（校准不触碰 α，故 τ 恒为 1，属构造性）

复用 p2_v7_uci_interp 的数据装载与前向（er_torch 已做数值兜底）。
"""
import csv, json, os
import numpy as np, torch
from scipy import stats
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

import p2_interp_gpu as G
import p2_v7_uci_interp as U

ROOT = G.ROOT
OUT = os.path.join(ROOT, "results")
N_CF = 100
TARGETS = np.array([0.01, 0.05])


def kendall_pair(a, b):
    """两行 27 维 α 的排序一致性；全并列返回 nan。"""
    if np.allclose(a, a[0]) or np.allclose(b, b[0]):
        return np.nan
    t = stats.kendalltau(a, b, variant="b").statistic
    return float(t) if np.isfinite(t) else np.nan


def fit_calibration(probs, y, n_grid=9):
    """在训练折上学 (w1,w2,t_low,t_high)：s = w1·p1 + w2·p2，最大化 macro-F1。"""
    best = (-1, 1.0, 2.0, 0.4, 0.7)
    qs = np.linspace(0.2, 0.9, n_grid)
    for w1 in (0.5, 1.0, 1.5, 2.0):
        for w2 in (1.0, 1.5, 2.0, 2.5):
            s = w1 * probs[:, 1] + w2 * probs[:, 2]
            for t_lo in np.quantile(s, qs):
                for t_hi in np.quantile(s, np.clip(qs + 0.15, 0, 0.99)):
                    if t_hi <= t_lo:
                        continue
                    dec = np.where(s >= t_hi, 2, np.where(s >= t_lo, 1, 0))
                    f1 = stats.__dict__ and _macro_f1(y, dec)
                    if f1 > best[0]:
                        best = (f1, w1, w2, t_lo, t_hi)
    return best


def _macro_f1(y, pred):
    from sklearn.metrics import f1_score
    return f1_score(y, pred, average="macro")


def main():
    X, y = U.load()
    Bn, Hn, lev = U.rules_llm()
    B, H = G.T(Bn), G.T(Hn)
    rows_st, rows_cf, rows_cal = [], [], []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            refs = U.refs_from(X[tr])
            mu = U.memb(X[te], refs)
            a = U.alpha_from(mu, lev)
            beta = U.er_torch(a, B, H)
            pred = beta.argmax(1)
            sd = X[tr].std(0); mu_tr = X[tr].mean(0)

            # ---------- 1) 稳定性 ----------
            gen = torch.Generator(device=G.DEV)
            for lvl in TARGETS:
                gen.manual_seed(7000 + seed * 100 + fold * 10 + int(lvl * 100))
                Xn = X[te] + lvl * sd * np.random.RandomState(seed * 100 + fold).randn(*X[te].shape)
                an = U.alpha_from(U.memb(Xn, refs), lev)
                taus = [kendall_pair(a[i].cpu().numpy(), an[i].cpu().numpy()) for i in range(len(te))]
                taus = [t for t in taus if np.isfinite(t)]
                rows_st.append(dict(seed=seed, fold=fold, noise_pct=int(lvl * 100),
                                    tau_mean=float(np.mean(taus)) if taus else float("nan"),
                                    tau_p10=float(np.percentile(taus, 10)) if taus else float("nan"),
                                    n=int(len(taus)), n_test=int(len(te))))

            # ---------- 2) 反事实 ----------
            rng = np.random.RandomState(100 + seed * 10 + fold)
            idx = rng.choice(len(te), min(N_CF, len(te)), replace=False)
            X0 = X[te][idx]
            base = pred[idx].cpu().numpy()

            def flip_rate_beta(Xc):
                pr = U.er_torch(U.alpha_from(U.memb(Xc, refs), lev), B, H)
                return float((pr.argmax(1).cpu().numpy() != base).mean())

            sc = StandardScaler().fit(X[tr])
            mlp = MLPClassifier(hidden_layer_sizes=(32, 16), max_iter=600,
                                early_stopping=True, random_state=0).fit(sc.transform(X[tr]), y[tr])
            base_m = mlp.predict(sc.transform(X0))

            def flip_rate_mlp(Xc):
                return float((mlp.predict(sc.transform(Xc)) != base_m).mean())

            for j in range(X.shape[1]):
                for sign in (+1, -1):
                    Xc = X0.copy()
                    Xc[:, j] = Xc[:, j] + sign * 0.5 * sd[j]
                    rows_cf.append(dict(seed=seed, fold=fold, feature=j, direction=int(sign),
                                        model="low_rank_BRB", flip_rate=flip_rate_beta(Xc), n=len(idx)))
                    rows_cf.append(dict(seed=seed, fold=fold, feature=j, direction=int(sign),
                                        model="MLP", flip_rate=flip_rate_mlp(Xc), n=len(idx)))

            # ---------- 3) 校准 ----------
            beta_tr = U.er_torch(U.alpha_from(U.memb(X[tr], refs), lev), B, H).cpu().numpy()
            f1, w1, w2, t_lo, t_hi = fit_calibration(beta_tr, y[tr])
            s = w1 * beta[:, 1].cpu().numpy() + w2 * beta[:, 2].cpu().numpy()
            dec = np.where(s >= t_hi, 2, np.where(s >= t_lo, 1, 0))
            raw = pred.cpu().numpy()
            taus_cal = [kendall_pair(a[i].cpu().numpy(), a[i].cpu().numpy()) for i in range(min(20, len(te)))]
            rows_cal.append(dict(seed=seed, fold=fold, w1=w1, w2=w2, t_low=float(t_lo), t_high=float(t_hi),
                                 train_f1=float(f1),
                                 flip_share=float((dec != raw).mean()),
                                 acc_raw=float((raw == y[te]).mean()),
                                 acc_cal=float((dec == y[te]).mean()),
                                 f1_raw=float(_macro_f1(y[te], raw)),
                                 f1_cal=float(_macro_f1(y[te], dec)),
                                 tau_rule_ranking=1.0, n_test=int(len(te))))
        print("seed %d done" % seed, flush=True)

    for name, rows in (("v10_uci697_stability.csv", rows_st),
                       ("v10_uci697_counterfactual.csv", rows_cf),
                       ("v10_uci697_calibration.csv", rows_cal)):
        with open(os.path.join(OUT, name), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    import pandas as pd
    st = pd.DataFrame(rows_st); cf = pd.DataFrame(rows_cf); cal = pd.DataFrame(rows_cal)
    print("\n稳定性："); print(st.groupby("noise_pct").tau_mean.agg(["mean", "std", "min"]).round(3).to_string())
    print("\n反事实翻转率："); print(cf.groupby(["model"]).flip_rate.mean().round(4).to_string())
    print("\n校准：翻转 %.1f%% | ACC %.4f → %.4f | τ(规则排序)=%.1f" % (
        100 * cal.flip_share.mean(), cal.acc_raw.mean(), cal.acc_cal.mean(), cal.tau_rule_ranking.mean()))


if __name__ == "__main__":
    main()
