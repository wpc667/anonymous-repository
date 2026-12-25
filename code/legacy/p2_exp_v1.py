"""p2_exp.py — paper2 主实验：在全量 OULAD 上复跑 LLM-IBRNet 及对照组。

口径（详见 EVAL_PROTOCOL.md 与结果报告）：
- 划分：复现 Wang 表用 33.3/16.7/50（train 10,864 / val 5,432 / test 16,297，seed 0）；
  统计检验用 5×2 CV（seeds 0-4，每次 50/50 分层，正反各一次）。
- 参考状态：全量 P10/P50/P90（Wang 口径；训练集口径作敏感性对照）。
- 优化：SPSA（用户包报告自述的优化器），目标 = CE + λ·mean|Θ−Θ₀| + μ·max(0, CiR₀−CiR)；
  D≤0.30 用逐参数锚定盒（θ/δ/β 均限 ±30%）实现；E(λ=0) 无锚定无 D 约束；
  按验证集 AUC 保留最优中间态（先验本身为候选，Wang 的 λ 选取规则同源）。
- CiR 操作化（论文自定义口径，本实现）：组内规则对冲突度 (1−前件距离)·信念距离，
  逐规则取 max，CiR = 1 − mean(规则冲突度)。

用法：python p2_exp.py [stage]
  stage=table   单划分对比表（Wang 口径复现）
  stage=lam     λ 七点对数网格扫描
  stage=abl     三组消融 + 多种子
  stage=cv      5×2 CV + 配对 t 检验
  stage=improve 改进实验（决策层校准/参考状态防泄漏/中档收窄）
  stage=all     依次全跑（默认）
结果追加写入 ../results/p2_*.csv。
"""
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p2_data import load_full, FEATURES, GROUPS
from p2_model import load_rules, LLMIBRNet, FlatBRB, ccr

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "..", "results")
os.makedirs(RES, exist_ok=True)
EPS = 1e-6


# ---------------------------------------------------------------- 数据与参考状态

def prepare(ref_mode="full"):
    df = load_full(verbose=False)
    X = df[FEATURES].values.astype(np.float64)
    y = df["target"].values
    if ref_mode == "full":
        refs = {f: np.percentile(X[:, i], [10, 50, 90]) for i, f in enumerate(FEATURES)}
    else:
        refs = None
    groups, baseline, meta = load_rules()
    return df, X, y, refs, groups, baseline, meta


def set_refs(groups, refs):
    for k in ["X1", "X2", "X3", "X4"]:
        g = groups[k]
        g.refs = torch.as_tensor(np.stack([refs[f] for f in g.features]), dtype=torch.float64)


def all_memberships(X, groups, refs):
    set_refs(groups, refs)
    out = {}
    for k in ["X1", "X2", "X3", "X4"]:
        cols = [FEATURES.index(f) for f in groups[k].features]
        out[k] = groups[k].membership(torch.as_tensor(X[:, cols]))
    return out


# ---------------------------------------------------------------- 指标

def metrics(y_true, pred, proba=None):
    m = {
        "acc": accuracy_score(y_true, pred),
        "macroF1": f1_score(y_true, pred, average="macro"),
    }
    if proba is not None:
        try:
            m["auc"] = roc_auc_score(y_true, proba, multi_class="ovr", average="macro")
        except Exception:
            m["auc"] = np.nan
    m["warn_recall"] = float(np.mean(pred[y_true > 0] > 0)) if np.any(y_true > 0) else np.nan
    return m


# ---------------------------------------------------------------- 划分

def wang_split(y, seed=0):
    """复现 Wang：33.3/16.7/50 分层划分（train 10,864 / val 5,432 / test 16,297）。"""
    rng = np.random.RandomState(seed)
    tr, va, te = [], [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n = len(idx)
        n_tr = int(round(n / 3))
        n_va = int(round(n / 6))
        tr += idx[:n_tr].tolist()
        va += idx[n_tr:n_tr + n_va].tolist()
        te += idx[n_tr + n_va:].tolist()
    return np.array(tr), np.array(va), np.array(te)


def split_5050(y, seed):
    rng = np.random.RandomState(seed)
    a, b = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        h = len(idx) // 2
        a += idx[:h].tolist()
        b += idx[h:].tolist()
    return np.array(a), np.array(b)


# ---------------------------------------------------------------- 模型封装

def flat_forward(Xfull, flat, params=None):
    """params 为已映射的 Θ 向量（先验时传 None）。"""
    if params is None:
        b, _ = flat.forward(torch.as_tensor(Xfull))
    else:
        z = np.asarray(params, dtype=np.float64)
        nt = flat.theta.numel()
        th = torch.as_tensor(z[:nt], dtype=torch.float64)
        if nt == 108:
            dl = torch.as_tensor(z[nt:nt + 12], dtype=torch.float64).view(4, 3).repeat_interleave(27, dim=0)
            bt = torch.as_tensor(z[nt + 12:].reshape(-1, 3), dtype=torch.float64)
        else:
            dl = torch.as_tensor(z[nt:nt + flat.M], dtype=torch.float64)
            bt = torch.as_tensor(z[nt + flat.M:].reshape(-1, 3), dtype=torch.float64)
        b, _ = flat.forward(torch.as_tensor(Xfull), th, dl, bt)
    return b


# ---------------------------------------------------------------- 优化器

def anchor_box(theta0, delta0, beta0, contrib0, free_contrib=True, unconstrained=False):
    """构造锚定盒（z∈[0,1]^d -> Θ）。"""
    t0 = theta0.clone(); d0 = delta0.clone(); b0 = beta0.reshape(-1).clone()
    if unconstrained:
        tlo, thi = torch.zeros_like(t0), torch.ones_like(t0)
        dlo, dhi = torch.zeros_like(d0), torch.ones_like(d0)
        blo, bhi = torch.zeros_like(b0), torch.ones_like(b0)
    else:
        tlo = (t0 - 0.30 * t0.clamp(min=EPS)); thi = (t0 + 0.30 * t0.clamp(min=EPS))
        dlo = (d0 - 0.30 * d0.clamp(min=EPS)); dhi = (d0 + 0.30 * d0.clamp(min=EPS))
        blo = (b0 - 0.30 * b0.clamp(min=EPS)).clamp(min=0.0)
        bhi = (b0 + 0.30 * b0.clamp(min=EPS)).clamp(max=1.0)
    if free_contrib:
        lo = torch.cat([tlo, dlo, blo, torch.zeros(4)])
        hi = torch.cat([thi, dhi, bhi, torch.ones(4)])
    else:
        lo = torch.cat([tlo, dlo, blo]); hi = torch.cat([thi, dhi, bhi])
    return lo, hi


def cir_score(beta, levels, group_of):
    """CiR 操作化：组内规则对 (1−前件距离)·信念距离，逐规则取 max，CiR = 1 − mean。"""
    total = []
    for g in np.unique(group_of):
        idx = np.where(group_of == g)[0]
        lv = levels[idx]
        bt = beta[idx]
        ld = (lv[:, None, :] - lv[None, :, :]).abs().float().mean(-1) / 2.0
        bd = (bt[:, None, :] - bt[None, :, :]).abs().sum(-1) / 2.0
        c = (1.0 - ld) * bd
        c.fill_diagonal_(0.0)
        total.append(c.max(dim=1).values)
    per_rule = torch.cat(total)
    return 1.0 - per_rule.mean().item()


def make_objective(kind, ytr, membs_tr, model, flat, Xtr_flat, theta0, delta0,
                   beta0, contrib0, lam, mu_cir, cir0, levels, group_of, unconstrained):
    """返回 (fitness, to_theta)。fitness 支持 1-D 或 2-D 输入；to_theta 把盒内坐标 z 映射为 Θ。"""
    lo, hi = anchor_box(theta0, delta0, beta0, contrib0,
                        free_contrib=(kind == "hier"), unconstrained=unconstrained)
    span = (hi - lo).clamp(min=1e-12)
    yt = torch.as_tensor(ytr, dtype=torch.long)
    theta_ref = torch.cat([theta0, delta0, beta0.reshape(-1)])
    if kind == "hier":
        theta_ref = torch.cat([theta_ref, contrib0])

    def to_theta(z):
        z = torch.as_tensor(z, dtype=torch.float64)
        return lo + z.clamp(0, 1) * span

    def _single(z):
        th_full = to_theta(z)
        if kind == "hier":
            bel, _ = model.forward(membs_tr, th_full)
        else:
            nt = flat.theta.numel()
            th = th_full[:nt]
            if nt == 108:
                dl = th_full[nt:nt + 12].view(4, 3).repeat_interleave(27, dim=0)
                bt = th_full[nt + 12:].reshape(-1, 3)
            else:
                dl = th_full[nt:nt + flat.M]
                bt = th_full[nt + flat.M:].reshape(-1, 3)
            bel, _ = flat.forward(torch.as_tensor(Xtr_flat), th, dl, bt)
        p = bel.clamp(min=1e-12).log()
        ce = -p[torch.arange(len(yt)), yt].mean()
        loss = ce
        if lam > 0:
            loss = loss + lam * (th_full - theta_ref).abs().mean()
        if mu_cir > 0:
            nt = flat.theta.numel() if kind == "flat" else 108
            if kind == "hier":
                bt = th_full[120:444].reshape(108, 3)
            else:
                off = nt + (12 if nt == 108 else flat.M)
                bt = th_full[off:].reshape(-1, 3)
            cir = cir_score(bt, levels, group_of)
            loss = loss + mu_cir * max(0.0, cir0 - cir)
        return float(loss)

    def fitness(z):
        z = np.asarray(z, dtype=np.float64)
        if z.ndim == 1:
            return _single(z)
        return np.array([_single(row) for row in z])

    return fitness, to_theta


def optimize_spsa(fitness, d, seed, iters=800, a=0.15, c=0.08, val_fn=None, val_every=50):
    """SPSA（同步扰动随机近似，用户包报告自述优化器）；盒投影 + 验证集选模。
    先验本身作为候选基线（z=0.5 即 Θ₀），保证不会比先验更差（按验证集口径）。"""
    rng = np.random.RandomState(seed)
    z = np.full(d, 0.5)
    if val_fn is not None:
        best_z, best_val = z.copy(), val_fn(z)
    else:
        best_z, best_val = z.copy(), -np.inf
    t0 = time.time()
    for t in range(1, iters + 1):
        delta = rng.choice([-1.0, 1.0], size=d)
        at = a / (t + 10) ** 0.6
        ct = c / t ** 0.101
        zp = np.clip(z + ct * delta, 0, 1)
        zm = np.clip(z - ct * delta, 0, 1)
        fp, fm = fitness(zp), fitness(zm)
        g = (fp - fm) / (2 * ct * delta)
        z = np.clip(z - at * g, 0, 1)
        if val_fn is not None and (t % val_every == 0 or t == iters):
            v = val_fn(z)
            if v > best_val:
                best_val, best_z = v, z.copy()
    if val_fn is None:
        best_z, best_val = z, float("nan")
    return best_z, best_val, time.time() - t0


# ---------------------------------------------------------------- 结果记录

def record(row, fname):
    path = os.path.join(RES, fname)
    row = dict(row)
    row["time"] = time.strftime("%H:%M:%S")
    pd.DataFrame([row]).to_csv(path, mode="a", header=not os.path.exists(path), index=False)
    keep = ("acc", "macroF1", "auc", "warn_recall", "D_theta", "CiR")
    print("[record]", row.get("config") or row.get("variant") or row.get("lam"),
          {k: round(v, 4) if isinstance(v, float) else v for k, v in row.items() if k in keep},
          flush=True)


def random_prior(groups, seed=42):
    """随机先验（同结构）：θ~U(0.6,1)，β~Dirichlet(1,1,1)·(1−β_D)，δ~Dirichlet。"""
    rng = np.random.RandomState(seed)
    beta_rand = torch.tensor(
        [rng.dirichlet([1, 1, 1]) * (1 - float(groups["X1"].beta_D[i % 27])) for i in range(108)],
        dtype=torch.float64)
    theta_rand = torch.tensor(rng.uniform(0.6, 1.0, 108), dtype=torch.float64)
    delta_rand = torch.cat([torch.tensor(rng.dirichlet([1, 1, 1])) for _ in range(4)])
    return theta_rand, delta_rand, beta_rand


# ---------------------------------------------------------------- 阶段：对比表

def stage_table():
    df, X, y, refs, groups, baseline, meta = prepare()
    membs = all_memberships(X, groups, refs)
    model = LLMIBRNet(groups)
    tr, va, te = wang_split(y, seed=0)
    print("wang split:", len(tr), len(va), len(te), flush=True)
    levels = torch.cat([groups[k].levels for k in ["X1", "X2", "X3", "X4"]])
    group_of = torch.cat([torch.full((27,), i) for i in range(4)]).numpy()
    OUT = "p2_comparison_table.csv"

    # ---- 未优化配置 ----
    record({"config": "A_majority", "acc": (y[te] == 0).mean(),
            "macroF1": f1_score(y[te], np.zeros_like(y[te]), average="macro"),
            "n_test": len(te)}, OUT)

    flat9 = FlatBRB(baseline, refs)
    b, _ = flat9.forward(torch.as_tensor(X[te]))
    record({"config": "B_brb9_unopt", **metrics(y[te], b.argmax(1).numpy()), "n_test": len(te)}, OUT)

    delta108 = torch.cat([groups[k].delta0 for k in ["X1", "X2", "X3", "X4"]]).view(4, 3).repeat_interleave(27, dim=0)
    flat108 = FlatBRB(meta["rules"], refs, delta=delta108)
    b, _ = flat108.forward(torch.as_tensor(X[te]))
    record({"config": "C_llmbrb108_unopt", **metrics(y[te], b.argmax(1).numpy()), "n_test": len(te)}, OUT)

    pred, bel, ign = model.predict({k: membs[k][te] for k in membs})
    record({"config": "D0_ibrnet_prior_unopt", **metrics(y[te], pred.numpy(), bel.numpy()),
            "CiR": cir_score(model.beta0, levels, group_of), "n_test": len(te)}, OUT)

    # ---- 评估助手（z 为盒内坐标，经 mapper 映射为 Θ）----
    def hier_eval(z, idx, mapper):
        pred, bel, _ = model.predict({k: membs[k][idx] for k in membs}, mapper(z))
        return metrics(y[idx], pred.numpy(), bel.numpy())

    def hier_val_auc_factory(mapper):
        def f(z):
            pred, bel, _ = model.predict({k: membs[k][va] for k in membs}, mapper(z))
            return metrics(y[va], pred.numpy(), bel.numpy())["auc"]
        return f

    def flat_eval(z, idx, flat, mapper):
        return metrics(y[idx], flat_forward(X[idx], flat, mapper(z)).argmax(1).numpy())

    def flat_val_auc_factory(flat, mapper):
        def f(z):
            b = flat_forward(X[va], flat, mapper(z))
            return metrics(y[va], b.argmax(1).numpy(), b.numpy())["auc"]
        return f

    theta0, delta0, beta0 = model.theta0.clone(), model.delta0.clone(), model.beta0.clone()
    membs_tr = {k: membs[k][tr] for k in membs}
    cir0 = cir_score(beta0, levels, group_of)
    print("prior CiR(our ops):", round(cir0, 4), flush=True)

    # ---- B+ 9 条同预算优化（λ=0.1） ----
    fit9, map9 = make_objective("flat", y[tr], None, None, flat9, X[tr],
                                flat9.theta.clone(), torch.ones(2), flat9.beta.clone(), None,
                                lam=0.1, mu_cir=1.0, cir0=cir_score(flat9.beta, flat9.levels,
                                                                    np.zeros(9, dtype=int)),
                                levels=flat9.levels, group_of=np.zeros(9, dtype=int),
                                unconstrained=False)
    z9, v9, t9 = optimize_spsa(fit9, 38, seed=0, val_fn=flat_val_auc_factory(flat9, map9))
    record({"config": "Bplus_brb9_opt_l0.1", **flat_eval(z9, te, flat9, map9), "n_test": len(te),
            "val_auc": round(v9, 4), "opt_sec": round(t9, 1)}, OUT)

    # ---- C+ 108 单库优化 λ=0.1 ----
    delta0_108 = torch.cat([groups[k].delta0 for k in ["X1", "X2", "X3", "X4"]])
    fit108, map108 = make_objective("flat", y[tr], None, None, flat108, X[tr],
                                    flat108.theta.clone(), delta0_108, flat108.beta.clone(), None,
                                    lam=0.1, mu_cir=1.0, cir0=cir_score(flat108.beta, levels, group_of),
                                    levels=levels, group_of=group_of, unconstrained=False)
    z108, v108, t108 = optimize_spsa(fit108, 444, seed=0, val_fn=flat_val_auc_factory(flat108, map108))
    record({"config": "Cplus_llmbrb108_opt_l0.1", **flat_eval(z108, te, flat108, map108),
            "n_test": len(te), "val_auc": round(v108, 4), "opt_sec": round(t108, 1)}, OUT)

    # ---- D LLM-IBRNet λ=0.1 ----
    fitD, mapD = make_objective("hier", y[tr], membs_tr, model, None, None,
                                theta0, delta0, beta0, model.contrib0, lam=0.1, mu_cir=1.0,
                                cir0=cir0, levels=levels, group_of=group_of, unconstrained=False)
    zD, vD, tD = optimize_spsa(fitD, 448, seed=0, val_fn=hier_val_auc_factory(mapD))
    thD = np.asarray(mapD(zD))
    record({"config": "D_ibrnet_opt_l0.1", **hier_eval(zD, te, mapD), "n_test": len(te),
            "val_auc": round(vD, 4),
            "D_theta": float((np.abs(thD[:108] - theta0.numpy()) / np.maximum(theta0.numpy(), EPS)).mean()),
            "D_beta": float((np.abs(thD[120:444].reshape(108, 3) - beta0.numpy()) / np.maximum(beta0.numpy(), EPS)).mean()),
            "CiR": cir_score(torch.as_tensor(thD[120:444].reshape(108, 3)), levels, group_of),
            "opt_sec": round(tD, 1)}, OUT)

    # ---- E λ=0 纯数据驱动 ----
    fitE, mapE = make_objective("hier", y[tr], membs_tr, model, None, None,
                                theta0, delta0, beta0, model.contrib0, lam=0.0, mu_cir=0.0,
                                cir0=cir0, levels=levels, group_of=group_of, unconstrained=True)
    zE, vE, tE = optimize_spsa(fitE, 448, seed=0, val_fn=hier_val_auc_factory(mapE))
    thE = np.asarray(mapE(zE))
    record({"config": "E_ibrnet_lambda0", **hier_eval(zE, te, mapE), "n_test": len(te),
            "val_auc": round(vE, 4),
            "D_theta": float((np.abs(thE[:108] - theta0.numpy()) / np.maximum(theta0.numpy(), EPS)).mean()),
            "D_beta": float((np.abs(thE[120:444].reshape(108, 3) - beta0.numpy()) / np.maximum(beta0.numpy(), EPS)).mean()),
            "CiR": cir_score(torch.as_tensor(thE[120:444].reshape(108, 3)), levels, group_of),
            "opt_sec": round(tE, 1)}, OUT)

    # ---- F 随机先验（同结构同 λ=0.1） ----
    theta_rand, delta_rand, beta_rand = random_prior(groups)
    model_rand = LLMIBRNet(groups)
    model_rand.theta0 = theta_rand; model_rand.delta0 = delta_rand; model_rand.beta0 = beta_rand
    fitF, mapF = make_objective("hier", y[tr], membs_tr, model_rand, None, None,
                                theta_rand, delta_rand, beta_rand, model.contrib0, lam=0.1,
                                mu_cir=1.0, cir0=cir_score(beta_rand, levels, group_of),
                                levels=levels, group_of=group_of, unconstrained=False)
    zF, vF, tF = optimize_spsa(fitF, 448, seed=0, val_fn=hier_val_auc_factory(mapF))
    thF = np.asarray(mapF(zF))
    record({"config": "F_ibrnet_randprior_l0.1", **hier_eval(zF, te, mapF), "n_test": len(te),
            "val_auc": round(vF, 4),
            "D_theta": float((np.abs(thF[:108] - theta_rand.numpy()) / np.maximum(theta_rand.numpy(), EPS)).mean()),
            "CiR": cir_score(torch.as_tensor(thF[120:444].reshape(108, 3)), levels, group_of),
            "opt_sec": round(tF, 1)}, OUT)

    # ---- G 无 CiR 下限（λ=0.1） ----
    fitG, mapG = make_objective("hier", y[tr], membs_tr, model, None, None,
                                theta0, delta0, beta0, model.contrib0, lam=0.1, mu_cir=0.0,
                                cir0=cir0, levels=levels, group_of=group_of, unconstrained=False)
    zG, vG, tG = optimize_spsa(fitG, 448, seed=0, val_fn=hier_val_auc_factory(mapG))
    thG = np.asarray(mapG(zG))
    record({"config": "G_ibrnet_noCiR_l0.1", **hier_eval(zG, te, mapG), "n_test": len(te),
            "val_auc": round(vG, 4),
            "D_theta": float((np.abs(thG[:108] - theta0.numpy()) / np.maximum(theta0.numpy(), EPS)).mean()),
            "CiR": cir_score(torch.as_tensor(thG[120:444].reshape(108, 3)), levels, group_of),
            "opt_sec": round(tG, 1)}, OUT)

    # ---- 黑箱基线 ----
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.svm import SVC
    sc = StandardScaler().fit(X[tr])
    Xtr_s, Xte_s = sc.transform(X[tr]), sc.transform(X[te])
    for name, clf in [("LR", LogisticRegression(max_iter=2000)),
                      ("HistGB", HistGradientBoostingClassifier(random_state=0)),
                      ("SVM_RBF", SVC(probability=True, random_state=0))]:
        clf.fit(Xtr_s, y[tr])
        p = clf.predict_proba(Xte_s)
        record({"config": f"BB_{name}", **metrics(y[te], p.argmax(1), p), "n_test": len(te)}, OUT)
    print("stage table done", flush=True)


# ---------------------------------------------------------------- 阶段：λ 扫描

def stage_lam(lams=(0.01, 0.03, 0.1, 0.3, 1, 3, 10)):
    """λ 七点对数网格扫描（Wang 口径复现）：锚定强度 vs 精度/可解释性前沿。"""
    df, X, y, refs, groups, baseline, meta = prepare()
    membs = all_memberships(X, groups, refs)
    model = LLMIBRNet(groups)
    tr, va, te = wang_split(y, seed=0)
    levels = torch.cat([groups[k].levels for k in ["X1", "X2", "X3", "X4"]])
    group_of = torch.cat([torch.full((27,), i) for i in range(4)]).numpy()
    theta0, delta0, beta0 = model.theta0.clone(), model.delta0.clone(), model.beta0.clone()
    membs_tr = {k: membs[k][tr] for k in membs}
    cir0 = cir_score(beta0, levels, group_of)
    OUT = "p2_lambda_scan.csv"

    def hier_eval(z, idx, mapper):
        pred, bel, _ = model.predict({k: membs[k][idx] for k in membs}, mapper(z))
        return metrics(y[idx], pred.numpy(), bel.numpy())

    def val_auc_factory(mapper):
        def f(z):
            pred, bel, _ = model.predict({k: membs[k][va] for k in membs}, mapper(z))
            return metrics(y[va], pred.numpy(), bel.numpy())["auc"]
        return f

    for lam in lams:
        fit, mapper = make_objective("hier", y[tr], membs_tr, model, None, None,
                                     theta0, delta0, beta0, model.contrib0, lam=lam, mu_cir=1.0,
                                     cir0=cir0, levels=levels, group_of=group_of,
                                     unconstrained=False)
        z, v, t = optimize_spsa(fit, 448, seed=0, iters=400, val_fn=val_auc_factory(mapper))
        th = np.asarray(mapper(z))
        record({"lam": lam, **hier_eval(z, te, mapper), "val_auc": round(v, 4),
                "D_theta": float((np.abs(th[:108] - theta0.numpy())
                                  / np.maximum(theta0.numpy(), EPS)).mean()),
                "D_beta": float((np.abs(th[120:444].reshape(108, 3) - beta0.numpy())
                                 / np.maximum(beta0.numpy(), EPS)).mean()),
                "CiR": cir_score(torch.as_tensor(th[120:444].reshape(108, 3)), levels, group_of),
                "opt_sec": round(t, 1)}, OUT)


# ---------------------------------------------------------------- 阶段：消融 + 多种子

def stage_abl(seeds=(0, 1, 2, 3, 4)):
    """三组消融的多种子版本（Wang 划分口径，每种子重划 + SPSA 重跑）。"""
    df, X, y, refs, groups, baseline, meta = prepare()
    membs_all = all_memberships(X, groups, refs)
    levels = torch.cat([groups[k].levels for k in ["X1", "X2", "X3", "X4"]])
    group_of = torch.cat([torch.full((27,), i) for i in range(4)]).numpy()
    OUT = "p2_ablation_multiseed.csv"
    theta_rand, delta_rand, beta_rand = random_prior(groups)

    for seed in seeds:
        tr, va, te = wang_split(y, seed=seed)
        membs_tr = {k: membs_all[k][tr] for k in membs_all}
        membs_te = {k: membs_all[k][te] for k in membs_all}
        membs_va = {k: membs_all[k][va] for k in membs_all}
        model = LLMIBRNet(groups)
        theta0, delta0, beta0 = model.theta0.clone(), model.delta0.clone(), model.beta0.clone()
        cir0 = cir_score(beta0, levels, group_of)

        def hier_eval(m, membs_t, labels, mapper, z):
            pred, bel, _ = m.predict(membs_t, mapper(z))
            return metrics(labels, pred.numpy(), bel.numpy())

        def hier_val_auc(m, membs_t, labels, mapper):
            def f(z):
                pred, bel, _ = m.predict(membs_t, mapper(z))
                return metrics(labels, pred.numpy(), bel.numpy())["auc"]
            return f

        pred, bel, _ = model.predict(membs_te)
        record({"seed": seed, "config": "D0_prior_unopt",
                **metrics(y[te], pred.numpy(), bel.numpy())}, OUT)

        fitD, mapD = make_objective("hier", y[tr], membs_tr, model, None, None,
                                    theta0, delta0, beta0, model.contrib0, lam=0.1, mu_cir=1.0,
                                    cir0=cir0, levels=levels, group_of=group_of,
                                    unconstrained=False)
        zD, _, _ = optimize_spsa(fitD, 448, seed=seed, iters=400,
                                 val_fn=hier_val_auc(model, membs_va, y[va], mapD))
        record({"seed": seed, "config": "D_llmprior_l0.1",
                **hier_eval(model, membs_te, y[te], mapD, zD),
                "D_theta": float((np.abs(np.asarray(mapD(zD))[:108] - theta0.numpy())
                                  / np.maximum(theta0.numpy(), EPS)).mean())}, OUT)

        fitE, mapE = make_objective("hier", y[tr], membs_tr, model, None, None,
                                    theta0, delta0, beta0, model.contrib0, lam=0.0, mu_cir=0.0,
                                    cir0=cir0, levels=levels, group_of=group_of,
                                    unconstrained=True)
        zE, _, _ = optimize_spsa(fitE, 448, seed=seed, iters=400,
                                 val_fn=hier_val_auc(model, membs_va, y[va], mapE))
        record({"seed": seed, "config": "E_lambda0",
                **hier_eval(model, membs_te, y[te], mapE, zE),
                "D_theta": float((np.abs(np.asarray(mapE(zE))[:108] - theta0.numpy())
                                  / np.maximum(theta0.numpy(), EPS)).mean())}, OUT)

        model_rand = LLMIBRNet(groups)
        model_rand.theta0 = theta_rand; model_rand.delta0 = delta_rand; model_rand.beta0 = beta_rand
        fitF, mapF = make_objective("hier", y[tr], membs_tr, model_rand, None, None,
                                    theta_rand, delta_rand, beta_rand, model_rand.contrib0,
                                    lam=0.1, mu_cir=1.0, cir0=cir_score(beta_rand, levels, group_of),
                                    levels=levels, group_of=group_of, unconstrained=False)
        zF, _, _ = optimize_spsa(fitF, 448, seed=seed, iters=400,
                                 val_fn=hier_val_auc(model_rand, membs_va, y[va], mapF))
        record({"seed": seed, "config": "F_randprior_l0.1",
                **hier_eval(model_rand, membs_te, y[te], mapF, zF),
                "D_theta": float((np.abs(np.asarray(mapF(zF))[:108] - theta_rand.numpy())
                                  / np.maximum(theta_rand.numpy(), EPS)).mean())}, OUT)
        print(f"[abl] seed {seed} done", flush=True)


# ---------------------------------------------------------------- 阶段：5×2 CV

def stage_cv(seeds=(0, 1, 2, 3, 4)):
    """5×2 CV（未优化模型，快）：D0 先验 vs B 9条 vs C 108单库 vs 随机先验 vs 黑箱。
    每次 50/50 分层划分，正反各测一次；配对 t 检验。"""
    from scipy import stats as st
    df, X, y, refs, groups, baseline, meta = prepare()
    membs = all_memberships(X, groups, refs)
    model = LLMIBRNet(groups)
    flat9 = FlatBRB(baseline, refs)
    delta108 = torch.cat([groups[k].delta0 for k in ["X1", "X2", "X3", "X4"]]).view(4, 3).repeat_interleave(27, dim=0)
    flat108 = FlatBRB(meta["rules"], refs, delta=delta108)
    theta_rand, delta_rand, beta_rand = random_prior(groups)
    model_rand = LLMIBRNet(groups)
    model_rand.theta0 = theta_rand; model_rand.delta0 = delta_rand; model_rand.beta0 = beta_rand

    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier

    def run_all(idx_tr, idx_te):
        out = {}
        pred, bel, _ = model.predict({k: membs[k][idx_te] for k in membs})
        out["D0_prior"] = metrics(y[idx_te], pred.numpy(), bel.numpy())
        pred, bel, _ = model_rand.predict({k: membs[k][idx_te] for k in membs})
        out["F0_randprior"] = metrics(y[idx_te], pred.numpy(), bel.numpy())
        b, _ = flat9.forward(torch.as_tensor(X[idx_te]))
        out["B_brb9"] = metrics(y[idx_te], b.argmax(1).numpy())
        b, _ = flat108.forward(torch.as_tensor(X[idx_te]))
        out["C_llmbrb108"] = metrics(y[idx_te], b.argmax(1).numpy())
        sc = StandardScaler().fit(X[idx_tr])
        for name, clf in [("BB_LR", LogisticRegression(max_iter=1000)),
                          ("BB_HistGB", HistGradientBoostingClassifier(random_state=0))]:
            clf.fit(sc.transform(X[idx_tr]), y[idx_tr])
            p = clf.predict_proba(sc.transform(X[idx_te]))
            out[name] = metrics(y[idx_te], p.argmax(1), p)
        return out

    rows = []
    for seed in seeds:
        a, b = split_5050(y, seed)
        for tr, te in [(a, b), (b, a)]:
            res = run_all(tr, te)
            for cfg, m in res.items():
                rows.append({"seed": seed, "config": cfg, **m})
    cv = pd.DataFrame(rows)
    cv.to_csv(os.path.join(RES, "p2_cv5x2_raw.csv"), index=False)
    summ = cv.groupby("config")[["acc", "macroF1", "auc", "warn_recall"]].agg(["mean", "std"])
    summ.to_csv(os.path.join(RES, "p2_cv5x2_summary.csv"))
    print(summ.round(4).to_string(), flush=True)

    tests = [("D0_prior", "F0_randprior"), ("D0_prior", "B_brb9"),
             ("D0_prior", "C_llmbrb108"), ("D0_prior", "BB_HistGB"),
             ("D0_prior", "BB_LR")]
    trows = []
    for a_cfg, b_cfg in tests:
        for metric in ["acc", "auc"]:
            diffs = []
            for seed in seeds:
                sub = cv[cv.seed == seed]
                va_ = sub[sub.config == a_cfg][metric].values
                vb_ = sub[sub.config == b_cfg][metric].values
                diffs.append(va_.mean() - vb_.mean())
            t, p = st.ttest_rel(
                cv[cv.config == a_cfg].sort_values(["seed"]).reset_index(drop=True)[metric],
                cv[cv.config == b_cfg].sort_values(["seed"]).reset_index(drop=True)[metric])
            trows.append({"a": a_cfg, "b": b_cfg, "metric": metric,
                          "mean_diff": float(np.mean(diffs)), "t": float(t), "p": float(p)})
    pd.DataFrame(trows).to_csv(os.path.join(RES, "p2_cv5x2_ttests.csv"), index=False)
    print(pd.DataFrame(trows).round(4).to_string(), flush=True)


# ---------------------------------------------------------------- 阶段：改进实验

def stage_improve():
    """基于复跑发现的改进实验（详见结果报告）：
    I1 决策层校准：先验排序好（AUC ~0.70）但硬判差（M 几乎不预测）——风险分数
       s = b_M·w1 + b_S·w2 + 双阈值（验证集 macro-F1 网格搜索，分位数网格），
       把"排序"与"判类"分开；
    I2 参考状态防泄漏：P10/P50/P90 改在训练集上计算（Wang 口径用全量）；
    I3 中档收窄：参考状态改 P30/P70（Wang 报告建议的 CiR 补救动作）。
    """
    df, X, y, refs_full, groups, baseline, meta = prepare()
    model = LLMIBRNet(groups)
    tr, va, te = wang_split(y, seed=0)
    levels = torch.cat([groups[k].levels for k in ["X1", "X2", "X3", "X4"]])
    group_of = torch.cat([torch.full((27,), i) for i in range(4)]).numpy()
    OUT = "p2_improvements.csv"

    def refs_from(idx, q=(10, 50, 90)):
        return {f: np.percentile(X[idx][:, i], q) for i, f in enumerate(FEATURES)}

    variants = {
        "base_full_P10_50_90": refs_from(np.arange(len(y))),
        "I2_train_P10_50_90": refs_from(tr),
        "I3_full_P30_50_70": refs_from(np.arange(len(y)), (30, 50, 70)),
    }
    for name, refs in variants.items():
        membs = all_memberships(X, groups, refs)
        pred, bel, _ = model.predict({k: membs[k][te] for k in membs})
        m = metrics(y[te], pred.numpy(), bel.numpy())
        record({"variant": name, "improvement": "none", **m,
                "CiR": cir_score(model.beta0, levels, group_of)}, OUT)
        # I1：决策层校准（风险分数 + 双阈值，验证集选参）
        bel_va = model.forward({k: membs[k][va] for k in membs})[0].numpy()
        bel_te = model.forward({k: membs[k][te] for k in membs})[0].numpy()
        best = None
        qs = np.linspace(0.02, 0.98, 40)
        for w1 in [0.0, 0.25, 0.5, 0.75, 1.0]:
            for w2 in [0.5, 0.75, 1.0, 1.25, 1.5]:
                s_va = bel_va[:, 1] * w1 + bel_va[:, 2] * w2
                cand = np.unique(np.quantile(s_va, qs))
                for t_hi in cand:
                    below = cand[cand < t_hi]
                    for t_lo in (below if len(below) else [0.0]):
                        pv = np.where(s_va >= t_hi, 2, np.where(s_va >= t_lo, 1, 0))
                        f1 = f1_score(y[va], pv, average="macro")
                        if best is None or f1 > best[0]:
                            best = (f1, w1, w2, t_lo, t_hi)
        f1v, w1, w2, t_lo, t_hi = best
        s_te = bel_te[:, 1] * w1 + bel_te[:, 2] * w2
        p_te = np.where(s_te >= t_hi, 2, np.where(s_te >= t_lo, 1, 0))
        m2 = metrics(y[te], p_te)
        m2["auc"] = roc_auc_score(y[te], bel_te, multi_class="ovr", average="macro")
        record({"variant": name,
                "improvement": f"I1_calib_w=({w1},{w2})_t=({t_lo:.3f},{t_hi:.3f})",
                **m2, "val_macroF1": round(f1v, 4)}, OUT)
        print(f"[improve] {name}: argmax acc={m['acc']:.4f} F1={m['macroF1']:.4f} | "
              f"calib acc={m2['acc']:.4f} F1={m2['macroF1']:.4f} warn={m2['warn_recall']:.4f}",
              flush=True)


if __name__ == "__main__":
    stage = sys.argv[1] if len(sys.argv) > 1 else "all"
    if stage in ("table", "all"):
        stage_table()
    if stage in ("lam", "all"):
        stage_lam()
    if stage in ("abl", "all"):
        stage_abl()
    if stage in ("cv", "all"):
        stage_cv()
    if stage in ("improve", "all"):
        stage_improve()
