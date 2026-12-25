# -*- coding: utf-8 -*-
"""p2_baselines.py — 补强黑箱基线（LightGBM / XGBoost / MLP），并与 LR / HistGB / SVM 配对。

划分：与 E1/E2 完全相同的 group_kfold（按 code_module 5 折）× 5 个种子，
      因此 25 个 (seed, fold) 单元可与 BRB 各臂、以及本脚本内的所有基线逐对配对。
数据：p2_data.get_data()（OULAD 缓存表，12 特征，三类 0/1/2）。

超参：严格按任务书 —— LGBM/XGB n_estimators=200, max_depth=6, learning_rate=0.05；
      MLP hidden=(64,32), max_iter=500, early_stopping=True。
      树模型不缩放；LR/SVM/MLP 用训练折 fit 的 StandardScaler。

输出（新增文件）：
  results/v4_baselines_gbdt_mlp.csv   6 模型 × 25 单元 = 150 行
  results/v4_baselines_summary.csv    均值±std + 与 HistGB 的配对检验
  results/v4_baselines_wang_check.csv wang 单划分复跑（校准到论文 E0 表的 0.6434 等值）
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_data  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")


def make_models():
    m = {
        "LR": (LogisticRegression(max_iter=2000), True),
        "HistGB": (HistGradientBoostingClassifier(random_state=0), False),
        "SVM_RBF": (SVC(probability=False, random_state=0), True),
        "MLP": (MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=500,
                              early_stopping=True, random_state=0), True),
    }
    try:
        from lightgbm import LGBMClassifier
        m["LightGBM"] = (LGBMClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                        random_state=0, n_jobs=1, verbose=-1), False)
    except Exception as e:
        print("LightGBM 不可用:", e)
    try:
        from xgboost import XGBClassifier
        m["XGBoost"] = (XGBClassifier(n_estimators=200, max_depth=6, learning_rate=0.05,
                                      random_state=0, n_jobs=1, verbosity=0,
                                      eval_metric="mlogloss"), False)
    except Exception as e:
        print("XGBoost 不可用:", e)
    return m


def evaluate(clf, scale, Xtr, ytr, Xte, yte):
    if scale:
        sc = StandardScaler().fit(Xtr)
        Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    if hasattr(clf, "predict_proba"):
        proba = clf.predict_proba(Xte)
    else:  # SVC(probability=False): decision_function → softmax，与 Platt 单调等价
        d = clf.decision_function(Xte)
        d = d - d.max(axis=1, keepdims=True)
        proba = np.exp(d) / np.exp(d).sum(axis=1, keepdims=True)
    acc = float((pred == yte).mean())
    f1 = float(f1_score(yte, pred, average="macro", labels=[0, 1, 2], zero_division=0))
    aucs = []
    for c in range(3):
        yb = (yte == c).astype(int)
        if yb.min() != yb.max():
            aucs.append(roc_auc_score(yb, proba[:, c]))
    return acc, f1, float(np.mean(aucs)), (pred == 2).mean()


def main():
    df, X, y = p2_data.get_data()
    print("数据", X.shape, "类别分布", np.bincount(y).tolist())
    models = make_models()
    print("模型:", list(models))

    seed_only = int(os.environ.get("SEED_ONLY", "-1"))
    rows = []
    for seed in ([seed_only] if seed_only >= 0 else range(5)):
        for fold in range(5):
            tr, va, te = p2_data.split_group_kfold(df, fold, n_folds=5, seed=seed)
            for name, (clf, scale) in models.items():
                acc, f1, auc, sr = evaluate(clf, scale, X[tr], y[tr], X[te], y[te])
                rows.append(dict(model=name, seed=seed, fold=fold, acc=acc, f1=f1, auc=auc,
                                 s_recall=float(sr), n_test=len(te)))
            pd.DataFrame(rows).to_csv(os.path.join(RES, "_v4_bl_s%d.csv" % seed), index=False)
            print("  seed %d fold %d done (%d rows)" % (seed, fold, len(rows)), flush=True)

    raw = pd.DataFrame(rows)
    if seed_only >= 0:
        print("shard seed=%d done (%d rows)" % (seed_only, len(raw)))
        return
    import glob as _glob
    for pth in _glob.glob(os.path.join(RES, "_v4_bl_s*.csv")):
        raw = pd.concat([raw, pd.read_csv(pth)], ignore_index=True)
    raw = raw.drop_duplicates(subset=["model", "seed", "fold"]).sort_values(["model", "seed", "fold"])
    raw[["model", "seed", "fold", "acc", "f1", "auc"]].to_csv(
        os.path.join(RES, "v4_baselines_gbdt_mlp.csv"), index=False, encoding="utf-8")

    # ---------- 汇总 + 与 HistGB 配对 ----------
    base = raw[raw.model == "HistGB"].set_index(["seed", "fold"])
    summ = []
    for name in raw.model.unique():
        g = raw[raw.model == name].set_index(["seed", "fold"])
        d_a = g.acc - base.acc
        d_f = g.f1 - base.f1
        d_u = g.auc - base.auc
        ta, pa = stats.ttest_rel(g.acc, base.acc)
        tf, pf = stats.ttest_rel(g.f1, base.f1)
        tu, pu = stats.ttest_rel(g.auc, base.auc)
        summ.append(dict(model=name, n=len(g),
                         acc=g.acc.mean(), acc_sd=g.acc.std(ddof=1),
                         f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1),
                         auc=g.auc.mean(), auc_sd=g.auc.std(ddof=1),
                         dACC_vs_HistGB=d_a.mean(), p_acc=pa,
                         dF1_vs_HistGB=d_f.mean(), p_f1=pf,
                         dAUC_vs_HistGB=d_u.mean(), p_auc=pu))
    S = pd.DataFrame(summ).sort_values("acc", ascending=False)
    S.to_csv(os.path.join(RES, "v4_baselines_summary.csv"), index=False, encoding="utf-8")

    # ---------- wang 单划分校准（对齐论文 E0 表的 0.6126 / 0.6434 / 0.6359） ----------
    wrows = []
    tr, va, te = p2_data.split_wang(y, seed=0)
    for name, (clf, scale) in models.items():
        acc, f1, auc, sr = evaluate(clf, scale, X[tr], y[tr], X[te], y[te])
        wrows.append(dict(model=name, split="wang_s0", acc=acc, f1=f1, auc=auc))
    W = pd.DataFrame(wrows)
    W.to_csv(os.path.join(RES, "v4_baselines_wang_check.csv"), index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n=== group_kfold 5×5 汇总（按 ACC 排序）===")
    print(S.round(4).to_string(index=False))
    print("\n=== wang 单划分校准 vs 论文 E0 表 ===")
    print(W.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
