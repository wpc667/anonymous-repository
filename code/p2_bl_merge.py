# -*- coding: utf-8 -*-
"""p2_bl_merge.py — 合并 5 个 seed 分片，出汇总表 + 与 HistGB 的配对检验 + wang 单划分校准。"""
import glob
import os
import warnings

import numpy as np
import pandas as pd
from scipy import stats

warnings.filterwarnings("ignore")
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2_baselines as B  # 复用模型构造与评估
import p2_data

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")

parts = sorted(glob.glob(os.path.join(RES, "_v4_bl_s*.csv")))
raw = pd.concat([pd.read_csv(p) for p in parts], ignore_index=True)
raw = raw.drop_duplicates(subset=["model", "seed", "fold"]).sort_values(["model", "seed", "fold"])
print("合并后", raw.shape, "| 单元数", raw.groupby("model").size().to_dict())
raw[["model", "seed", "fold", "acc", "f1", "auc"]].to_csv(
    os.path.join(RES, "v4_baselines_gbdt_mlp.csv"), index=False, encoding="utf-8")

base = raw[raw.model == "HistGB"].set_index(["seed", "fold"])
rows = []
for name, g in raw.groupby("model"):
    g = g.set_index(["seed", "fold"])
    ta, pa = stats.ttest_rel(g.acc, base.acc)
    tf, pf = stats.ttest_rel(g.f1, base.f1)
    tu, pu = stats.ttest_rel(g.auc, base.auc)
    rows.append(dict(model=name, n=len(g),
                     acc=g.acc.mean(), acc_sd=g.acc.std(ddof=1),
                     f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1),
                     auc=g.auc.mean(), auc_sd=g.auc.std(ddof=1),
                     dACC_vs_HistGB=(g.acc - base.acc).mean(), p_acc=pa,
                     dF1_vs_HistGB=(g.f1 - base.f1).mean(), p_f1=pf,
                     dAUC_vs_HistGB=(g.auc - base.auc).mean(), p_auc=pu))
S = pd.DataFrame(rows).sort_values("acc", ascending=False)
S.to_csv(os.path.join(RES, "v4_baselines_summary.csv"), index=False, encoding="utf-8")

# wang 单划分（与论文 E0 表同口径的校准）
df, X, y = p2_data.get_data()
tr, va, te = p2_data.split_wang(y, seed=0)
w = []
for name, (clf, scale) in B.make_models().items():
    acc, f1, auc, sr = B.evaluate(clf, scale, X[tr], y[tr], X[te], y[te])
    w.append(dict(model=name, split="wang_s0", acc=acc, f1=f1, auc=auc))
W = pd.DataFrame(w)
W.to_csv(os.path.join(RES, "v4_baselines_wang_check.csv"), index=False, encoding="utf-8")

pd.set_option("display.width", 220)
print("\n=== group_kfold 5x5（25 单元）===")
print(S.round(4).to_string(index=False))
print("\n=== wang 单划分校准 ===")
print(W.round(4).to_string(index=False))
