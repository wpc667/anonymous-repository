# -*- coding: utf-8 -*-
"""p2_uci697_baselines.py — UCI 697 上的 6 个黑箱基线，划分与 p2_uci697.py 完全一致。

划分：StratifiedKFold(5, shuffle=True, random_state=seed)，seed ∈ {0..4}，fold ∈ {0..4}
      —— 与 `p2_uci697.py` 同一句 `skf.split(X, y)` 的同一 fold 序号，故可与 LLM 先验逐对配对。
特征：与 UCI 697 实验相同的 3 个连续量（2nd sem approved / grade / evaluations）。
输出（新增文件）：
  results/v3_uci697_baselines_raw.csv     6 模型 × 25 单元
  results/v3_uci697_baselines.csv         6 模型均值±sd + 与 LLM-Flat 的配对检验
"""
import os
import sys
import warnings

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import p2_baselines as B  # noqa: E402  复用模型构造与评估（含标准化）
import p2_uci697 as U  # noqa: E402

ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(os.path.dirname(ROOT), "data", "uci697.csv")
RES = os.path.join(ROOT, "results")


def main():
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    X = df[U.FEATS].to_numpy(float)
    y = df["Target"].map({"Dropout": 0, "Enrolled": 1, "Graduate": 2}).to_numpy()
    models = B.make_models()
    print("数据", X.shape, "| 模型", list(models))

    rows = []
    for seed in range(5):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        for fold, (tr, te) in enumerate(skf.split(X, y)):
            for name, (clf, scale) in models.items():
                acc, f1, auc, sr = B.evaluate(clf, scale, X[tr], y[tr], X[te], y[te])
                rows.append(dict(model=name, seed=seed, fold=fold, acc=acc, f1=f1, auc=auc,
                                 n_test=len(te)))
            print("  seed %d fold %d done" % (seed, fold), flush=True)

    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(RES, "v3_uci697_baselines_raw.csv"), index=False, encoding="utf-8")

    # 与 LLM-Flat 配对（同 seed 同 fold）
    llm = pd.read_csv(os.path.join(RES, "v3_uci697_raw.csv"))
    llm = llm[llm.prior == "llm"].set_index(["seed", "fold"])[["acc", "macroF1", "auc"]]
    llm.columns = ["acc", "f1", "auc"]

    out = []
    for name, g in raw.groupby("model"):
        g = g.set_index(["seed", "fold"])
        j = g.join(llm, rsuffix="_llm", how="inner")
        r = dict(model=name, n=len(j),
                 acc=j.acc.mean(), acc_sd=j.acc.std(ddof=1),
                 f1=j.f1.mean(), f1_sd=j.f1.std(ddof=1),
                 auc=j.auc.mean(), auc_sd=j.auc.std(ddof=1))
        for m in ("acc", "f1", "auc"):
            d = j[m] - j[m + "_llm"]
            t, p = stats.ttest_rel(j[m], j[m + "_llm"])
            r["d" + m.upper() + "_vs_LLM"] = d.mean()
            r["p_" + m] = p
            if m == "auc":
                sd = d.std(ddof=1)
                r["dz_auc"] = d.mean() / sd if sd > 0 else np.nan
        out.append(r)
    S = pd.DataFrame(out).sort_values("auc", ascending=False)
    # 追加 LLM 自身一行，便于同表对照
    S.to_csv(os.path.join(RES, "v3_uci697_baselines.csv"), index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n=== UCI 697 黑箱 vs LLM-Flat（25 配对单元）===")
    print(S.round(4).to_string(index=False))
    print("\nLLM-Flat 参照: ACC %.4f / F1 %.4f / AUC %.4f"
          % (llm.acc.mean(), llm.f1.mean(), llm.auc.mean()))


if __name__ == "__main__":
    main()
