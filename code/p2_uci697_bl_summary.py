# -*- coding: utf-8 -*-
"""p2_uci697_bl_summary.py — 从已落盘的 150-run 黑箱基线与 25-run LLM 先验
（同一 5 折 × 5 种子划分）生成聚合汇总表。

只读输入：
  results/v3_uci697_baselines_raw.csv   6 模型 × 25 run（model,seed,fold,acc,f1,auc）
  results/v3_uci697_raw.csv             llm/uniform/random × 25 run
输出（新文件，不覆盖已有 CSV）：
  results/v3_uci697_baselines_summary.csv
"""
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
R = os.path.join(ROOT, "results")

bl = pd.read_csv(os.path.join(R, "v3_uci697_baselines_raw.csv"))
prior = pd.read_csv(os.path.join(R, "v3_uci697_raw.csv"))
llm = prior[prior.prior == "llm"].set_index(["seed", "fold"])

rows = []
for model, g in bl.groupby("model"):
    g = g.set_index(["seed", "fold"]).loc[llm.index]      # 与 LLM 逐 (seed, fold) 配对
    assert not g.isna().any().any(), "%s: 划分与 LLM 不一致" % model
    d_acc = g.acc.values - llm.acc.values
    d_f1 = g.f1.values - llm.macroF1.values
    d_auc = g.auc.values - llm.auc.values
    t_acc, p_acc = stats.ttest_rel(g.acc.values, llm.acc.values)
    t_f1, p_f1 = stats.ttest_rel(g.f1.values, llm.macroF1.values)
    t_auc, p_auc = stats.ttest_rel(g.auc.values, llm.auc.values)
    rows.append(dict(
        model=model, n=len(g),
        acc=g.acc.mean(), acc_sd=g.acc.std(ddof=1),
        f1=g.f1.mean(), f1_sd=g.f1.std(ddof=1),
        auc=g.auc.mean(), auc_sd=g.auc.std(ddof=1),
        dACC_vs_LLM=d_acc.mean(), p_acc=p_acc, dz_acc=d_acc.mean() / d_acc.std(ddof=1),
        dF1_vs_LLM=d_f1.mean(), p_f1=p_f1, dz_f1=d_f1.mean() / d_f1.std(ddof=1),
        dAUC_vs_LLM=d_auc.mean(), p_auc=p_auc, dz_auc=d_auc.mean() / d_auc.std(ddof=1),
    ))

out = pd.DataFrame(rows).sort_values("auc", ascending=False)
p_out = os.path.join(R, "v3_uci697_baselines_summary.csv")
out.to_csv(p_out, index=False)
print("saved", p_out)
pd.set_option("display.width", 200)
print(out.round(4).to_string(index=False))
