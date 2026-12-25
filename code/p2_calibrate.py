"""p2_calibrate.py — paper2 决策层校准：风险分数 + 双阈值（替代裸 argmax）。

动机（诊断报告唯一已验证的大收益）：先验模型"排序准但判类漂"——AUC ~0.70 但
macro-F1 仅 ~0.42，M 类（轻度预警）几乎从不被预测（argmax 被 N/S 两类挤占）。
把"排序"与"判类"分开：用融合信念构造单调的风险分数，在验证集上搜索双阈值。

口径（指令阶段七）：
  风险分数 < t_low            -> 预测 Graduate（N, 0）
  t_low ≤ 风险分数 < t_high    -> 预测 Enrolled（M, 1）
  风险分数 ≥ t_high            -> 预测 Dropout（S, 2）
  阈值在验证集上按 macro-F1 网格搜索（t_low/t_high 各取验证集分数的 20 个分位点）。

[ASSUMPTION A-CAL-1] 风险分数函数。指令给出"熵或 max(β)"两个候选，但二者都不
  单调追踪风险：高置信的 Dropout 学生熵低、max(β) 高，会被误判为 Graduate。
  本实现提供三个变体并在 E3 中全部评估：
    - belief_weighted（默认）：s = w1·β_M + w2·β_S，(w1,w2) 与阈值一起在验证集
      搜索——对风险单调，且覆盖"熵/max(β) 无法区分高低置信"的缺陷；
    - entropy：s = H(β)/log 3（归一化熵）；
    - maxbeta：s = max(β)。
  结论以实验为准（见 REPORT_V2.md）；若熵/max(β) 变体确实更差，则作为该
  [ASSUMPTION] 的实验证据。

输入：验证/测试集融合信念 (B,3) 与标签
输出：校准参数 json（kind, w1, w2, t_low, t_high, val_macroF1）
依赖：numpy、sklearn（macro-F1）
"""
import json
import os

import numpy as np
from sklearn.metrics import f1_score

W1_GRID = [0.0, 0.25, 0.5, 0.75, 1.0]
W2_GRID = [0.5, 0.75, 1.0, 1.25, 1.5]
N_QUANTILES = 20


def risk_score(beliefs, kind="belief_weighted", w1=0.5, w2=1.0):
    """beliefs: (B,3) -> 风险分数 (B,)。分数越高越风险（S/Dropout 方向）。"""
    b = np.asarray(beliefs, dtype=np.float64)
    if kind == "belief_weighted":
        return w1 * b[:, 1] + w2 * b[:, 2]
    if kind == "entropy":
        p = np.clip(b, 1e-12, 1.0)
        h = -(p * np.log(p)).sum(1)
        return h / np.log(3.0)
    if kind == "maxbeta":
        return b.max(1)
    raise ValueError(f"未知风险分数类型: {kind}")


def apply_thresholds(scores, t_low, t_high):
    """双阈值判类：<t_low -> N(0)；[t_low,t_high) -> M(1)；>=t_high -> S(2)。"""
    s = np.asarray(scores, dtype=np.float64)
    return np.where(s >= t_high, 2, np.where(s >= t_low, 1, 0))


def search_thresholds(bel_val, y_val, kind="belief_weighted", n_q=N_QUANTILES):
    """验证集网格搜索 (w1,w2,t_low,t_high)，目标 macro-F1 最高。返回参数字典。"""
    bel_val = np.asarray(bel_val, dtype=np.float64)
    y_val = np.asarray(y_val)
    w_grid = ([(0.0, 0.0)] if kind != "belief_weighted"
              else [(a, b) for a in W1_GRID for b in W2_GRID])
    best = None
    for w1, w2 in w_grid:
        s = risk_score(bel_val, kind, w1, w2)
        cand = np.unique(np.quantile(s, np.linspace(0.02, 0.98, n_q)))
        for t_hi in cand:
            below = cand[cand < t_hi]
            for t_lo in (below if len(below) else [s.min() - 1e-9]):
                pred = apply_thresholds(s, t_lo, t_hi)
                f1 = f1_score(y_val, pred, average="macro")
                if best is None or f1 > best["val_macroF1"]:
                    best = {"kind": kind, "w1": w1, "w2": w2,
                            "t_low": float(t_lo), "t_high": float(t_hi),
                            "val_macroF1": float(f1)}
    return best


def save_params(params, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(params, f, ensure_ascii=False, indent=1)


def load_params(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)
