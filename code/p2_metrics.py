"""p2_metrics.py — paper2 指标层：分类指标、bootstrap CI、配对检验。

指标口径（创新方案 §5.2 + 指令阶段八）：
  - accuracy、macro-F1（三类等权，诊断报告显示 M 类被 argmax 挤占，故以 macro-F1
    为主指标）、macro OvR AUC、Cohen's κ；
  - 预警召回率 warn_recall = S 类（Dropout/重度预警）recall（教育场景"漏报"代价高）；
  - bootstrap 95% CI：对测试集做 1000 次有放回重采样（分层），报告 acc/macroF1/AUC
    的 CI；
  - 配对检验：paired t（scipy.stats.ttest_rel）与 Wilcoxon 符号秩
    （scipy.stats.wilcoxon）。**配对单位是 (fold, seed)**——同一折同一种子下两配置
    的指标之差，禁止跨折混算（指令执行约束）。

输入：y_true (N,)、pred (N,) 或 prob (N,3)
输出：metrics dict；CI dict；检验 dict
依赖：numpy、sklearn、scipy（仅 stats，不用 linalg）
"""
import json
import os

import numpy as np
from scipy import stats
from sklearn.metrics import (accuracy_score, cohen_kappa_score, confusion_matrix,
                             f1_score, recall_score, roc_auc_score)

CLASS_NAMES = {0: "N_Graduate", 1: "M_Enrolled", 2: "S_Dropout"}


def classification_metrics(y_true, prob, pred=None):
    """y_true: (N,)；prob: (N,3)；pred 缺省用 argmax。返回指标 dict。"""
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=np.float64)
    pred = prob.argmax(1) if pred is None else np.asarray(pred)
    out = {
        "acc": float(accuracy_score(y_true, pred)),
        "macroF1": float(f1_score(y_true, pred, average="macro")),
        "macroF1_weighted": float(f1_score(y_true, pred, average="weighted")),
        "cohen_kappa": float(cohen_kappa_score(y_true, pred)),
        "warn_recall_S": float(recall_score(y_true, pred, labels=[0, 1, 2],
                                            average=None)[2]),
    }
    per_class = recall_score(y_true, pred, labels=[0, 1, 2], average=None)
    out["recall_per_class"] = {CLASS_NAMES[i]: float(per_class[i]) for i in range(3)}
    try:
        out["auc"] = float(roc_auc_score(y_true, prob, multi_class="ovr", average="macro"))
    except ValueError:
        out["auc"] = float("nan")
    out["confusion_matrix"] = confusion_matrix(y_true, pred, labels=[0, 1, 2]).tolist()
    out["pred_dist"] = np.bincount(pred, minlength=3).tolist()
    out["true_dist"] = np.bincount(y_true, minlength=3).tolist()
    return out


def bootstrap_ci(y_true, prob, n=1000, seed=0, alpha=0.05):
    """分层 bootstrap 95% CI（acc / macroF1 / auc）。全向量化实现：
    - 重采样索引分块生成（每块 100 个重采样）；
    - macro-F1 用分块混淆矩阵批量计算；
    - macro OvR AUC 用 rankdata(axis=1) 的 Mann-Whitney 秩统计量批量计算
      （并列取值按平均秩，与 sklearn roc_auc_score 一致）。"""
    from scipy.stats import rankdata
    rng = np.random.RandomState(seed)
    y_true = np.asarray(y_true)
    prob = np.asarray(prob, dtype=np.float64)
    N = len(y_true)
    pred = prob.argmax(1)
    idx_by_class = [np.where(y_true == c)[0] for c in [0, 1, 2]]
    accs, f1s, aucs = [], [], []
    done = 0
    while done < n:
        m = min(100, n - done)
        # 分层重采样：每类各自有放回抽 m×|class| 个，再拼成 (m, N)
        idx = np.concatenate([rng.choice(ic, size=(m, len(ic)), replace=True)
                              for ic in idx_by_class], axis=1)
        yt = y_true[idx]                       # (m, N)
        pt = pred[idx]
        accs.append((pt == yt).mean(1))
        # macro-F1：分块混淆矩阵
        codes = yt * 3 + pt
        cm = np.stack([np.bincount(codes[i], minlength=9) for i in range(m)]).reshape(m, 3, 3)
        tp = np.diagonal(cm, axis1=1, axis2=2)
        fp = cm.sum(1) - tp                    # 列和 - tp
        fn = cm.sum(2) - tp                    # 行和 - tp
        den = 2 * tp + fp + fn
        f1 = np.where(den > 0, 2 * tp / np.where(den > 0, den, 1.0), 0.0)
        f1s.append(f1.mean(1))
        # macro OvR AUC：每类二分类 AUC 的 Mann-Whitney 计算
        pr = prob[idx]                         # (m, N, 3)
        auc_block = []
        for c in range(3):
            y01 = (yt == c).astype(np.float64)
            s = pr[:, :, c]
            r = rankdata(s, axis=1)            # 平均秩（1-based）
            npos = y01.sum(1)
            nneg = N - npos
            sum_pos = (r * y01).sum(1)
            with np.errstate(invalid="ignore", divide="ignore"):
                auc_c = np.where((npos > 0) & (nneg > 0),
                                 (sum_pos - npos * (npos + 1) / 2.0)
                                 / np.maximum(npos * nneg, 1.0), np.nan)
            auc_block.append(auc_c)
        aucs.append(np.nanmean(np.stack(auc_block, axis=1), axis=1))
        done += m
    out = {}
    for k, v in [("acc", np.concatenate(accs)), ("macroF1", np.concatenate(f1s)),
                 ("auc", np.concatenate(aucs))]:
        out[k] = {"mean": float(np.nanmean(v)),
                  "ci_low": float(np.nanquantile(v, alpha / 2)),
                  "ci_high": float(np.nanquantile(v, 1 - alpha / 2))}
    return out


def paired_tests(x, y, names=("x", "y")):
    """配对 t 检验 + Wilcoxon 符号秩检验。x,y: 等长配对数组（同折同种子）。"""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    d = x - y
    t_stat, t_p = stats.ttest_rel(x, y)
    try:
        w_stat, w_p = stats.wilcoxon(x, y)
    except ValueError:
        w_stat, w_p = float("nan"), float("nan")
    return {"pair": list(names), "n_pairs": int(len(x)),
            "mean_x": float(x.mean()), "mean_y": float(y.mean()),
            "mean_diff": float(d.mean()), "std_diff": float(d.std(ddof=1)) if len(x) > 1 else 0.0,
            "t_stat": float(t_stat), "t_p": float(t_p),
            "wilcoxon_stat": float(w_stat), "wilcoxon_p": float(w_p)}


def save_json(obj, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
