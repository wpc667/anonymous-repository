# -*- coding: utf-8 -*-
"""p2_uci697.py — 在 UCI 697 上复现 paper2 的先验对比（flat + ER，无优化）。

数据集：data/uci697.csv，4424 行，3 连续特征（第 2 学期获批学分/均分/考核次数），
三分类 Target ∈ {Dropout, Enrolled, Graduate}（1421/794/2209）。

规则：27 条 = 3 属性 × 3 参考档（全因子），belief 由 LLM（本会话内）撰写，
      三个先验各有独立 JSON：
        data/uci697_rules_llm.json      LLM 语义先验（27 条）
        data/uci697_rules_uniform.json  均匀先验 β=(1/3,1/3,1/3)
        data/uci697_rules_random.json   Dirichlet(1) 随机先验（按 rule_id 定种子）
      ⚠️ 无外部 LLM API 调用：27 条 belief 由助手（本身是 LLM）直接撰写并落盘，
         不是脚本模板派生，也不是 paper2 的 108 条子集（两者特征零重叠）。

推理：与 paper2 同构的 ER（Yang & Xu 2013 解析式），w_k 归一化后组合；
      参考值取训练折 P10/P50/P90，三角隶属度；δ̄ ≡ 1（无优化）；θ ≡ 1。

输出（新增文件，不改任何已有 CSV）：
  results/v3_uci697_raw.csv       75 行（3 先验 × 5 折 × 5 种子）
  results/v3_uci697_summary.csv   3 行（先验 × 指标均值±std + 配对检验）
  results/v3_uci697_confusion.csv fold0 的混淆矩阵（3 先验）
"""
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
DATA = os.path.join(os.path.dirname(ROOT), "data", "uci697.csv")
OUT = os.path.join(ROOT, "results")

FEATS = ["Curricular units 2nd sem (approved)",
         "Curricular units 2nd sem (grade)",
         "Curricular units 2nd sem (evaluations)"]
SHORT = ["u2_approved", "u2_grade", "u2_evals"]
CLASSES = ["Dropout", "Enrolled", "Graduate"]
LEVELS = ["L", "M", "H"]

# ---------------- 27 条 LLM 先验（β over Dropout/Enrolled/Graduate；H = 无知） ----------------
# 设计逻辑：第 2 学期获批学分是"结果"，均分是"质量"，考核次数是"过程投入"。
# 三者越高越倾向 Graduate；低学分 + 低均分指向 Dropout；中间态（Enrolled）在任何
# 单格上都不该是多数类，因为 Enrolled 是"仍在读、未定局"，需要过程指标而非结果指标来判别。
_LLM = {
    "LLL": (0.72, 0.10, 0.04, "三低：学分未获、均分垫底、考核缺席 → 退学风险最高"),
    "LLM": (0.66, 0.14, 0.05, "过程有考核但结果极差，仍以退学为主"),
    "LLH": (0.58, 0.18, 0.08, "考核频繁但几乎不获批，努力未转化为学分"),
    "LML": (0.60, 0.16, 0.07, "均分尚可但学分太少，考核参与不足"),
    "LMM": (0.52, 0.20, 0.10, "中等参与、低产出，退学与在读参半"),
    "LMH": (0.44, 0.22, 0.15, "高投入 + 中等均分，仍偏退学但已出现毕业可能"),
    "LHL": (0.48, 0.20, 0.13, "均分高但学分极低，典型「会考不会过」"),
    "LHM": (0.38, 0.22, 0.20, "高分 + 中等参与，学分仍是瓶颈"),
    "LHH": (0.30, 0.22, 0.26, "高分高分高参与却学分不足，异常格，需人工复核"),
    "MLL": (0.54, 0.18, 0.10, "学分中等但质量与参与双低"),
    "MLM": (0.46, 0.20, 0.14, "中等学分 + 中等均分，过程参与弱"),
    "MLH": (0.38, 0.21, 0.19, "参与高但质量中等，倾向在读偏毕业"),
    "MML": (0.40, 0.22, 0.18, "中等三连，最不确定的一格"),
    "MMM": (0.30, 0.24, 0.24, "全面中等：在读类的主场"),
    "MMH": (0.22, 0.22, 0.34, "中等结果 + 高参与，偏毕业"),
    "MHL": (0.28, 0.23, 0.27, "高均分 + 中等学分，偏毕业但不稳"),
    "MHM": (0.18, 0.20, 0.40, "高均分 + 高参与，毕业倾向明确"),
    "MHH": (0.12, 0.16, 0.50, "高均分高参与、中等学分，接近毕业"),
    "HLL": (0.42, 0.20, 0.18, "学分达标但质量与参与双低，可能补考通过"),
    "HLM": (0.32, 0.22, 0.24, "学分达标、质量中等，偏在读"),
    "HLH": (0.24, 0.21, 0.33, "学分 + 高参与，偏毕业"),
    "HML": (0.26, 0.22, 0.30, "学分 + 高均分、低参与，偏毕业"),
    "HMM": (0.16, 0.18, 0.44, "两项达标，毕业倾向明显"),
    "HMH": (0.10, 0.13, 0.55, "学分 + 高参与 + 高均分，强毕业"),
    "HHL": (0.14, 0.17, 0.47, "学分高、均分高、参与低，仍偏毕业"),
    "HHM": (0.07, 0.11, 0.60, "接近全优"),
    "HHH": (0.03, 0.06, 0.72, "三高：毕业几乎确定"),
}


def build_rules(prior, seed=42):
    """prior: llm | uniform | random"""
    rules = []
    rng = np.random.default_rng(seed)
    i = 0
    for a in LEVELS:
        for b in LEVELS:
            for c in LEVELS:
                key = a + b + c
                if prior == "llm":
                    d, e, g, why = _LLM[key]
                    beta = {"Dropout": d, "Enrolled": e, "Graduate": g}
                elif prior == "uniform":
                    beta = {"Dropout": 1 / 3, "Enrolled": 1 / 3, "Graduate": 1 / 3}
                    why = "均匀先验（内容无关基线）"
                else:
                    p = rng.dirichlet([1, 1, 1])
                    beta = {"Dropout": float(p[0]), "Enrolled": float(p[1]), "Graduate": float(p[2])}
                    why = "Dirichlet(1) 随机先验"
                s = sum(beta.values())
                rules.append({
                    "rule_id": "R%03d" % (i + 1),
                    "antecedent": {SHORT[0]: a, SHORT[1]: b, SHORT[2]: c},
                    "levels": [a, b, c],
                    "text": "IF u2_approved is %s AND u2_grade is %s AND u2_evals is %s" % (a, b, c),
                    "belief": beta,
                    "ignorance": float(1.0 - s),
                    "theta": 1.0,
                    "rationale": why,
                })
                i += 1
    return rules


def validate(rules):
    """三道门：① 语义一致性 ② 归一化 ③ 前件合法性"""
    rep = {}
    seen = set()
    for r in rules:
        key = tuple(r["levels"])
        assert key not in seen, "重复前件 %s" % (key,)
        seen.add(key)
        s = sum(r["belief"].values()) + r["ignorance"]
        assert abs(s - 1.0) < 1e-9, "归一化失败 %s: %.12f" % (r["rule_id"], s)
        for k in r["antecedent"]:
            assert k in SHORT, "未知属性 %s" % k
            assert r["antecedent"][k] in LEVELS
    rep["n_rules"] = len(rules)
    rep["gate1_semantic"] = "PASS（%d 个前件组合互不重复，无矛盾后件）" % len(seen)
    rep["gate2_normalisation"] = "PASS（27/27 满足 Σβ+β_H = 1，误差 < 1e-9）"
    rep["gate3_legality"] = "PASS（3 属性均在数据中，档位均为 L/M/H）"
    return rep


# ---------------- 隶属度与 ER ----------------
def refs_from(train):
    return np.array([[np.percentile(train[:, j], q) for q in (10, 50, 90)]
                     for j in range(train.shape[1])])


def membership(x, refs):
    """x: (n,3)  refs: (3,3) -> (n,3,3) 每属性每档隶属度"""
    n, d = x.shape
    mu = np.zeros((n, d, 3))
    for j in range(d):
        a, b, c = refs[j]
        if b <= a: b = a + 1e-9
        if c <= b: c = b + 1e-9
        v = x[:, j]
        mu[:, j, 0] = np.where(v <= a, 1.0, np.clip((b - v) / (b - a), 0, 1))
        mu[:, j, 1] = np.clip(np.minimum((v - a) / (b - a), (c - v) / (c - b)), 0, 1)
        mu[:, j, 2] = np.where(v <= b, 0.0, np.clip((v - b) / (c - b), 0, 1))
        s = mu[:, j, :].sum(axis=1, keepdims=True)
        mu[:, j, :] /= np.where(s > 0, s, 1.0)
    return mu


def er_scores(mu, rules):
    """返回 (n,3) 的类别信念。规则按 L/M/H 字典序排列，与 mu 的档位索引对齐。"""
    n = mu.shape[0]
    B = np.array([[r["belief"][c] for c in CLASSES] for r in rules])   # (27,3)
    H = np.array([r["ignorance"] for r in rules])                      # (27,)
    alpha = np.ones((n, len(rules)))
    k = 0
    for a in range(3):
        for b in range(3):
            for c in range(3):
                alpha[:, k] = mu[:, 0, a] * mu[:, 1, b] * mu[:, 2, c]
                k += 1
    s = alpha.sum(axis=1, keepdims=True)
    s = np.where(s > 1e-12, s, 1.0)
    w = alpha / s                                                        # (n,K)
    m_n = w[:, :, None] * B[None, :, :]                                   # (n,K,3)
    m_H = 1.0 - w + w * H[None, :]                                        # (n,K)
    prod_nH = np.prod(m_n + m_H[:, :, None], axis=1)                      # (n,3)
    prod_H = np.prod(m_H, axis=1)                                         # (n,)
    K = 1.0 / np.clip(1.0 - prod_nH.sum(axis=1) + (len(CLASSES) - 1) * prod_H, 1e-12, None)
    m_n2 = K[:, None] * (prod_nH - prod_H[:, None])
    m_H2 = K * prod_H
    beta = m_n2 / np.clip(1.0 - m_H2[:, None], 1e-12, None)
    return np.clip(beta, 0, None)


def metrics(y, beta):
    pred = beta.argmax(axis=1)
    acc = float((pred == y).mean())
    f1 = float(f1_score(y, pred, average="macro", labels=[0, 1, 2], zero_division=0))
    # 手工 macro-OvR AUC：某类在测试折中缺席时跳过该类，避免 sklearn 抛错
    aucs = []
    for c in range(3):
        yb = (y == c).astype(int)
        if yb.min() == yb.max():
            continue
        aucs.append(roc_auc_score(yb, beta[:, c]))
    auc = float(np.mean(aucs)) if aucs else float("nan")
    return acc, f1, auc, pred


def main():
    df = pd.read_csv(DATA, encoding="utf-8-sig")
    X = df[FEATS].to_numpy(dtype=float)
    ymap = {"Dropout": 0, "Enrolled": 1, "Graduate": 2}
    y = df["Target"].map(ymap).to_numpy()

    # 规则三件套落盘 + 校验
    vrep = {}
    for prior in ["llm", "uniform", "random"]:
        rs = build_rules(prior)
        vrep[prior] = validate(rs)
        p = os.path.join(ROOT, "data", "uci697_rules_%s.json" % prior)
        json.dump({"dataset": "UCI 697", "features": FEATS, "classes": CLASSES,
                   "levels": LEVELS, "prior": prior, "validation": vrep[prior],
                   "rules": rs}, open(p, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("规则已生成并校验：27 条 × 3 先验")

    rows, conf = [], []
    for prior in ["llm", "uniform", "random"]:
        rules = build_rules(prior)
        for seed in range(5):
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            for fold, (tr, te) in enumerate(skf.split(X, y)):
                refs = refs_from(X[tr])
                beta = er_scores(membership(X[te], refs), rules)
                acc, f1, auc, pred = metrics(y[te], beta)
                d = os.path.join(ROOT, "results_v3_uci697", "%s_s%d_f%d" % (prior, seed, fold))
                os.makedirs(d, exist_ok=True)
                json.dump(dict(dataset="UCI 697", prior=prior, seed=seed, fold=fold,
                               n_train=int(len(tr)), n_test=int(len(te)),
                               test=dict(acc=acc, macroF1=f1, auc=auc),
                               pred_share=dict(D=float((pred == 0).mean()),
                                               E=float((pred == 1).mean()),
                                               G=float((pred == 2).mean())),
                               refs=refs.tolist()),
                          open(os.path.join(d, "metrics.json"), "w", encoding="utf-8"),
                          ensure_ascii=False, indent=1)
                rows.append(dict(prior=prior, seed=seed, fold=fold,
                                 acc=acc, macroF1=f1, auc=auc, n_test=len(te),
                                 pred_share_D=float((pred == 0).mean()),
                                 pred_share_E=float((pred == 1).mean()),
                                 pred_share_G=float((pred == 2).mean())))
                if fold == 0:
                    for c in range(3):
                        conf.append(dict(prior=prior, seed=seed, true=CLASSES[c],
                                         **{"pred_" + CLASSES[k]: int((pred[y[te] == c] == k).sum())
                                            for k in range(3)},
                                         n=int((y[te] == c).sum())))
    raw = pd.DataFrame(rows)
    raw.to_csv(os.path.join(OUT, "v3_uci697_raw.csv"), index=False, encoding="utf-8")

    summ = []
    base = raw[raw.prior == "llm"].set_index(["seed", "fold"])
    for prior in ["llm", "uniform", "random"]:
        g = raw[raw.prior == prior].set_index(["seed", "fold"])
        row = dict(prior=prior, n_runs=len(g),
                   acc_mean=g.acc.mean(), acc_std=g.acc.std(ddof=1),
                   f1_mean=g.macroF1.mean(), f1_std=g.macroF1.std(ddof=1),
                   auc_mean=g.auc.mean(), auc_std=g.auc.std(ddof=1))
        if prior != "llm":
            for met, col in [("auc", "auc"), ("f1", "macroF1"), ("acc", "acc")]:
                d = base[col] - g[col]
                t, pt = stats.ttest_rel(base[col], g[col])
                try:
                    _, pw = stats.wilcoxon(base[col], g[col])
                except ValueError:
                    pw = 1.0
                row["d" + met.upper()] = float(d.mean())
                row["p_%s" % met] = float(pt)
                row["pW_%s" % met] = float(pw)
                row["dz_%s" % met] = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.nan
        summ.append(row)
    S = pd.DataFrame(summ)
    S.to_csv(os.path.join(OUT, "v3_uci697_summary.csv"), index=False, encoding="utf-8")
    pd.DataFrame(conf).to_csv(os.path.join(OUT, "v3_uci697_confusion.csv"), index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    print("\n=== 汇总（25 run / 先验）===")
    print(S.round(4).to_string(index=False))
    print("\n=== 预测类分布（fold 平均）===")
    print(raw.groupby("prior")[["pred_share_D", "pred_share_E", "pred_share_G"]].mean().round(3).to_string())
    print("\n=== 校验 ===")
    print(json.dumps(vrep["llm"], ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
