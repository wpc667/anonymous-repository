"""smoke_test.py — 冒烟测试：模型前向 + 参考状态 + 划分 + 指标。"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import pandas as pd
import torch
from p2_data import load_full, FEATURES, GROUPS
from p2_model import load_rules, LLMIBRNet, FlatBRB, ccr
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score

df = load_full(verbose=False)
print("data:", df.shape)
X = df[FEATURES].values.astype(np.float64)
y = df["target"].values

# 分层 70/15/15
rng = np.random.RandomState(0)
idx = rng.permutation(len(df))
n_tr = int(0.7 * len(df)); n_va = int(0.15 * len(df))
tr, va, te = idx[:n_tr], idx[n_tr:n_tr + n_va], idx[n_tr + n_va:]
print("split:", len(tr), len(va), len(te))

# 参考状态：全量 P10/P50/P90（Wang 口径）
refs = {f: np.percentile(X[:, i], [10, 50, 90]) for i, f in enumerate(FEATURES)}
groups, baseline, meta = load_rules()
for k in ["X1", "X2", "X3", "X4"]:
    groups[k].refs = torch.as_tensor(np.stack([refs[f] for f in groups[k].features]), dtype=torch.float64)

# 隶属度
memb = {k: groups[k].membership(torch.as_tensor(X[:, [FEATURES.index(f) for f in groups[k].features]]))
        for k in groups}

model = LLMIBRNet(groups)
pred, bel, ign = model.predict(memb)
pred_np = pred.numpy()
print("== LLM-IBRNet 先验未优化（全量） ==")
print("acc:", accuracy_score(y, pred_np))
print("macro-F1:", f1_score(y, pred_np, average="macro"))
print("pred dist:", np.bincount(pred_np, minlength=3), "| true dist:", np.bincount(y, minlength=3))
print("mean ignorance:", ign.mean().item())

# 多数类基线
print("== 多数类 ==", accuracy_score(y, np.zeros_like(y)))

# 原本 9 条 BRB（平铺，2 属性）
b9 = baseline
feats9 = ["x1_clicks_wk", "x2_tma"]
flat = FlatBRB(b9, feats9, refs)
X9 = df[feats9].values.astype(np.float64)
b9b, _ = flat.forward(torch.as_tensor(X9))
p9 = b9b.argmax(1).numpy()
print("== 原本 BRB 9 条（未优化，全量） ==")
print("acc:", accuracy_score(y, p9), "| macro-F1:", f1_score(y, p9, average="macro"))
print("pred dist:", np.bincount(p9, minlength=3))

# LLM-BRB 单库 108 条（平铺）
all_rules = meta["rules"]
flat108 = FlatBRB(all_rules, FEATURES, refs)
b108, _ = flat108.forward(torch.as_tensor(X))
p108 = b108.argmax(1).numpy()
print("== LLM-BRB 单库 108 条（未优化，全量） ==")
print("acc:", accuracy_score(y, p108), "| macro-F1:", f1_score(y, p108, average="macro"))
print("pred dist:", np.bincount(p108, minlength=3))
