# -*- coding: utf-8 -*-
"""p2_interp_gpu.py — 可解释性实验的 GPU 内核（批量前向、mask 融合、计时）。

设计要点
--------
1. **全部批量**：任何"逐样本"循环都只出现在分块（chunk）维度上，块内是 (B,L) 或
   (B,K,L) 的整块张量运算；不存在"一个样本一次前向"的路径。
2. **与训练管线数值等价**：本模块的 `fuse()` 用 **npz 里已落盘的 α**（激活权重）做 ER /
   CCR，与 `p2_infer.er_with_ignorance`、`ccr_fuse` 同一公式；`Forwarder` 从原始特征重算
   α（三角隶属度 → 激活 → 融合），用于噪声/反事实/SHAP。两者都在 GPU 上跑 float64。
3. **mask 语义**：mask 为 (B,K,L) 的 0/1 张量，作用在已归一化的 α 上，**删掉规则后在
   剩余规则内重新归一化**（ER 的标准做法：w 必须满足 Σw=1）。全部规则被删时退化为
   均匀权重（无知模型），与 `er_with_ignorance` 的退化分支一致。
4. **计时**：每次前向后 `torch.cuda.synchronize()`，写入 `results/v6_gpu_timing.csv`。
"""
import glob
import json
import os
import time

import numpy as np
import torch

import p2_data
from p2_infer import er_with_ignorance, ccr_fuse

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DT = torch.float64
GROUPS = 4
G = 27                      # 每组规则数
_TIMING = []


def T(x):
    if isinstance(x, torch.Tensor):
        return x.to(device=DEV, dtype=DT)
    return torch.as_tensor(np.asarray(x), dtype=DT, device=DEV)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def timeit(stage, fn, *a, **k):
    """跑一次 fn 并记录 GPU 耗时（含同步）。"""
    sync()
    t0 = time.perf_counter()
    out = fn(*a, **k)
    sync()
    dt = time.perf_counter() - t0
    _TIMING.append(dict(stage=stage, ms=round(dt * 1000, 2)))
    return out, dt


def flush_timing(path, extra=None):
    import csv
    rows = []
    for r in _TIMING:
        row = dict(r)
        if extra:
            row.update(extra)
        rows.append(row)
    if not rows:
        return
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)


# ------------------------------------------------------------------ 结构

class Structure:
    """规则结构（只取张量，不参与计算）：flat 或 ibrnet。"""

    def __init__(self, kind, ruleset, refs):
        self.kind = kind
        self.refs_t = T(np.stack([refs[f] for f in p2_data.FEATURES]))      # (12,3)
        from p2_flat import FlatBRB
        if kind == "ibrnet":
            self.groups = {}
            for gi, k in enumerate(ruleset.groups):
                g = ruleset.groups[k]
                rules = g["rules"]
                feats = list(rules[0].antecedent.keys())
                levels = np.array([[r.antecedent[f] for f in feats] for r in rules])
                self.groups[gi] = dict(
                    cols=T(np.arange(3)[None, :] * 3 + levels),               # (27,3)
                    feat_cols=[p2_data.FEATURES.index(f) for f in feats],
                    levels=levels, feats=feats)
            self.contrib = T(ruleset_delta_contrib(ruleset))
        else:
            rules = ruleset.flat_rules() if ruleset.groups else ruleset.baseline
            m = FlatBRB(rules, refs, np.repeat(np.arange(4), 27) if ruleset.groups else None,
                        delta0=ruleset.delta_vector() if ruleset.groups else None)
            self.cols = T(m.feat_idx.numpy() * 3 + m.levels.numpy())          # (L,3)
            self.group_of = (np.repeat(np.arange(4), 27) if ruleset.groups else None)
            self.n_rules = len(rules)


def ruleset_delta_contrib(rs):
    from p2_ibrnet import DEFAULT_CONTRIB
    return DEFAULT_CONTRIB


def delta_matrix(delta, group_of, L, M=3):
    d = T(delta)
    if d.dim() == 1 and group_of is not None:
        if d.numel() % 3 == 0:
            d = d.view(-1, 3)
            d = d[T(group_of).long()]
    if d.dim() == 1:
        d = d.unsqueeze(0).expand(L, M)
    return d


# ------------------------------------------------------------------ 前向

def log_members_flat(X, refs_t):
    """X:(B,12) -> log 隶属度 (B,36)。"""
    from p2_interp_gpu import tri_memb
    ms = [tri_memb(X[:, i], refs_t[i]) for i in range(X.shape[1])]
    return torch.log(torch.cat(ms, 1).clamp(min=1e-300))


def tri_memb(x, refs):
    lo, mid, hi = refs[0], refs[1], refs[2]
    d1 = (mid - lo).clamp(min=1e-12)
    d2 = (hi - mid).clamp(min=1e-12)
    o0 = torch.where(x <= lo, torch.ones_like(x), torch.where(x < mid, (mid - x) / d1,
                                                             torch.zeros_like(x)))
    o1 = torch.where(x <= lo, torch.zeros_like(x),
                     torch.where(x < mid, (x - lo) / d1,
                                 torch.where(x < hi, (hi - x) / d2, torch.zeros_like(x))))
    o2 = torch.where(x >= hi, torch.ones_like(x), torch.where(x > mid, (x - mid) / d2,
                                                             torch.zeros_like(x)))
    return torch.stack([o0, o1, o2], 1)


def activation(log_memb, cols, theta, dbar):
    """α = θ·∏_i μ_i^{δ̄_i}，行归一化。
    用 one-hot 矩阵乘取列（CUDA 上 double 的 index_select 未实现，matmul 稳定支持）。"""
    B, C = log_memb.shape
    L, M = cols.shape
    n_cols = log_memb.shape[1]
    base_idx = torch.arange(n_cols, dtype=DT, device=log_memb.device).unsqueeze(0)  # (1,C')
    loga = None
    for i in range(M):
        oh = (cols[:, i].unsqueeze(1) == base_idx).to(DT)          # (L,C')
        col_vals = log_memb @ oh.t()                                # (B,L)
        term = col_vals * dbar[:, i].unsqueeze(0)
        loga = term if loga is None else loga + term
    w = theta.unsqueeze(0) * torch.exp(loga)
    s = w.sum(1, keepdim=True)
    return torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))


def forward_alpha(X, st, theta, delta, group_of=None):
    """X:(B,12) -> α (B,L)。flat / ibrnet 通用。"""
    if st.kind == "flat":
        L, M = st.cols.shape
        dmat = delta_matrix(delta, group_of, L, M)
        dbar = dmat / dmat.max(dim=1, keepdim=True).values.clamp(min=1e-12)
        lm = log_members_flat(X, st.refs_t)
        return activation(lm, st.cols, T(theta), dbar)
    ws = []
    for gi in range(GROUPS):
        g = st.groups[gi]
        Xg = X[:, g["feat_cols"]]
        lm = log_members_flat(Xg, st.refs_t[g["feat_cols"]])
        d = T(delta)[gi * 3:(gi + 1) * 3] if T(delta).numel() >= 12 else T(delta)
        dbar = (d / d.max().clamp(min=1e-12)).unsqueeze(0).expand(G, 3)
        ws.append(activation(lm, g["cols"], T(theta)[gi * G:(gi + 1) * G], dbar))
    return torch.cat(ws, 1)


def fuse(alpha, beta, kind, contrib=None, mask=None, chunk=None):
    """α (B,L) [+ mask (B,K,L) 或 (B,L)] -> probs (B,3) 或 (B,K,3)。"""
    if mask is not None and mask.dim() == 3:
        B, K, L = mask.shape
        w = alpha.unsqueeze(1) * mask                                  # (B,K,L)
        return _fuse_flat_batched(w.reshape(B * K, L), beta).reshape(B, K, 3)
    w = alpha if mask is None else alpha * mask
    if kind == "flat":
        return _fuse_flat_batched(w, beta)
    B = w.shape[0]
    outs = []
    for gi in range(GROUPS):
        wg = w[:, gi * G:(gi + 1) * G]
        s = wg.sum(1, keepdim=True)
        wg = torch.where(s > 1e-12, wg / s.clamp(min=1e-12),
                         torch.full_like(wg, 1.0 / G))
        outs.append(er_with_ignorance(wg, beta[gi * G:(gi + 1) * G]))
    bel, _ = ccr_fuse(outs, T(contrib) if contrib is not None else T([0.3, 0.4, 0.2, 0.1]))
    return bel


def _fuse_flat_batched(w, beta):
    s = w.sum(1, keepdim=True)
    n = w.shape[1]
    w = torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.full_like(w, 1.0 / n))
    bel, _ = er_with_ignorance(w, beta)
    return bel


# ------------------------------------------------------------------ 数据单元

class Unit:
    """一个 (config, seed, fold) 单元的落盘产物 + GPU 张量。"""

    def __init__(self, npz_path, ruleset, refs):
        d = np.load(npz_path, allow_pickle=True)
        self.path = npz_path
        self.alpha = T(d["activations"])
        self.beta = T(d["beta"])
        self.theta = T(d["theta"])
        self.delta = T(d["delta"])
        self.probs = T(d["probs"])
        self.labels = T(d["labels"]).long()
        self.test_idx = d["test_idx"]
        self.train_idx = d["train_idx"]
        self.val_idx = d["val_idx"]
        self.seed = int(d["seed"])
        self.fold = int(d["fold"])
        self.config = str(d["config"])
        try:
            meta = json.loads(self.config)
            self.meta = meta
            self.kind = meta.get("arch", "flat")
        except Exception:
            meta = {}
            self.meta = {}
            self.kind = "ibrnet" if "ibrnet" in self.config else "flat"
        self.contrib = T(d["contrib"]) if d["contrib"].size else None
        self.st = Structure(self.kind, ruleset, refs)
        self.n_rules = self.alpha.shape[1]

    def forward(self, X):
        a = forward_alpha(X, self.st, self.theta, self.delta,
                          group_of=getattr(self.st, "group_of", None))
        return fuse(a, self.beta, self.kind, self.contrib), a

    def fuse_mask(self, mask, alpha=None):
        a = self.alpha if alpha is None else alpha
        return fuse(a, self.beta, self.kind, self.contrib, mask=mask)


def build_refs(X, tr_idx):
    from p2_infer import reference_states
    r = reference_states(X, tr_idx, (10, 50, 90))
    return {p2_data.FEATURES[i]: r[i] for i in range(len(p2_data.FEATURES))}


def load_data():
    df, X, y = p2_data.get_data()
    return df, X, y


def ruleset_for(source, seed=42):
    from p2_rules import load_package
    if source == "llm":
        rs, _, _ = load_package()
        return rs
    if source == "uniform":
        rs, _, _ = load_package()
        return rs.uniform_beliefs()
    if source == "expert":
        _, rs, _ = load_package()
        return rs
    if source == "random":
        from p2_rules import RuleSet
        return RuleSet.load(os.path.join(ROOT, "data", "p2_rules_random_%d.json" % seed))
    raise ValueError(source)


def discover(config_prefix, base="results/E1"):
    """返回符合前缀的 npz 路径列表（按 seed/fold 排序）。"""
    ps = glob.glob(os.path.join(ROOT, base, config_prefix + "*", "predictions.npz"))
    return sorted(ps)
