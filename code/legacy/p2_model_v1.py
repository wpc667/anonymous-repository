"""p2_model.py — paper2 独立模型层：LLM-IBRNet 分层推理（层内 ER + 层间 CCR）。

与用户包报告 §6 的口径对应：
- 层内：每个 MBRB（4 组 × 27 条规则）用 Yang & Xu (2002) 解析 ER 融合；
  激活权重 w_k = θ_k·α_k / Σ_j θ_j·α_j，α_k = Π_i α_{i,k}^{δ̄_i}（δ̄ 为组内归一化属性权重）。
- 层间：CCR 串联组合（不要求独立）：
  有效证据量 e_j = w_j·(1 − β_D,j)；信念按 e_j 加权平均；
  无知度 β_D = 加权平均 β_D + γ·dispersion（子模型间分歧转无知度）。
- 贡献权重 w_j 初值 成绩.40 / 行为.30 / 资源.20 / 互动.10，随数据微调。

ER 数学与 brb/core.py 同源（对数域稳定化），此处额外返回无知度供 CCR 使用。
平铺 BRB（单库 108 条 / 原本 9 条专家表）直接走同一 ER，不走 CCR。
"""
import json
import os

import numpy as np
import torch

torch.set_num_threads(4)

STATES = ["N", "M", "S"]
HERE = os.path.dirname(os.path.abspath(__file__))


def triangular_membership(x, refs):
    """三角隶属度：x 对 refs（升序 3 档）的隶属度，(B, 3)，每行和为 1（两端饱和）。"""
    x = torch.as_tensor(x, dtype=torch.float64)
    refs = torch.as_tensor(refs, dtype=torch.float64)
    out = torch.zeros(x.shape[0], 3, dtype=torch.float64)
    lo, mid, hi = refs[0], refs[1], refs[2]
    d1 = (mid - lo).clamp(min=1e-12)
    d2 = (hi - mid).clamp(min=1e-12)
    # 低档
    out[:, 0] = torch.where(x <= lo, 1.0, torch.where(x < mid, (mid - x) / d1, 0.0))
    # 中档
    out[:, 1] = torch.where(x <= lo, 0.0,
                            torch.where(x < mid, (x - lo) / d1,
                                        torch.where(x < hi, (hi - x) / d2, 0.0)))
    # 高档
    out[:, 2] = torch.where(x >= hi, 1.0, torch.where(x > mid, (x - mid) / d2, 0.0))
    return out


def er_with_ignorance(w, beta):
    """解析 ER（对数域）。w:(B,L) 归一化激活权重；beta:(L,3) 规则信念（Σβ<=1，差额为无知度）。
    返回 (beliefs (B,3) 归一化, ignorance (B,))。"""
    N = 3
    eps = torch.finfo(torch.float64).tiny
    m_n = w.unsqueeze(2) * beta.unsqueeze(0)                    # (B,L,3)
    m_H = (1.0 - w * beta.sum(1).unsqueeze(0)).clamp(min=0.0)   # (B,L)
    logP = torch.log((m_n + m_H.unsqueeze(2)).clamp(min=eps)).sum(1)   # (B,3)
    logH = torch.log(m_H.clamp(min=eps)).sum(1).unsqueeze(1)           # (B,1)
    logM = logP.max(1, keepdim=True).values
    S = ((logP - logM).exp().sum(1, keepdim=True) - (N - 1) * (logH - logM).exp())
    log_K = -logM - torch.log(S.clamp(min=eps))
    mbar_n = (torch.exp(log_K + logP) - torch.exp(log_K + logH)).clamp(min=0.0)
    mbar_H = torch.exp(log_K + logH).clamp(0.0, 1.0)
    out = mbar_n / (1.0 - mbar_H).clamp(min=eps)
    ssum = out.sum(1, keepdim=True)
    out = torch.where(ssum > 1e-12, out / ssum.clamp(min=1e-12), torch.full_like(out, 1.0 / N))
    return out, mbar_H.squeeze(1)


class MBRB:
    """一个属性组的微观规则库（27 条 = 3 指标 × 3 级全组合）。"""

    def __init__(self, rules, feature_names, refs=None):
        """rules: llm_rules.json 中该组的规则 list；refs: {feature: (L,M,H)}（可后置）。"""
        self.features = list(feature_names)
        if refs is not None:
            self.refs = torch.as_tensor(np.stack([refs[f] for f in self.features]),
                                        dtype=torch.float64)                    # (3, 3)
        else:
            self.refs = None
        self.theta = torch.tensor([r["theta"] for r in rules], dtype=torch.float64)
        self.beta = torch.tensor([[r["belief"][s] for s in STATES] for r in rules],
                                 dtype=torch.float64)                        # (27, 3)
        self.beta_D = torch.tensor([r["ignorance"] for r in rules], dtype=torch.float64)
        # 规则前件对应的档位组合 (27, 3)
        self.levels = torch.tensor([[r["antecedent"][f] for f in self.features] for r in rules],
                                   dtype=torch.long)
        self.delta0 = None  # 由 prior_config 注入

    def membership(self, X):
        """X:(B,3) 原始量纲 -> 每指标三角隶属 (B, 3指标, 3档)。"""
        cols = [triangular_membership(X[:, i], self.refs[i]) for i in range(3)]
        return torch.stack(cols, dim=1)                                # (B, 3, 3)

    def activation(self, memb, theta, delta):
        """memb:(B,3,3) -> w:(B,27)。α_k = Π_i α_{i,level}^{δ̄_i}，δ̄ 组内归一到 max=1。"""
        dbar = delta / delta.max().clamp(min=1e-12)
        # 每条规则的激活度：Π_i memb[b, i, level_{k,i}]^{dbar_i}
        a = memb[:, torch.arange(3).unsqueeze(1), self.levels.T]       # (B, 3指标, 27)
        loga = (torch.log(a.clamp(min=1e-300)) * dbar.view(1, 3, 1)).sum(1)  # (B, 27)
        ar = torch.exp(loga)
        w = theta.unsqueeze(0) * ar
        s = w.sum(1, keepdim=True)
        return torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))

    def forward(self, memb, theta=None, delta=None, beta=None):
        theta = self.theta if theta is None else theta
        delta = self.delta0 if delta is None else delta
        beta = self.beta if beta is None else beta
        w = self.activation(memb, theta, delta)
        b, mH = er_with_ignorance(w, beta)
        return b, mH                                                # (B,3), (B,)


def load_rules(path=None):
    """读取 llm_rules.json，返回 (groups, baseline_brb, meta)。
    groups: {"X1": MBRB, ...}；baseline_brb: 原本 9 条专家表（2 属性平铺）。"""
    path = path or os.path.join(HERE, "..", "data", "llm_rules.json")
    d = json.load(open(path, encoding="utf-8"))
    feats = {
        "X₁ 行为投入组": ["x1_clicks_wk", "x1_active_wk", "x1_coverage"],
        "X₂ 学业成绩组": ["x2_score", "x2_tma", "x2_rank"],
        "X₃ 资源使用组": ["x3_content", "x3_resource", "x3_revisit"],
        "X₄ 社交互动组": ["x4_forum", "x4_forum_ratio", "x4_forum_days"],
    }
    deltas = d["prior_config"]
    groups = {}
    for gname, rules in {"X1": [], "X2": [], "X3": [], "X4": []}.items():
        pass
    # 按 group 字段分拣
    by_group = {}
    for r in d["rules"]:
        by_group.setdefault(r["group"], []).append(r)
    keymap = {"X₁ 行为投入组": "X1", "X₂ 学业成绩组": "X2",
              "X₃ 资源使用组": "X3", "X₄ 社交互动组": "X4"}
    for gname, rules in by_group.items():
        k = keymap[gname]
        m = MBRB(rules, feats[gname], None)
        m.delta0 = torch.tensor([deltas[gname]["delta"][f] for f in feats[gname]],
                                dtype=torch.float64)
        groups[k] = m
    return groups, d["baseline_brb"], d


class FlatBRB:
    """平铺 BRB：每条规则可带自己的前件属性子集（9 条专家表 2 属性 / 108 条单库各 3 属性）。

    rules: llm_rules.json 规则 list（antecedent 为 {feature: level} 字典）；
    refs: {feature: (L,M,H)}；delta: (L,M) 逐规则属性权重或标量向量（广播）。
    """

    def __init__(self, rules, refs, delta=None):
        self.rules = rules
        self.feature_lists = [list(r["antecedent"].keys()) for r in rules]
        self.M = len(self.feature_lists[0])
        assert all(len(f) == self.M for f in self.feature_lists), "平铺模型要求规则属性数一致"
        self.theta = torch.tensor([r["theta"] for r in rules], dtype=torch.float64)
        self.beta = torch.tensor([[r["belief"][s] for s in STATES] for r in rules],
                                 dtype=torch.float64)
        self.levels = torch.tensor([[r["antecedent"][f] for f in self.feature_lists[i]]
                                    for i, r in enumerate(rules)], dtype=torch.long)  # (L,M)
        self.refs = refs
        if delta is None:
            self.delta = torch.ones(len(rules), self.M, dtype=torch.float64)
        else:
            d = torch.as_tensor(delta, dtype=torch.float64)
            self.delta = d if d.dim() == 2 else d.unsqueeze(0).expand(len(rules), self.M)

    def forward(self, X, theta=None, delta=None, beta=None):
        """X:(B,12) 全特征原始量纲（按 FEATURES 顺序取列）。返回 (beliefs (B,3), ign (B,))。"""
        from p2_data import FEATURES
        theta = self.theta if theta is None else theta
        beta = self.beta if beta is None else beta
        delta = self.delta if delta is None else delta
        L, M = self.theta.numel(), self.M
        if delta.dim() == 1:
            delta = delta.unsqueeze(0).expand(L, M)
        col = {f: i for i, f in enumerate(FEATURES)}
        # 每个特征的隶属度 (B, 3)
        all_feats = sorted({f for fl in self.feature_lists for f in fl})
        memb = {f: triangular_membership(X[:, col[f]],
                                         torch.as_tensor(self.refs[f], dtype=torch.float64))
                for f in all_feats}
        # 规则 k 对属性 i 的隶属度: (B, L)
        a = torch.stack([torch.stack([memb[self.feature_lists[k][i]][:, self.levels[k, i]]
                                      for k in range(L)], dim=1) for i in range(M)], dim=1)  # (B,M,L)
        dbar = delta / delta.max(dim=1, keepdim=True).values.clamp(min=1e-12)               # (L,M)
        loga = (torch.log(a.clamp(min=1e-300)) * dbar.t().unsqueeze(0)).sum(1)              # (B,L)
        w = theta.unsqueeze(0) * torch.exp(loga)
        s = w.sum(1, keepdim=True)
        w = torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))
        b, mH = er_with_ignorance(w, beta)
        return b, mH


def ccr(group_out, contrib, gamma=1.0):
    """CCR 串联组合。group_out: list of (beliefs (B,3), ignorance (B,))；contrib: (4,) 贡献权重。
    返回 (beliefs (B,3), ignorance (B,))。"""
    B = group_out[0][0].shape[0]
    bels = torch.stack([g[0] for g in group_out], dim=1)             # (B, 4, 3)
    igns = torch.stack([g[1] for g in group_out], dim=1)             # (B, 4)
    w = contrib / contrib.sum()                                      # (4,)
    e = w.unsqueeze(0) * (1.0 - igns)                                # (B, 4) 有效证据量
    e = e / e.sum(1, keepdim=True).clamp(min=1e-12)
    bel = (e.unsqueeze(2) * bels).sum(1)                             # (B, 3)
    ign = (e * igns).sum(1)                                          # (B,)
    if gamma > 0:
        # 分歧转无知度：各组信念分布的加权平均绝对偏差
        disp = (e.unsqueeze(2) * (bels - bel.unsqueeze(1)).abs()).sum(2).sum(1)
        ign = ign + gamma * disp
    bel = bel / bel.sum(1, keepdim=True).clamp(min=1e-12)
    return bel, ign.clamp(0.0, 1.0)


class LLMIBRNet:
    """完整分层模型：4 个 MBRB + CCR。params 可优化子集：theta(108), delta(12),
    beta(108,3), contrib(4)。

    gamma: CCR 分歧转无知度的权重（报告未给值；实测对预测无影响——信念终会归一化，
    仅改变无知度报告值），默认 0。"""

    def __init__(self, groups, contrib0=None, gamma=0.0):
        self.groups = groups
        self.contrib0 = (torch.tensor([0.30, 0.40, 0.20, 0.10]) if contrib0 is None
                         else torch.as_tensor(contrib0, dtype=torch.float64))  # 行为/成绩/资源/互动
        self.gamma = gamma
        # 参数打包顺序：theta(108) delta(12) beta(324) contrib(4)
        self.theta0 = torch.cat([groups[k].theta for k in ["X1", "X2", "X3", "X4"]])
        self.delta0 = torch.cat([groups[k].delta0 for k in ["X1", "X2", "X3", "X4"]])
        self.beta0 = torch.cat([groups[k].beta for k in ["X1", "X2", "X3", "X4"]], dim=0)
        self.n_theta, self.n_delta = 108, 12

    def unpack(self, z):
        z = torch.as_tensor(z, dtype=torch.float64)
        theta = z[:108]
        delta = z[108:120]
        beta = z[120:444].reshape(108, 3).clamp(0.0, 1.0)
        contrib = z[444:448]
        return theta, delta, beta, contrib

    def forward(self, membs, z=None):
        """membs: {"X1": (B,3,3), ...}；z: 参数向量（None 用先验）。"""
        if z is None:
            theta, delta, beta, contrib = self.theta0, self.delta0, self.beta0, self.contrib0
        else:
            theta, delta, beta, contrib = self.unpack(z)
        outs = []
        for i, k in enumerate(["X1", "X2", "X3", "X4"]):
            g = self.groups[k]
            th = theta[i * 27:(i + 1) * 27]
            dl = delta[i * 3:(i + 1) * 3]
            bt = beta[i * 27:(i + 1) * 27]
            outs.append(g.forward(membs[k], th, dl, bt))
        return ccr(outs, contrib, self.gamma)

    def predict(self, membs, z=None):
        bel, ign = self.forward(membs, z)
        return bel.argmax(1), bel, ign
