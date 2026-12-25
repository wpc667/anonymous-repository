"""p2_ibrnet.py — paper2 分层架构：IBRNet（4 个 MBRB 子模型 + CCR 置信单元层）。

结构（对应创新方案 §2.2/§3.3）：
  - 4 个属性组（X1 行为投入 / X2 学业成绩 / X3 资源使用 / X4 社交互动），每组一个
    MBRB：27 条微观规则（3 指标 × 3 档全组合），层内用 ER 融合；
  - 置信单元层 CCR：4 个 MBRB 输出作为 4 个证据源做二级融合（不要求独立），
    贡献权重 w_j 初值 = 行为.30/成绩.40/资源.20/互动.10。

参数视图（与 p2_flat.FlatBRB、p2_optim 完全一致，保证"只差结构"的对照）：
  theta (108,) 规则权重（组序摊平）；delta (12,) 组级属性权重；beta (108,3) 信念。

[ASSUMPTION A-IBR-1] 分层依据：创新方案 §2.2 已明确定义四组（教育机理分组），
  用户包 llm_rules.json 的 group 字段与之一致，无需推断。
[ASSUMPTION A-IBR-2] CCR 的 γ 默认 0（指令阶段四建议默认 1.0"等价标准 ER"；
  标准 ER 无 dispersion 项，γ=1 与 γ=0 对预测完全等价，仅无知度报告值不同）。
  详见 p2_infer [ASSUMPTION A-INF-1]。
[ASSUMPTION A-IBR-3] 贡献权重默认固定为先验值（0.30/0.40/0.20/0.10），不作为
  优化参数（指令未要求；昨日实验显示自由化会在验证集上过拟合）。可用
  free_contrib=True 打开。

输入：p2_rules.RuleSet（llm/random/uniform）；X: (B,12) 原始量纲（FEATURES 顺序）
输出：forward -> (belief (B,3), ign (B,), group_bels (B,4,3), activations {X1..X4})
依赖：torch、p2_infer、p2_rules
"""
import numpy as np
import torch

from p2_infer import (STATES, activation_from_flat, activation_weights,
                      er_with_ignorance, fuse_hierarchical, triangular_membership)
from p2_rules import RuleSet

GROUP_KEYS = ["X1", "X2", "X3", "X4"]
DEFAULT_CONTRIB = [0.30, 0.40, 0.20, 0.10]   # 行为/成绩/资源/互动（创新方案 §3.3 教研共识）


class MBRB:
    """一个属性组的微观规则库（27 条 = 3 指标 × 3 档全组合）。"""

    def __init__(self, key, rules, delta):
        self.key = key
        self.features = [f for f in rules[0].antecedent.keys()]
        self.theta0 = torch.tensor([r.theta for r in rules], dtype=torch.float64)
        self.beta0 = torch.as_tensor(np.stack([r.belief for r in rules]),
                                     dtype=torch.float64)                        # (27,3)
        self.levels = torch.tensor([[r.antecedent[f] for f in self.features] for r in rules],
                                   dtype=torch.long)                                   # (27,3)
        self.cols = torch.arange(3).unsqueeze(0) * 3 + self.levels           # (27,3) 平坦列号
        self.delta0 = torch.as_tensor(np.asarray(delta, dtype=np.float64), dtype=torch.float64)

    def log_members(self, Xg):
        """Xg:(B,3) 原始量纲（按 self.features 顺序）-> 对数隶属度 (B,9)。"""
        Xg = torch.as_tensor(np.asarray(Xg), dtype=torch.float64)
        m = torch.cat([triangular_membership(Xg[:, i], self._refs[i]) for i in range(3)], dim=1)
        return torch.log(m.clamp(min=1e-300))

    def forward(self, log_memb, theta=None, delta=None, beta=None):
        """log_memb:(B,9)。返回 (belief (B,3), ign (B,), w (B,27))。
        参数可为 numpy（优化器解码结果）或 torch，内部统一转 float64 张量。"""
        theta = self.theta0 if theta is None else torch.as_tensor(theta, dtype=torch.float64)
        delta = self.delta0 if delta is None else torch.as_tensor(delta, dtype=torch.float64)
        beta = self.beta0 if beta is None else torch.as_tensor(beta, dtype=torch.float64)
        dbar = delta / delta.max().clamp(min=1e-12)
        w = activation_from_flat(log_memb, self.cols, theta,
                                 dbar.unsqueeze(0).expand(self.levels.shape[0], 3))
        b, mH = er_with_ignorance(w, beta)
        return b, mH, w


class IBRNet:
    """完整分层模型：4 MBRB + CCR。参数向量布局与 FlatBRB 一致。"""

    def __init__(self, ruleset, refs, contrib0=None, gamma=0.0):
        assert ruleset.groups, "IBRNet 需要分层规则集（llm/random/uniform）"
        self.rs = ruleset
        self.gamma = float(gamma)
        self.contrib0 = (torch.tensor(DEFAULT_CONTRIB, dtype=torch.float64)
                         if contrib0 is None else torch.as_tensor(contrib0, dtype=torch.float64))
        self.mbrbs = {}
        for k in GROUP_KEYS:
            g = ruleset.groups[k]
            m = MBRB(k, g["rules"], g["delta"])
            m._refs = torch.as_tensor(np.stack([refs[f] for f in m.features]),
                                      dtype=torch.float64)          # (3,3)
            self.mbrbs[k] = m
        # 参数先验（组序摊平）
        self.theta0 = torch.cat([self.mbrbs[k].theta0 for k in GROUP_KEYS])
        self.delta0 = torch.cat([self.mbrbs[k].delta0 for k in GROUP_KEYS])
        self.beta0 = torch.cat([self.mbrbs[k].beta0 for k in GROUP_KEYS], dim=0)

    def memberships(self, X):
        """X:(B,12)（FEATURES 顺序）-> {X1: (B,9) 对数隶属度, ...}（每折只算一次）。"""
        from p2_data import FEATURES
        col = {f: i for i, f in enumerate(FEATURES)}
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        out = {}
        for k in GROUP_KEYS:
            m = self.mbrbs[k]
            Xg = X[:, [col[f] for f in m.features]]
            out[k] = m.log_members(Xg)
        return out

    def forward(self, membs, theta=None, delta=None, beta=None, contrib=None):
        """membs: {X1: (B,3,3), ...}；theta (108,)、delta (12,)、beta (108,3) 可选。
        返回 (belief (B,3), ign (B,), group_bels (B,4,3), acts {X1: w (B,27)})。"""
        theta = self.theta0 if theta is None else theta
        delta = self.delta0 if delta is None else delta
        beta = self.beta0 if beta is None else beta
        contrib = self.contrib0 if contrib is None else contrib
        outs, acts = [], {}
        for i, k in enumerate(GROUP_KEYS):
            b, ign, w = self.mbrbs[k].forward(
                membs[k], theta[i * 27:(i + 1) * 27],
                delta[i * 3:(i + 1) * 3], beta[i * 27:(i + 1) * 27])
            outs.append((b, ign))
            acts[k] = w
        bel, ign, group_bels = fuse_hierarchical(outs, contrib, self.gamma)
        return bel, ign, group_bels, acts

    def predict(self, membs, theta=None, delta=None, beta=None, contrib=None):
        bel, ign, gb, acts = self.forward(membs, theta, delta, beta, contrib)
        return bel.argmax(1), bel, ign, gb, acts
