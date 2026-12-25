"""p2_flat.py — paper2 单库平铺对照：同样的 108 条规则，不分层，一次 ER 融合。

与 p2_ibrnet.IBRNet 的对照关系（创新方案 §5.2 结构级消融：LLM-IBRNet 分层 vs
LLM-BRB 单库）：
  - 规则集、θ、δ、β 完全一致（同一份 RuleSet，同一参数向量布局）；
  - 唯一区别：平铺把 108 条规则放进一个规则库做一次 ER（组边界被抹掉），
    分层是 4×27 层内 ER + CCR 层间融合；
  - 激活权重都在全部规则上联合归一化（θ 的相对大小因此能跨组起作用）。

专家基线（9 条 2 属性表）也走本类（M=2，无分组，delta 取等权）。

[ASSUMPTION A-FLAT-1] 专家表的属性权重未在用户包中给出，取等权 δ=[1,1]
  （组内归一化后退化，等价于"两属性等重要性"的普通 BRB）。

输入：p2_rules.Rule（list）；refs: {feature: (L,M,H)}
输出：forward -> (belief (B,3), ign (B,), w (B,L))
依赖：torch、p2_infer、p2_data（FEATURES 顺序）
"""
import numpy as np
import torch

from p2_infer import activation_weights, er_with_ignorance, triangular_membership


class FlatBRB:
    """平铺 BRB：所有规则前件属性数一致（108 条各 3 属性 / 9 条专家表各 2 属性）。"""

    def __init__(self, rules, refs, group_of=None, delta0=None):
        """rules: list[Rule]；refs: {feature: (L,M,H)}；group_of: (L,) 组号或 None。
        group_of 非空时 delta0 应为 (12,) 组级权重（与 IBRNet 参数布局一致）；
        为空时（9 条专家表）delta0 缺省为 (L,M) 全 1（等权）。"""
        from p2_data import FEATURES
        self.rules = rules
        self.features_order = list(FEATURES)
        self.col = {f: i for i, f in enumerate(FEATURES)}
        self.feature_lists = [list(r.antecedent.keys()) for r in rules]
        self.M = len(self.feature_lists[0])
        assert all(len(f) == self.M for f in self.feature_lists), \
            "平铺模型要求所有规则属性数一致"
        self.theta0 = torch.tensor([r.theta for r in rules], dtype=torch.float64)
        self.beta0 = torch.as_tensor(np.stack([r.belief for r in rules]),
                                     dtype=torch.float64)                     # (L,3)
        self.levels = torch.tensor([[r.antecedent[f] for f in self.feature_lists[i]]
                                    for i, r in enumerate(rules)], dtype=torch.long)  # (L,M)
        # (L,M) 每条规则第 i 个前件属性对应的特征列号
        self.feat_idx = torch.tensor([[self.col[f] for f in fl] for fl in self.feature_lists],
                                     dtype=torch.long)
        self.refs = refs
        self.refs_t = torch.as_tensor(np.stack([refs[f] for f in self.features_order]),
                                      dtype=torch.float64)            # (12,3)
        self.group_of = None if group_of is None else np.asarray(group_of, dtype=np.int64)
        if delta0 is not None:
            self.delta0 = torch.as_tensor(np.asarray(delta0, dtype=np.float64),
                                          dtype=torch.float64)
        elif self.group_of is None:
            self.delta0 = torch.ones(len(rules), self.M, dtype=torch.float64)
        else:
            raise ValueError("分层规则集（group_of 非空）必须显式传入 (12,) 组级 delta0")

    def _delta_matrix(self, delta):
        """delta: (12,) 组级 或 (L,M) 逐规则 -> (L,M)。"""
        d = torch.as_tensor(delta, dtype=torch.float64)
        if d.dim() == 1 and self.group_of is not None:
            d = d.view(-1, 3) if d.numel() % 3 == 0 else d
            d = d[self.group_of]                      # (L, M)
        if d.dim() == 1:
            d = d.unsqueeze(0).expand(len(self.rules), self.M)
        return d

    def log_members(self, X):
        """X:(B,12) -> 对数隶属度 (B,36)（每特征 3 档）。每折只算一次，供优化复用。"""
        X = torch.as_tensor(np.asarray(X), dtype=torch.float64)
        m = torch.cat([triangular_membership(X[:, i], self.refs_t[i]) for i in range(12)],
                      dim=1)
        return torch.log(m.clamp(min=1e-300))

    def forward(self, X=None, theta=None, delta=None, beta=None, log_memb=None):
        """返回 (belief (B,3), ign (B,), w (B,L))。
        X:(B,12) 原始量纲；或直接传预计算的 log_memb:(B,36)（优先）。"""
        from p2_infer import activation_from_flat
        theta = self.theta0 if theta is None else theta
        beta = self.beta0 if beta is None else beta
        delta = self.delta0 if delta is None else delta
        theta = torch.as_tensor(theta, dtype=torch.float64)
        beta = torch.as_tensor(beta, dtype=torch.float64)
        dmat = self._delta_matrix(delta)                              # (L,M)
        if log_memb is None:
            log_memb = self.log_members(X)
        L, M = self.levels.shape
        dbar = dmat / dmat.max(dim=1, keepdim=True).values.clamp(min=1e-12)   # (L,M)
        cols = self.feat_idx * 3 + self.levels                        # (L,M) 平坦列号
        w = activation_from_flat(log_memb, cols, theta, dbar)
        b, mH = er_with_ignorance(w, beta)
        return b, mH, w
