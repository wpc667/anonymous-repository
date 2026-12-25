"""置信规则库(BRB) + 证据推理(ER) 核心实现。

向量化的 PyTorch 实现，可在 CPU / GPU 上运行。
推理流程：输入匹配 -> 规则激活 -> ER 解析融合 -> 信念分布 -> 数值输出
"""
import itertools
import torch


class BeliefRuleBase:
    """BRB 模型。

    antecedent_refs: list of 1-D array，第 i 个前件属性的参考值 A_i = {A_i1..A_iJi}
    consequent_refs: 1-D array，后果参考值 D = {D_1..D_N}
    """

    def __init__(self, antecedent_refs, consequent_refs, device="cpu", dtype=torch.float64):
        self.device = device
        self.dtype = dtype
        self.A = [torch.as_tensor(a, dtype=dtype, device=device) for a in antecedent_refs]
        self.u = torch.as_tensor(consequent_refs, dtype=dtype, device=device)
        self.M = len(self.A)
        self.J = [int(a.numel()) for a in self.A]
        self.N = int(self.u.numel())
        idx = list(itertools.product(*[range(j) for j in self.J]))
        self.rule_idx = torch.as_tensor(idx, dtype=torch.long, device=device)  # (L, M)
        self.L = self.rule_idx.shape[0]
        # dtype 相关的最小正规数：float32 下 1e-300 会下溢为 0，导致 clamp 失效并产生
        # log(0)=-inf（进而 0*inf=nan）。所有对数/除法保护必须用它，不能硬编码 1e-300。
        self.tiny = torch.finfo(dtype).tiny
        # 稀疏结构：三角隶属度下每条样本每个属性最多 2 个参考值非零，
        # 故被激活的规则最多 2^M 条（而非 J^M 条）。见 batch_forward_sparse。
        self.topk = 2
        self._build_sparse_index()
        # 规则对应的前件参考点组合，用于数据驱动的初始化
        self.rule_points = torch.stack(
            [self.A[i][self.rule_idx[:, i]] for i in range(self.M)], dim=1
        )  # (L, M)

    def _build_sparse_index(self):
        ks = [min(self.topk, j) for j in self.J]
        combos = list(itertools.product(*[range(k) for k in ks]))
        self.sp_combos = torch.as_tensor(combos, dtype=torch.long, device=self.device)  # (C, M)
        self.sp_C = len(combos)
        stride = [1] * self.M
        s = 1
        for i in range(self.M - 1, -1, -1):
            stride[i] = s
            s *= self.J[i]
        self.sp_stride = torch.as_tensor(stride, dtype=torch.long, device=self.device)

    def match(self, X):
        """计算输入对各属性参考值的匹配度(隶属度)，返回 list[(B, J_i)]。"""
        out = []
        for i in range(self.M):
            A = self.A[i]
            x = X[:, i].unsqueeze(1)                      # (B, 1)
            d_right = torch.cat([A[1:] - A[:-1], A.new_tensor([1e9])])
            d_left = torch.cat([A.new_tensor([1e9]), A[1:] - A[:-1]])
            d = torch.where(x < A.unsqueeze(0), d_left.unsqueeze(0), d_right.unsqueeze(0))
            alpha = torch.clamp(1.0 - (x - A.unsqueeze(0)).abs() / d, min=0.0)
            out.append(alpha)
        return out

    def activation(self, X, theta, delta):
        """规则激活权重 w: (B, L)。"""
        alphas = self.match(X)
        dbar = delta / delta.max().clamp(min=1e-12)
        stack = torch.stack(
            [alphas[i][:, self.rule_idx[:, i]] for i in range(self.M)], dim=0
        )  # (M, B, L)
        logp = torch.log(stack.clamp(min=1e-300)) * dbar.view(self.M, 1, 1)
        ar = torch.exp(logp.sum(0))                        # (B, L)
        w = theta.unsqueeze(0) * ar
        s = w.sum(1, keepdim=True)
        return torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))

    def er(self, w, beta):
        """解析式 ER 融合（对数域，见 er_batch 的说明）。w:(B,L) beta:(L,N) -> (B,N)。"""
        N = self.N
        eps = self.tiny
        m_n = w.unsqueeze(2) * beta.unsqueeze(0)                       # (B, L, N)
        m_H = (1.0 - w * beta.sum(1).unsqueeze(0)).clamp(min=0.0)      # (B, L)
        logP = torch.log((m_n + m_H.unsqueeze(2)).clamp(min=eps)).sum(1)   # (B, N)
        logH = torch.log(m_H.clamp(min=eps)).sum(1).unsqueeze(1)       # (B, 1)
        logM = logP.max(1, keepdim=True).values                        # (B, 1)
        S = ((logP - logM).exp().sum(1, keepdim=True)
             - (N - 1) * (logH - logM).exp())                         # (B, 1)
        log_K = -logM - torch.log(S.clamp(min=eps))                    # (B, 1)
        mbar_n = (torch.exp(log_K + logP)
                  - torch.exp(log_K + logH)).clamp(min=0.0)               # (B, N)
        mbar_H = torch.exp(log_K + logH).clamp(0.0, 1.0)               # (B, 1)
        out = mbar_n / (1.0 - mbar_H).clamp(min=eps)                   # (B, N)
        ssum = out.sum(1, keepdim=True)
        out = torch.where(ssum > 1e-12, out / ssum.clamp(min=1e-12),
                          torch.full_like(out, 1.0 / N))
        return out

    def forward(self, X, theta, delta, beta):
        """返回信念分布 (B, N)。"""
        w = self.activation(X, theta, delta)
        return self.er(w, beta)

    def predict(self, X, theta, delta, beta):
        """返回 (数值输出 (B,), 信念分布 (B,N))。"""
        b = self.forward(X, theta, delta, beta)
        return b @ self.u, b

    # ---- 参数打包 / 解包 ----
    def pack(self, theta, delta, beta):
        return torch.cat([theta, delta, beta.reshape(-1)])

    @property
    def n_params(self):
        return self.L + self.M + self.L * self.N

    def unpack(self, z):
        z = torch.as_tensor(z, dtype=self.dtype, device=self.device)
        theta = z[: self.L]
        delta = z[self.L: self.L + self.M]
        beta = z[self.L + self.M:].reshape(self.L, self.N)
        return theta, delta, beta

    def project(self, z):
        """P-CMA-ES 的投影算子：把无约束搜索空间的点映射到可行域。

        theta, delta -> [0,1]；beta -> [0,1] 且每行和 <= 1（超出则归一化）。
        """
        theta, delta, beta = self.unpack(z)
        theta = theta.clamp(0.0, 1.0)
        delta = delta.clamp(0.0, 1.0)
        beta = beta.clamp(0.0, 1.0)
        s = beta.sum(1, keepdim=True)
        beta = torch.where(s > 1.0, beta / s.clamp(min=1e-12), beta)
        return theta, delta, beta

    # ---- 批量（整代种群一次前向）----
    def project_batch(self, Z):
        """Z:(P, d) -> theta(P,L), delta(P,M), beta(P,L,N)"""
        Z = torch.as_tensor(Z, dtype=self.dtype, device=self.device)
        P = Z.shape[0]
        theta = Z[:, : self.L].clamp(0.0, 1.0)
        delta = Z[:, self.L: self.L + self.M].clamp(0.0, 1.0)
        beta = Z[:, self.L + self.M:].reshape(P, self.L, self.N).clamp(0.0, 1.0)
        s = beta.sum(-1, keepdim=True)
        beta = torch.where(s > 1.0, beta / s.clamp(min=1e-12), beta)
        return theta, delta, beta

    def batch_forward(self, X, theta_s, delta_s, beta_s):
        """整批参数一次前向。返回信念分布 (P, B, N)。"""
        B = X.shape[0]
        P = theta_s.shape[0]
        alphas = self.match(X)
        stack = torch.stack(
            [alphas[i][:, self.rule_idx[:, i]] for i in range(self.M)], dim=0
        )  # (M, B, L)
        dbar = delta_s / delta_s.max(1, keepdim=True).values.clamp(min=1e-12)  # (P, M)
        logp = torch.log(stack.clamp(min=1e-300)).unsqueeze(0)                 # (1, M, B, L)
        ar = torch.exp((logp * dbar.view(P, self.M, 1, 1)).sum(1))             # (P, B, L)
        w = theta_s.view(P, 1, self.L) * ar
        s = w.sum(-1, keepdim=True)
        w = torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))
        return self.er_batch(w, beta_s)

    def er_batch(self, w, beta_s):
        """w:(P,B,Lw) beta_s:(P,B,Lw,N) -> (P,B,N)；Lw 可为全规则数或稀疏激活数。

        ER 解析式含 ∏_l (m_n+m_H)，每项 ≤1，L 较大时（>~100）在 float32 下会直接
        下溢为 0，使 K=1/0 产生 inf/nan。故全程在对数域计算，并用 log-sum-exp 稳定化：

            prod_nH[n] = exp(logP[n]),  prod_H = exp(logH)
            K = exp(-logM) / S,  logM = max_n logP[n]
            S = Σ_n exp(logP[n]-logM) - (N-1)·exp(logH-logM)

        因 log_K + logP[n] ≤ -log(S)，所有 exp 的自变量有上界，float32 下不会溢出。
        """
        N = self.N
        P, B, Lw = w.shape
        eps = self.tiny
        if beta_s.dim() == 3:                                                  # 稠密参数 (P,Lw,N)
            beta = beta_s.reshape(P, 1, Lw, N).expand(P, B, Lw, N)
        else:
            beta = beta_s.reshape(P, B, Lw, N)
        m_n = w.unsqueeze(-1) * beta                                           # (P,B,Lw,N)
        m_H = (1.0 - w * beta.sum(-1)).clamp(min=0.0)                          # (P,B,Lw)

        logP = torch.log((m_n + m_H.unsqueeze(-1)).clamp(min=eps)).sum(2)      # (P,B,N)
        logH = torch.log(m_H.clamp(min=eps)).sum(2).unsqueeze(-1)              # (P,B,1)
        logM = logP.max(-1, keepdim=True).values                               # (P,B,1)
        S = ((logP - logM).exp().sum(-1, keepdim=True)
             - (N - 1) * (logH - logM).exp())                                  # (P,B,1)
        log_K = -logM - torch.log(S.clamp(min=eps))                            # (P,B,1)

        mbar_n = (torch.exp(log_K + logP)
                  - torch.exp(log_K + logH)).clamp(min=0.0)                    # (P,B,N)
        mbar_H = torch.exp(log_K + logH).clamp(0.0, 1.0)                       # (P,B,1)
        out = mbar_n / (1.0 - mbar_H).clamp(min=eps)
        ss = out.sum(-1, keepdim=True)
        return torch.where(ss > 1e-12, out / ss.clamp(min=1e-12),
                           torch.full_like(out, 1.0 / N))

    def batch_forward_sparse(self, X, theta_s, delta_s, beta_s):
        """等价的稀疏前向：只融合每条样本实际被激活的 2^M 条规则。

        数学依据：w=0 的规则满足 m_n=0, m_H=1，对 ER 的 ∏(m_n+m_H) 因子贡献恒为 1，
        可安全省略；归一化分母 sum(w) 同样不受零项影响。故结果与 dense 完全一致。
        """
        B = X.shape[0]
        P = theta_s.shape[0]
        N = self.N
        C = self.sp_C
        alphas = self.match(X)
        a2, i2 = [], []
        for i in range(self.M):
            v, idx = torch.topk(alphas[i], k=min(self.topk, self.J[i]), dim=1)  # (B, k)
            a2.append(v)
            i2.append(idx)
        # 每个组合的匹配度乘积（含属性权重 delta）
        stack = torch.stack([a2[i][:, self.sp_combos[:, i]] for i in range(self.M)], dim=0)  # (M,B,C)
        dbar = delta_s / delta_s.max(1, keepdim=True).values.clamp(min=1e-12)     # (P,M)
        ar = torch.exp((torch.log(stack.clamp(min=self.tiny)).unsqueeze(0)
                        * dbar.view(P, self.M, 1, 1)).sum(1))                     # (P,B,C)
        # 每个 (样本, 组合) 对应的原始规则编号
        flat = i2[0][:, self.sp_combos[:, 0]] * self.sp_stride[0]
        for i in range(1, self.M):
            flat = flat + i2[i][:, self.sp_combos[:, i]] * self.sp_stride[i]      # (B,C)
        flat = flat.view(1, B, C).expand(P, B, C).reshape(P, B * C)
        th = torch.take_along_dim(theta_s, flat, dim=1).reshape(P, B, C)          # (P,B,C)
        w = th * ar
        s = w.sum(-1, keepdim=True)
        w = torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))
        bidx = flat.view(P, B * C, 1).expand(P, B * C, N)
        beta_c = torch.take_along_dim(beta_s.view(P, self.L, N), bidx, dim=1).reshape(P, B, C, N)
        return self.er_batch(w, beta_c)

    def batch_predict(self, X, theta_s, delta_s, beta_s):
        bel = self.batch_forward(X, theta_s, delta_s, beta_s)
        return bel @ self.u, bel

    def batch_predict_sparse(self, X, theta_s, delta_s, beta_s):
        bel = self.batch_forward_sparse(X, theta_s, delta_s, beta_s)
        return bel @ self.u, bel

    def init_from_data(self, X, y, bandwidth=None):
        """数据驱动的初始信念度：以规则参考点为中心的核加权输出分布。"""
        X = torch.as_tensor(X, dtype=self.dtype, device=self.device)
        y = torch.as_tensor(y, dtype=self.dtype, device=self.device)
        if bandwidth is None:
            span = torch.stack([a.max() - a.min() for a in self.A]).max()
            bandwidth = 0.25 * span
        # (L, n)
        dist = ((X.unsqueeze(0) - self.rule_points.unsqueeze(1)) ** 2).sum(2)
        w = torch.exp(-dist / (2.0 * bandwidth ** 2))                  # (L, n)
        # y 在后果参考值上的三角隶属度 (n, N)
        d_right = torch.cat([self.u[1:] - self.u[:-1], self.u.new_tensor([1e9])])
        d_left = torch.cat([self.u.new_tensor([1e9]), self.u[1:] - self.u[:-1]])
        d = torch.where(y.unsqueeze(1) < self.u.unsqueeze(0),
                        d_left.unsqueeze(0), d_right.unsqueeze(0))
        mem = torch.clamp(1.0 - (y.unsqueeze(1) - self.u.unsqueeze(0)).abs() / d, min=0.0)
        beta = w @ mem                                                 # (L, N)
        s = beta.sum(1, keepdim=True)
        beta = torch.where(s > 1e-12, beta / s.clamp(min=1e-12),
                           torch.full_like(beta, 1.0 / self.N))
        theta = torch.ones(self.L, dtype=self.dtype, device=self.device)
        delta = torch.ones(self.M, dtype=self.dtype, device=self.device)
        return theta, delta, beta
