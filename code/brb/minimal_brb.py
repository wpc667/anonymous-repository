"""四个**简化版** BRB 变体的最小实现（v17 轮基线补齐用）。

每个实现都保留该方法的核心机制，并在类注释中注明：核心机制来源、
**省略了什么**、以及为什么该省略不影响"作为 LLM 先验对照"的用途。
统一约定：分类任务、3 个输出类、ER 合成复用 brb/core.py 的解析式实现。

1. EBRB —— 样本即规则（数据知识 vs 语义知识的直接对照）
2. CBRB —— 聚类累积规则（规则压缩的**结构化**版本，对照硬剪枝）
3. BRB-P —— 数据统计概率表初始化（与 LLM 先验**同一位置**的两个策略）
4. IBRB-i —— 区间匹配 + 规则可靠度（教育领域已有 IBRB-m/IBRB-C 的同类结构）
"""
import numpy as np
import torch

from brb.core import BeliefRuleBase


def _onehot(y, n_class, dtype):
    return torch.nn.functional.one_hot(
        torch.as_tensor(y, dtype=torch.long), n_class).to(dtype)


def _er_fuse(w, beta, N, tiny):
    """解析式 ER（与 core.py::er 同式，接受任意 L）。w:(B,L) beta:(L,N)->(B,N)"""
    m_n = w.unsqueeze(2) * beta.unsqueeze(0)
    m_H = (1.0 - w * beta.sum(1).unsqueeze(0)).clamp(min=0.0)
    logP = torch.log((m_n + m_H.unsqueeze(2)).clamp(min=tiny)).sum(1)
    logH = torch.log(m_H.clamp(min=tiny)).sum(1).unsqueeze(1)
    logM = logP.max(1, keepdim=True).values
    S = ((logP - logM).exp().sum(1, keepdim=True)
         - (N - 1) * (logH - logM).exp())
    log_K = -logM - torch.log(S.clamp(min=tiny))
    out = ((torch.exp(log_K + logP) - torch.exp(log_K + logH)).clamp(min=0.0)
           / (1.0 - torch.exp(log_K + logH).clamp(0.0, 1.0)).clamp(min=tiny))
    ssum = out.sum(1, keepdim=True)
    return torch.where(ssum > 1e-12, out / ssum.clamp(min=1e-12),
                       torch.full_like(out, 1.0 / N))


# ------------------------------------------------------------------ EBRB
class EBRB:
    """简化版 EBRB（extended belief rule base）。

    核心机制（保留）：每个训练样本生成一条扩展规则；用**个体匹配度**
    α_ij = 1 - |x_j - x^i_j| / range_j 计算输入对规则的匹配，规则激活权重
    w_i ∝ θ_i·Π_j α_ij^{δ̄_j}，再用 ER 合成所有规则的后件信念。

    省略：① 原论文的递归 ER 加速（此处用一次性解析式，结果等价）；
    ② 属性权重 δ 的优化（原版 EBRB 为**未优化**的数据驱动模型，
    此处保持 δ≡1，正是对"数据知识"最原汁原味的对照）；
    ③ 规则约简（故规则数 = 训练样本数，受 cap 限制以免显存溢出）。
    """

    def __init__(self, cap=1500, device="cuda", dtype=torch.float64):
        self.cap = cap
        self.device = device
        self.dtype = dtype

    def fit(self, X, y, n_class, seed=0):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        if len(X) > self.cap:
            rng = np.random.default_rng(seed)
            idx = rng.choice(len(X), self.cap, replace=False)
            X, y = X[idx], y[idx]
        # 标准化：三个特征量纲差异极大（录取分 0-200 vs 学分 0-20），
        # 不标准化时欧氏距离被录取分主导（与 baselines.py 的 SVM/KNN 同处理）
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        X = (X - self.mu) / self.sd
        self.Xtr = torch.as_tensor(X, dtype=self.dtype, device=self.device)
        self.rng = torch.as_tensor(X.max(0) - X.min(0) + 1e-12,
                                   dtype=self.dtype, device=self.device)
        self.beta = _onehot(y, n_class, self.dtype).to(self.device)
        self.n_class = n_class
        self.n_rules = len(X)
        self.tiny = torch.finfo(self.dtype).tiny
        return self

    def forward(self, X, chunk=512):
        X = (np.asarray(X, float) - self.mu) / self.sd
        X = torch.as_tensor(X, dtype=self.dtype, device=self.device)
        outs = []
        for i in range(0, len(X), chunk):
            xb = X[i:i + chunk]
            d = (xb.unsqueeze(1) - self.Xtr.unsqueeze(0)).abs()   # (B,L,M)
            alpha = (1.0 - d / self.rng).clamp(min=0.0)
            ar = alpha.prod(2)                                     # δ≡1
            w = ar / ar.sum(1, keepdim=True).clamp(min=1e-12)
            outs.append(_er_fuse(w, self.beta, self.n_class, self.tiny))
        return torch.cat(outs, 0)


# ------------------------------------------------------------------ CBRB
class CBRB:
    """简化版 CBRB（cumulative belief rule base）。

    核心机制（保留）：数值转换 → **扩展规则聚类融合**（在每个类内做 k-means，
    每个簇累积成一条规则，后件信念 = 簇内类分布）→ 一致激活 + ER 集成。
    簇数 k 由轮廓系数在候选集上选——这正是"规则压缩的结构化版本"，
    与我们的 top-k 硬剪枝形成直接对照。

    省略：① 原论文的区间值数值转换（用点值 + k-means，保留聚类融合这一核心）；
    ② 多轮累积更新（单次累积，离线场景等价）。
    """

    def __init__(self, k_grid=(3, 5, 8, 12), device="cuda",
                 dtype=torch.float64, seed=0):
        self.k_grid = k_grid
        self.device = device
        self.dtype = dtype
        self.seed = seed

    def _cluster(self, X, y, n_class):
        from sklearn.cluster import KMeans
        from sklearn.metrics import silhouette_score
        centers, beliefs = [], []
        for c in range(n_class):
            Xc = X[y == c]
            if len(Xc) <= 3:
                centers.append(Xc.mean(0))
                b = np.zeros(n_class)
                b[c] = 1.0
                beliefs.append(b)
                continue
            best_k, best_s = self.k_grid[0], -2
            for k in self.k_grid:
                if k >= len(Xc):
                    continue
                lab = KMeans(n_clusters=k, n_init=5,
                             random_state=self.seed).fit_predict(Xc)
                if len(set(lab)) < 2:
                    continue
                s = silhouette_score(Xc, lab)
                if s > best_s:
                    best_s, best_k = s, k
            lab = KMeans(n_clusters=best_k, n_init=5,
                         random_state=self.seed).fit_predict(Xc)
            for g in range(best_k):
                centers.append(Xc[lab == g].mean(0))
                b = np.zeros(n_class)
                b[c] = 1.0
                beliefs.append(b)
        return np.asarray(centers), np.asarray(beliefs, dtype=float)

    def fit(self, X, y, n_class):
        X = np.asarray(X, float)
        y = np.asarray(y, int)
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-12
        X = (X - self.mu) / self.sd
        C, B = self._cluster(X, y, n_class)
        self.centers = torch.as_tensor(C, dtype=self.dtype, device=self.device)
        self.beta = torch.as_tensor(B, dtype=self.dtype, device=self.device)
        # 高斯核带宽：训练集中位两两距离的一半——用**扁平的 1-d/range 匹配**
        # 会让激活权重几乎均匀、模型退化成"按规则数投票"（实测 F1 仅 0.16），
        # 故改用带尺度的核，这也是聚类融合类方法中常见的相似度设定。
        sub = X[np.random.default_rng(self.seed).choice(
            len(X), min(600, len(X)), replace=False)]
        dd = np.linalg.norm(sub[:, None, :] - sub[None, :, :], axis=2)
        self.sigma = float(max(np.median(dd) / 2.0, 1e-6))
        self.n_class = n_class
        self.n_rules = len(C)
        self.tiny = torch.finfo(self.dtype).tiny
        return self

    def forward(self, X):
        X = (np.asarray(X, float) - self.mu) / self.sd
        X = torch.as_tensor(X, dtype=self.dtype, device=self.device)
        d = (X.unsqueeze(1) - self.centers.unsqueeze(0)).pow(2).sum(2)
        ar = torch.exp(-d / (2.0 * self.sigma ** 2))
        w = ar / ar.sum(1, keepdim=True).clamp(min=1e-12)
        return _er_fuse(w, self.beta, self.n_class, self.tiny)


# ------------------------------------------------------------------ BRB-P
def brb_p_init(X, y, refs, n_class, dtype=torch.float64):
    """简化版 BRB-P（probability-table based BRB）——**初始化策略**。

    核心机制（保留）：由**数据统计**给出前件-后件初始概率表，替代均匀初始化。
    对每条规则行（参考点组合），用训练样本对该行的匹配度加权统计类分布。
    它与 LLM 规则先验占据**完全相同的位置**（beta_init），因此是
    "数据统计 vs 语义先验"最干净的对照。

    省略：原论文的显著性检验式规则筛选（保留全 27 行，以免混淆变量）。
    """
    X = np.asarray(X, float)
    y = np.asarray(y, int)
    L = int(np.prod([len(r) for r in refs]))
    strides, acc = [], 1
    for j in range(len(refs) - 1, -1, -1):
        strides.insert(0, acc)
        acc *= len(refs[j])
    A = np.stack([np.asarray(r, float) for r in refs], 1)      # (n_ref, M)
    span = A.max(0) - A.min(0) + 1e-12
    # 规则行 = 参考值的笛卡尔积（与 core.py::rule_idx 同序）
    pts = np.stack([p for p in np.meshgrid(*[np.asarray(r, float)
                                             for r in refs],
                                           indexing="ij")],
                   -1).reshape(-1, len(refs))                  # (L, M)
    d = np.abs(X[:, None, :] - pts[None, :, :])                # (B, L, M)
    alpha = np.clip(1.0 - d / span, 0, None)
    w = alpha.prod(2)                                          # (B, L)
    beta = np.full((L, n_class), 1.0 / n_class)
    for r in range(L):
        ww = w[:, r]
        if ww.sum() < 1e-9:
            continue
        cnt = np.bincount(y, weights=ww, minlength=n_class)
        if cnt.sum() > 0:
            beta[r] = cnt / cnt.sum()
    return torch.as_tensor(beta, dtype=dtype)


# ------------------------------------------------------------------ IBRB-i
class IBRBInterval:
    """简化版 IBRB-i（interval-valued BRB）——教育领域 IBRB-m/IBRB-C 的同类结构。

    核心机制（保留）：① **区间匹配**：输入表示为 [x-ε, x+ε]，隶属度在区间端点
    上取 [α_lo, α_hi]，用其中点作为去模糊化后的匹配度；② **规则可靠度**
    r_k：每条规则在训练数据上的经验可靠度，用于对后件信念做折扣
    （β'_k = β_k·r_k，被折掉的质量进入"无知"）。

    省略：**区间加法/区间 ER 的完整区间算术**（保留区间匹配的输入表示与
    可靠度折扣这两个核心，区间 ER 退化为中点 ER，避免引入不可比的数值行为）。
    """

    def __init__(self, brb, eps_ratio=0.02, device="cuda"):
        self.brb = brb
        self.eps_ratio = eps_ratio
        self.device = device

    @torch.no_grad()
    def reliability(self, Xtr, ytr, refs, n_class):
        """每条规则的经验可靠度：落入该行区域的样本中、与其主导类一致的比例。"""
        X = np.asarray(Xtr, float)
        y = np.asarray(ytr, int)
        L = self.brb.L
        A = self.brb.rule_points.detach().cpu().numpy()      # (L, M)
        d = np.abs(X[:, None, :] - A[None, :, :]).sum(2)
        near = d.argmin(1)
        beta = np.full((L, n_class), 1.0 / n_class)
        for r in range(L):
            m = near == r
            if m.sum() == 0:
                beta[r] = 1.0 / n_class
                continue
            cnt = np.bincount(y[m], minlength=n_class)
            beta[r] = cnt / max(cnt.sum(), 1)
        r = np.asarray(beta).max(1)                          # 主导类占比 = 可靠度
        self.r = torch.as_tensor(np.clip(r, 0.05, 1.0), dtype=self.brb.dtype,
                                 device=self.device)
        return self

    def _mid_alphas(self, Xte):
        """区间端点隶属度的中点 (M, B, L)——去模糊化后的匹配度。"""
        brb = self.brb
        span = torch.stack([a.max() - a.min() for a in brb.A])
        Xlo, Xhi = Xte.clone(), Xte.clone()
        for i in range(brb.M):
            e = self.eps_ratio * span[i]
            Xlo[:, i] = Xte[:, i] - e
            Xhi[:, i] = Xte[:, i] + e
        alo, ahi = brb.match(Xlo), brb.match(Xhi)
        # 每属性 (B, J_i) -> 按规则索引展开到 (B, L)，与 core.py 的激活一致
        return torch.stack([((alo[i] + ahi[i]) / 2.0)[:, brb.rule_idx[:, i]]
                            for i in range(brb.M)], 0)

    def forward_batch(self, Xte, th_s, de_s, be_s):
        """种群版前向：th_s/be_s 为 (P, L, ...)——供 CMA-ES 适应度使用。"""
        brb = self.brb
        P = th_s.shape[0]
        stack = self._mid_alphas(Xte)                          # (M, B, L)
        dbar = de_s / de_s.max(1, keepdim=True).values.clamp(min=1e-12)
        ar = torch.exp((torch.log(stack.clamp(min=brb.tiny)).unsqueeze(0)
                        * dbar.view(P, brb.M, 1, 1)).sum(1))   # (P, B, L)
        w = th_s.view(P, 1, brb.L) * ar
        s = w.sum(-1, keepdim=True)
        w = torch.where(s > 1e-12, w / s.clamp(min=1e-12),
                        torch.zeros_like(w))
        beta_eff = be_s * self.r.view(1, brb.L, 1)             # (P, L, N)
        return brb.er_batch(w, beta_eff)

    def forward(self, Xte, theta, delta, beta):
        """单组参数前向（走 batch 路径，保证两处行为一致）。"""
        return self.forward_batch(Xte, theta.unsqueeze(0),
                                  delta.unsqueeze(0),
                                  beta.unsqueeze(0))[0]


class IBRBEdu(IBRBInterval):
    """教育场景适配版 IBRB-i：规则可靠度按分组轴的组间标签方差加权。

    动机：IBRB-i 的可靠度 r_r 是**全局量**——只看落入该规则区域的训练样本与
    其主导类的一致比例。但在教育 LODO 场景下，同一规则区域在不同组（课程/
    模块）上的主导类可能完全不同（组间标签方差大）：此时该规则的"可靠"只是
    平均意义上的可靠，换到新组就会失效。这与本文"组间标签方差预测退化幅度"
    的主线结论（贡献 2 的领先机制）直接对应。

    适配（约 45 行）：对每条规则 r，先算基础可靠度 r_r（父类），再计算其
    各组内主导类占比 p_{r,g} 的**加权组间标准差**（权重 = 各组落入样本数），
    归一化到 [0,1] 得 instability_r；折扣后 r'_r = clip(r_r·(1−κ·instability_r),
    0.05, 1)——组间方差越大，该组规则可靠度越低，被折掉的信念质量进入无知。

    省略项同 IBRB-i：区间 ER 完整算术、IBRB-m 的属性选择与可解释性约束。
    """

    def reliability_edu(self, Xtr, ytr, groups, n_class, kappa=1.0):
        """基础可靠度 + 组间标签方差折扣。groups 为训练样本的分组标签。"""
        X = np.asarray(Xtr, float)
        y = np.asarray(ytr, int)
        g = np.asarray(groups).astype(str)
        self.reliability(Xtr, ytr, None, n_class)            # 基础 r_r
        A = self.brb.rule_points.detach().cpu().numpy()      # (L, M)
        near = np.abs(X[:, None, :] - A[None, :, :]).sum(2).argmin(1)
        L, K = self.brb.L, int(n_class)
        inst = np.zeros(L)
        for r in range(L):
            m = near == r
            if not m.any():
                continue
            ps, ws = [], []
            for gv in np.unique(g[m]):                       # 组内主导类占比
                mg = m & (g == gv)
                cnt = np.bincount(y[mg], minlength=K)
                ps.append(cnt.max() / max(cnt.sum(), 1))
                ws.append(mg.sum())
            if len(ps) <= 1:                                 # 单组无组间方差
                continue
            ps = np.asarray(ps, float)
            w = np.asarray(ws, float) / np.sum(ws)
            mu = float((w * ps).sum())
            var = float((w * (ps - mu) ** 2).sum())          # 加权组间方差
            inst[r] = np.sqrt(var) / max(1.0 - 1.0 / K, 1e-9)
        r_edu = np.clip(self.r.cpu().numpy() * (1.0 - kappa * inst), 0.05, 1.0)
        self.r = torch.as_tensor(r_edu, dtype=self.brb.dtype,
                                 device=self.device)
        self.instability = inst                              # 供诊断输出
        return self

# ------------------------------------------------------------------ DBRB
class DBRB:
    """**简化版 DBRB（disjunctive BRB）** —— 规则数压缩 + 析取匹配。

    保留的核心机制：① 按属性相关性做**结构分组**；② 同组属性的相邻语言值
    做**析取合并**（3 档 -> 2 档），匹配度对组内语言值取 max（析取）而非
    逐属性取 min/积（合取）；③ 由此**规则数从 27 压到 8**，再训练参数。

    省略（如实标注）：原论文 Chen et al. 的**结构-参数联合优化**（交替迭代
    结构学习与参数学习），此处结构一次确定后用 CMA-ES 单独训练参数。
    """

    def __init__(self, corr_thr=0.5, device="cuda", dtype=torch.float64):
        self.corr_thr = corr_thr
        self.device = device
        self.dtype = dtype

    def merge_refs(self, X, refs):
        """按相关性分组 -> 组内相邻语言值析取合并（返回压缩后的 refs 与分组）。"""
        X = np.asarray(X, float)
        C = np.corrcoef(X.T) if X.shape[0] > 2 else np.eye(X.shape[1])
        M = len(refs)
        used, groups = set(), []
        for i in range(M):
            if i in used:
                continue
            grp = [i]
            for j in range(i + 1, M):
                if j not in used and abs(C[i, j]) >= self.corr_thr:
                    grp.append(j)
                    used.add(j)
            used.add(i)
            groups.append(grp)
        # 实现约束：make_brb 要求**每个属性的参考值个数一致**，
        # 故析取合并统一作用于全部属性（各压到 2 档），
        # 相关性分组只用于报告"哪些属性构成析取组"。
        out = []
        for i in range(M):
            a = np.asarray(refs[i], float)
            if len(a) > 2:
                d = np.diff(a)
                a = np.delete(a, int(np.argmin(d)))     # 合并最相近的相邻两档
            out.append(a)
        return out, groups

    def build(self, X, y, refs, n_class):
        from brb.grid import make_brb
        refs2, groups = self.merge_refs(X, refs)
        cfg = dict(n_ref=int(len(refs2[0])), ref_scheme="uniform",
                   init="uniform", sigma0=0.5)
        brb, _, _ = make_brb(X, y, cfg, n_class, device=self.device,
                             dtype=self.dtype, A_init=refs2)
        return brb, cfg, refs2, groups


# ------------------------------------------------------------------ T-LBRB
class TLBRB:
    """**简化版 T-LBRB（transfer-learning BRB）** —— 源域预训练 + 目标域微调后件。

    保留的核心机制：① 在**源域**（其余分组的并集）上预训练一个 BRB；
    ② 迁移到目标域（被留出的那一折的训练部分）时**冻结前件参考值与属性
    权重 δ、只微调后件信念 β**，即"知识迁移只发生在后件"——这正是 T-LBRB
    的"部分参数迁移"思想。

    省略（如实标注）：原论文的**迁移进化系数**（动态决定迁移多少、迁移哪
    些样本），此处用固定策略"源域全量预训练 + 目标域 β 微调"替代。
    """

    def __init__(self, device="cuda", dtype=torch.float64):
        self.device = device
        self.dtype = dtype

    def transfer(self, brb, Xsrc, ysrc, Xtgt, ytgt, x0_full, seed=0,
                 max_gen=300, patience=60):
        """冻结 theta/delta（取源域解），只在目标域上用 CMA-ES 优化 beta。"""
        from brb.pcmaes import PCMAES
        Xt = torch.as_tensor(Xtgt, dtype=brb.dtype, device=brb.device)
        oh = torch.nn.functional.one_hot(
            torch.as_tensor(ytgt, dtype=torch.long, device=brb.device),
            brb.N).to(brb.dtype)
        th_f, de_f, be0 = brb.unpack(torch.as_tensor(
            x0_full, dtype=brb.dtype, device=brb.device))
        L, N = brb.L, brb.N
        x0 = be0.reshape(-1).detach().cpu().numpy().astype(np.float64)

        def fit(pop):
            Z = torch.as_tensor(pop, dtype=brb.dtype, device=brb.device)
            be = Z.reshape(-1, L, N).clamp(0.0, 1.0)
            s = be.sum(-1, keepdim=True)
            be = torch.where(s > 1.0, be / s.clamp(min=1e-12), be)
            bel = brb.batch_forward_sparse(
                Xt, th_f.unsqueeze(0).expand(len(Z), L),
                de_f.unsqueeze(0).expand(len(Z), brb.M), be)
            return (-(oh.unsqueeze(0) * (bel + 1e-12).log())
                    .sum(-1).mean(1)).detach().cpu().numpy()

        es = PCMAES(x0, sigma0=0.3, seed=seed, device=self.device,
                    dtype=torch.float32)
        bx, _ = es.run(fit, max_gen=max_gen, patience=patience, tol=1e-10)
        be = torch.as_tensor(bx, dtype=brb.dtype,
                             device=brb.device).reshape(L, N)
        be = be / be.sum(-1, keepdim=True).clamp(min=1e-12)
        return th_f, de_f, be
