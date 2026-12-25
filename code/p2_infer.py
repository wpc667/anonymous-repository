"""p2_infer.py — paper2 推理引擎：三角隶属度、ER 证据融合、激活权重、CCR 层间融合。

职责（ibrnet 与 flat 两个架构共享本引擎，唯一区别是"是否分层"，保证推理逻辑一致）：
  1. triangular_membership：参考状态（升序 3 档）上的三角隶属度，两端饱和，每行和=1；
  2. activation_weights：α_k = θ_k · ∏_i μ_{i,k}^{δ̄_i}，δ̄_i = δ_i / max(δ)（组内归一化）。
     **0^0 = 1 约定显式化**：δ̄_i = 0 时该属性因子恒为 1（即使隶属度 μ=0，规则不因
     "未使用属性取零档"而死亡）；δ̄_i > 0 且 μ=0 时因子为 0（规则死亡）。
     实现取对数域：factor_i = δ̄_i · log(μ_i)（δ̄_i=0 时贡献 0，即 factor=1）；
  3. er_with_ignorance：Yang & Xu (2002) 解析 ER（对数域稳定化）。输入归一化激活
     权重 w:(B,L) 与规则信念 β:(L,3)（Σβ ≤ 1，差额为规则级无知度），输出
     (归一化信念 (B,3), 融合无知度 (B,))；
  4. ccr_fuse：置信单元层 CCR 串联组合（不要求子模型独立）：
     有效证据量 e_j ∝ w_j·(1 − β_D,j)，信念按 e_j 加权平均，无知度 = 加权平均
     β_D + γ·dispersion（子模型分歧转无知度）；
  5. 两级融合 helper：fuse_hierarchical（4×MBRB 层内 ER -> CCR 层间）与
     fuse_flat（108 条一次 ER）。

[ASSUMPTION A-INF-1] CCR 的 γ（分歧转无知度权重）未在创新方案中定义数值。本实现
  默认 γ=0（不把分歧转无知度）：实测 γ 只改变报告的无知度数值，不改变 argmax 预测
  （信念终会归一化）；消融接口保留，建议扫描 γ ∈ {0, 0.5, 1.0, 2.0}（指令建议值）。
  指令阶段四写"默认 γ=1.0（等价于标准 ER）"——注意标准 ER 的 dispersion 项为 0，
  故"γ=1 等价标准 ER"与"γ=0"在预测上完全等价，本实现取 γ=0 并在报告中说明。

[ASSUMPTION A-INF-2] 贡献权重 w_j 初值按创新方案 §3.3"成绩组权重高于互动组"的教研
  共识取 行为 0.30 / 成绩 0.40 / 资源 0.20 / 互动 0.10（X1..X4），与用户包报告
  §6 口径一致；优化阶段默认固定（指令未要求优化贡献权重，昨日实验显示优化它会
  过拟合验证集，故作为可选开关 --free-contrib 保留）。

依赖：torch（float64；本机线性代数后端异常，禁 numpy.linalg，见 brb/pcmaes.py 说明）
"""
import os

import numpy as np
import torch

# 线程数由环境变量统一控制（p2_exp 在导入前设置；此处兜底默认 4）。
# 注意：早期版本在此硬编码 set_num_threads(4)，会覆盖 p2_exp 的 P2_THREADS 设置，
# 导致多进程实验时线程超订（实测 4 进程互相拖慢 8 倍）——务必保持 env 驱动。
torch.set_num_threads(int(os.environ.get("P2_THREADS", "4")))

STATES = ["N", "M", "S"]


def triangular_membership(x, refs):
    """三角隶属度：x 对 refs（升序 3 档）的隶属度，(B, 3)，每行和为 1（两端饱和）。"""
    x = torch.as_tensor(x, dtype=torch.float64)
    refs = torch.as_tensor(refs, dtype=torch.float64)
    out = torch.zeros(x.shape[0], 3, dtype=torch.float64)
    lo, mid, hi = refs[0], refs[1], refs[2]
    d1 = (mid - lo).clamp(min=1e-12)
    d2 = (hi - mid).clamp(min=1e-12)
    out[:, 0] = torch.where(x <= lo, 1.0, torch.where(x < mid, (mid - x) / d1, 0.0))
    out[:, 1] = torch.where(x <= lo, 0.0,
                            torch.where(x < mid, (x - lo) / d1,
                                        torch.where(x < hi, (hi - x) / d2, 0.0)))
    out[:, 2] = torch.where(x >= hi, 1.0, torch.where(x > mid, (x - mid) / d2, 0.0))
    return out


def reference_states(X, idx=None, quantiles=(10, 50, 90)):
    """参考状态 = 每特征的分位数。idx=None 用全量（用户包口径）；否则只用 idx 子集
    （本实现默认口径：训练折内计算，避免全量参考值的轻微泄漏——诊断报告 §D2）。

    [ASSUMPTION A-INF-3] 用户包报告未声明参考状态的计算范围，特征表反推为全量
    P10/P50/P90（逐列核对一致）。本实现默认改为"仅训练折"（防泄漏），复现用户包
    数字时传 idx=None。"""
    X = np.asarray(X, dtype=np.float64)
    sub = X if idx is None else X[idx]
    return {i: np.percentile(sub[:, i], quantiles) for i in range(X.shape[1])}


def normalize_delta(delta):
    """δ̄ = δ / max(δ)（组内归一化到 max=1；用户包 prior_config 的 δ 本身不归一）。"""
    delta = torch.as_tensor(delta, dtype=torch.float64)
    return delta / delta.max().clamp(min=1e-12)


def activation_from_flat(log_memb, cols, theta, dbar):
    """激活权重（平坦索引版，性能关键路径）。

    log_memb: (B, M*3) 每特征三档的对数隶属度（已 clamp，非零档 log 为有限值）；
    cols: (L, M) 每条规则每个前件属性在 log_memb 中的列号（= 特征*3 + 档位）；
    theta: (L,)；dbar: (L, M) 组内归一化属性权重。
    返回 w: (B, L) 行归一化激活权重。

    0^0=1 约定：δ̄_i=0 时该属性贡献 δ̄_i·log μ = 0（即使 μ=0，因 log 已 clamp 为
    log(1e-300) 有限值，0×有限数=0）——规则不因"未使用属性"死亡；
    δ̄_i>0 且 μ=0 时贡献 ≈ -690·δ̄_i → exp 后 ≈ 0，规则死亡。"""
    L, M = cols.shape
    loga = log_memb.index_select(1, cols[:, 0]) * dbar[:, 0]
    for i in range(1, M):
        loga = loga + log_memb.index_select(1, cols[:, i]) * dbar[:, i]
    w = theta.unsqueeze(0) * torch.exp(loga)
    s = w.sum(1, keepdim=True)
    return torch.where(s > 1e-12, w / s.clamp(min=1e-12), torch.zeros_like(w))


def activation_weights(memb, levels, theta, delta):
    """激活权重（通用接口）。memb:(B,M,3) 隶属度；levels:(L,M) 每条规则每属性档位；
    theta:(L,) 规则权重；delta:(M,) 或 (L,M) 属性权重（组级或逐规则）。
    返回 w:(B,L)（行归一化；全规则死亡时该行置 0）。"""
    memb = torch.as_tensor(memb, dtype=torch.float64)
    levels = torch.as_tensor(levels, dtype=torch.long)
    theta = torch.as_tensor(theta, dtype=torch.float64)
    delta = torch.as_tensor(delta, dtype=torch.float64)
    B, M, _ = memb.shape
    L = levels.shape[0]
    if delta.dim() == 1:
        delta = delta.unsqueeze(0).expand(L, M)
    dbar = delta / delta.max(dim=1, keepdim=True).values.clamp(min=1e-12)   # (L,M)
    log_memb = torch.log(memb.reshape(B, M * 3).clamp(min=1e-300))          # (B, M*3)
    cols = torch.arange(M).unsqueeze(0) * 3 + levels                        # (L,M)
    return activation_from_flat(log_memb, cols, theta, dbar)


def er_with_ignorance(w, beta):
    """解析 ER（对数域）。w:(B,L) 归一化激活权重；beta:(L,3) 规则信念（Σβ≤1）。
    返回 (beliefs (B,3) 归一化, ignorance (B,))。"""
    N = 3
    eps = torch.finfo(torch.float64).tiny
    w = torch.as_tensor(w, dtype=torch.float64)
    beta = torch.as_tensor(beta, dtype=torch.float64)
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


def er_reference(w, beta):
    """ER 的朴素参考实现（Yang & Xu 2002 原始式，无对数域技巧），供单元测试对照。"""
    w = np.atleast_2d(np.asarray(w, dtype=np.float64))
    beta = np.asarray(beta, dtype=np.float64)
    B, L = w.shape
    out = np.zeros((B, 3))
    ign = np.zeros(B)
    for b in range(B):
        m_n = w[b][:, None] * beta
        m_H = 1.0 - w[b] * beta.sum(1)
        P = (m_n + m_H[:, None]).prod(0)
        H = m_H.prod()
        K = 1.0 / (P.sum() - 2.0 * H)
        mbar_n = K * (P - H)
        mbar_H = K * H
        out[b] = mbar_n / (1.0 - mbar_H) if (1.0 - mbar_H) > 1e-12 else np.full(3, 1 / 3)
        ign[b] = mbar_H
    return out, ign


def ccr_fuse(group_out, contrib, gamma=0.0):
    """CCR 串联组合。group_out: [(beliefs (B,3), ignorance (B,)) × 4]；
    contrib: (4,) 贡献权重（函数内归一化）。返回 (beliefs (B,3), ignorance (B,))。

    [ASSUMPTION A-INF-1] γ 默认 0（预测等价于标准 ER）；见模块 docstring。"""
    bels = torch.stack([g[0] for g in group_out], dim=1)             # (B,4,3)
    igns = torch.stack([g[1] for g in group_out], dim=1)             # (B,4)
    w = torch.as_tensor(contrib, dtype=torch.float64)
    w = w / w.sum()
    e = w.unsqueeze(0) * (1.0 - igns)                                # (B,4) 有效证据量
    e = e / e.sum(1, keepdim=True).clamp(min=1e-12)
    bel = (e.unsqueeze(2) * bels).sum(1)                             # (B,3)
    ign = (e * igns).sum(1)                                          # (B,)
    if gamma > 0:
        disp = (e.unsqueeze(2) * (bels - bel.unsqueeze(1)).abs()).sum(2).sum(1)
        ign = ign + gamma * disp
    bel = bel / bel.sum(1, keepdim=True).clamp(min=1e-12)
    return bel, ign.clamp(0.0, 1.0)


def fuse_hierarchical(mbrb_outs, contrib, gamma=0.0):
    """两级融合之第二级：MBRB 输出 -> CCR。返回 (belief, ign, group_bels (B,4,3))。"""
    bel, ign = ccr_fuse(mbrb_outs, contrib, gamma)
    group_bels = torch.stack([o[0] for o in mbrb_outs], dim=1)
    return bel, ign, group_bels


def _selftest():
    """单元测试：ER 正确性（对照朴素参考实现 + 两个解析恒等式）、0^0 约定、CCR。"""
    rng = np.random.RandomState(0)
    # 1) ER 对照朴素实现（随机 5 规则 × 8 样本，含无知度）
    L, B = 5, 8
    beta = rng.dirichlet([1, 1, 1], size=L) * rng.uniform(0.6, 1.0, size=(L, 1))
    w = rng.dirichlet([1] * L, size=B)
    b1, i1 = er_with_ignorance(torch.as_tensor(w), torch.as_tensor(beta))
    b2, i2 = er_reference(w, beta)
    assert np.allclose(b1.numpy(), b2, atol=1e-9), f"ER mismatch: {np.abs(b1.numpy()-b2).max()}"
    assert np.allclose(i1.numpy(), i2, atol=1e-9), "ER ignorance mismatch"
    # 2) 单规则直通：belief = β/Σβ，ignorance = β_D
    beta1 = np.array([[0.4, 0.3, 0.0]])
    b, i = er_with_ignorance(torch.ones(1, 1), torch.as_tensor(beta1))
    assert np.allclose(b.numpy()[0], [0.4 / 0.7, 0.3 / 0.7, 0.0], atol=1e-9)
    assert abs(float(i[0]) - 0.3) < 1e-9
    # 3) 两个可手算的解析案例（完备信念，无规则级无知度）：
    #    3a 冲突证据 [1,0,0] vs [0,1,0]，w=[.5,.5] -> 信念 [.5,.5,0]，无知度 1/3
    #       （P=[.5,.5,.25], H=.25, K=1/(1.25-.5)=4/3, mbar=[1/3,1/3,0], mbar_H=1/3）
    b, i = er_with_ignorance(torch.tensor([[0.5, 0.5]]),
                             torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]))
    assert np.allclose(b.numpy()[0], [0.5, 0.5, 0.0], atol=1e-9), f"3a 失败: {b}"
    assert abs(float(i[0]) - 1.0 / 3.0) < 1e-9, f"3a 无知度失败: {i}"
    #    3b 相同证据 [1,0,0] 与 [1,0,0]，w=[.5,.5] -> 信念 [1,0,0]，无知度 0.25
    b, i = er_with_ignorance(torch.tensor([[0.5, 0.5]]),
                             torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]]))
    assert np.allclose(b.numpy()[0], [1.0, 0.0, 0.0], atol=1e-9), f"3b 失败: {b}"
    assert abs(float(i[0]) - 0.25) < 1e-9, f"3b 无知度失败: {i}"
    #    3c 交换律：规则顺序不影响输出
    b_a, i_a = er_with_ignorance(torch.tensor([[0.3, 0.7]]),
                                 torch.tensor([[0.2, 0.5, 0.3], [0.6, 0.3, 0.1]]))
    b_b, i_b = er_with_ignorance(torch.tensor([[0.7, 0.3]]),
                                 torch.tensor([[0.6, 0.3, 0.1], [0.2, 0.5, 0.3]]))
    assert np.allclose(b_a.numpy(), b_b.numpy(), atol=1e-9) and \
        np.allclose(i_a.numpy(), i_b.numpy(), atol=1e-9)
    # 4) 0^0=1 约定：δ̄=0 的属性 μ=0 不杀死规则；δ̄>0 且 μ=0 杀死规则
    memb = torch.zeros(1, 2, 3)                       # 2 属性全零档
    memb[0, 0, 0] = 1.0                               # 属性0 取低档
    levels = torch.tensor([[0, 0], [0, 1], [1, 0]])   # 3 条规则
    theta = torch.ones(3)
    delta_zero = torch.tensor([1.0, 0.0])             # 属性1 权重 0 -> δ̄=0
    w = activation_weights(memb, levels, theta, delta_zero)
    # 规则0/1 前件 (低,低)/(低,中)：属性1 μ=0 但 δ̄=0 -> 因子1 -> 存活；规则2 前件属性0取中(μ=0, δ̄=1) -> 死
    # 注：死亡规则权重为 exp(log(1e-300)·δ̄)=1e-300（数值零，非精确 0）
    assert float(w[0, 0]) > 0 and float(w[0, 1]) > 0 and float(w[0, 2]) < 1e-100, \
        f"0^0 约定失败: {w}"
    delta_pos = torch.tensor([1.0, 0.5])
    w2 = activation_weights(memb, levels, theta, delta_pos)
    assert float(w2[0, 1]) < 1e-100, "δ̄>0 且 μ=0 应杀死规则"
    # 5) CCR：两子模型完备信念 + 等贡献 -> 加权平均
    g1 = (torch.tensor([[0.8, 0.1, 0.1]]), torch.tensor([0.0]))
    g2 = (torch.tensor([[0.2, 0.5, 0.3]]), torch.tensor([0.0]))
    bel, ign = ccr_fuse([g1, g2], torch.tensor([0.5, 0.5]), gamma=0.0)
    assert np.allclose(bel.numpy()[0], 0.5 * np.array([0.8, 0.1, 0.1]) + 0.5 * np.array([0.2, 0.5, 0.3]))
    # 6) γ>0 只改无知度不改信念
    bel2, ign2 = ccr_fuse([g1, g2], torch.tensor([0.5, 0.5]), gamma=2.0)
    assert np.allclose(bel.numpy(), bel2.numpy()) and float(ign2[0]) > float(ign[0])
    print("[infer] 单元测试全部通过（ER 对照/单规则直通/加权平均/0^0/CCR/γ）")


if __name__ == "__main__":
    _selftest()
