"""p2_optim.py — paper2 L1 锚定优化：目标函数、参数编解码、CMA-ES/SPSA 优化器、约束与日志。

优化目标（创新方案 §3.4 + 指令阶段六）：
  L = L_NLL + λ·||β_opt − β_LLM||₁ + μ_D·max(0, D_β − 0.30) + μ_CiR·max(0, CiR₀ − CiR)
  - L_NLL：训练折三分类交叉熵；
  - λ·||β−β₀||₁：L1 锚定（对全部 324 个 β 分量取均值；λ 是可解释性旋钮，
    λ→0 纯数据驱动，λ→∞ LLM 说了算）；
  - D ≤ 0.30：规则级改动率硬上限的软下限实现。**D 的定义直接采用创新方案 §3.4
    给出的公式**（消除了昨日"定义不明"的欠定项）：
      D_θ  = (1/|R|) Σ_r |θ_r − θ_r⁰| / max(θ_r⁰, ε),  ε=1e-6
      D_β  = (1/|R|) Σ_r ( Σ_s |β_rs − β_rs⁰| / max(Σ_s β_rs⁰, ε) )
    两项均 ≤ 0.30（θ 默认不优化，D_θ≡0；β 优化，D_β 受约束）；
  - CiR 软下限：代理约束（见 [ASSUMPTION A-OPT-3]）。

参数编解码（CMA-ES/SPSA 都在 z ∈ [0,1]^d 的盒内搜索）：
  params="beta_delta"（默认，d=336）：[Δβ(324), Δδ(12)]
      Δβ = (2z−1)·Δmax；β = clip(β₀+Δβ, 0, 0.99)，行和 >1 时整行缩放回单纯形；
      Δδ = (2z−1)·Δmax；δ = clip(δ₀+Δδ, 0.01, 3.0)
  params="beta_delta_theta"（可选，d=444）：追加 Δθ(108)，θ = clip(θ₀+Δθ, 0.05, 1.0)
  Δmax = 0.6（盒半宽；>0.30 使 D 约束可能被违反，从而让 μ_D 惩罚真正起作用）。

参数模式 param_mode（v2.1 新增，见 SPEC.md「低秩参数化」）：
  "full"（默认，向后兼容）：上述逐规则 Δβ(324)。
  "grouped"（低秩）：只搜索 G 个**组级共享偏移** Δβ_g ∈ R^{G×3}，
      β_r = clip(β₀_r + Δβ_{g(r)}, 0, 0.99)，行和 >1 时整行缩放。
      维度 = 3G + n_delta（G=12 时 48 维，vs full 的 336 维）。
      [ASSUMPTION A-OPT-7] 共享的是**偏移向量**而非绝对信念：LLM 先验组内的差异
      被保留（z=0.5 时 β≡β₀、D_β=0、先验严格在解空间内），优化只学"组级共同
      调整方向"。若改为共享绝对 β，则组内 β₀ 必须取均值，先验会被投影改变，
      λ→∞ 不再等价于"LLM 说了算"。
      分组键见 make_group_map()：每个 MBRB 内按"档位和"排序后等频切 n_sub 段。

[ASSUMPTION A-OPT-1] 优化器选择：创新方案 §3.4 写"PSO/差分进化 + SGD"，用户包报告
  自述 SPSA，指令要求 CMA-ES——三者不一致。本实现默认 CMA-ES（全局搜索稳健、
  对 336 维可扩展），SPSA 作为 --optimizer spsa 备选（复现包内自述优化器）。
[ASSUMPTION A-OPT-2] μ_D = μ_CiR = 1.0（指令未给数值；两者与 NLL/λ 项同量级，
  实测约束项在 0~0.3 之间，不会淹没数据项）。
[ASSUMPTION A-OPT-3] CiR 代理（指令给定）：每条规则至少一个类别 β ≥ 0.5 的规则
  占比；软下限 = 先验 CiR 值（优化不允许把"有明确指向的规则"比例降到先验以下）。
  包内 CiR 公式缺失（llm_rules.json validation.cir={}），其 0.8167 不可复算；
  创新方案的 CiRB ≥ 0.95 同样无公式，本实现不实现（列入 SPEC 欠定项）。
[ASSUMPTION A-OPT-4] 模型选择：按创新方案"验证集 AUC 最高"选模（每 val_every 代
  在分布均值上评估验证集 macro-OvR AUC），而非取训练损失最小的解（防止过拟合）。

输入：forward_fn 调用协议 beliefs = forward_fn(data, theta, delta, beta) -> (B,3) torch
输出：run_cmaes / run_spsa 返回 (best_z, best_val_auc, log_dict)
依赖：torch、brb.pcmaes（paper1 的独立复制件，torch 后端，禁 numpy.linalg）
"""
import json
import os
import time

import numpy as np
import torch

from p2_infer import STATES

EPS = 1e-6
D_CAP = 0.30          # 创新方案 §3.4 规则级改动率硬上限
DELTA_MAX = 0.6       # 盒半宽（>0.30，使 D 惩罚可能激活）


def rule_change_rate(theta, theta0):
    """D_θ = (1/|R|) Σ_r |θ_r−θ_r⁰|/max(θ_r⁰,ε)（创新方案 §3.4 原式）。"""
    theta = np.asarray(theta, dtype=np.float64)
    theta0 = np.asarray(theta0, dtype=np.float64)
    return float(np.mean(np.abs(theta - theta0) / np.maximum(np.abs(theta0), EPS)))


def belief_change_rate(beta, beta0):
    """D_β = (1/|R|) Σ_r Σ_s|β_rs−β_rs⁰| / max(Σ_s β_rs⁰, ε)（§3.4"同样取规则级平均"）。

    [ASSUMPTION A-OPT-6] 创新方案只给 D_θ 的公式，β 的归一化方式未给；本实现取
    "每规则信念向量的相对 L1 改动，再对规则平均"，与 D_θ 的结构同构。"""
    beta = np.asarray(beta, dtype=np.float64)
    beta0 = np.asarray(beta0, dtype=np.float64)
    num = np.abs(beta - beta0).sum(1)
    den = np.maximum(np.abs(beta0).sum(1), EPS)
    return float(np.mean(num / den))


def cir_proxy(beta):
    """CiR 代理：max_s β_rs ≥ 0.5 的规则占比（指令给定）。"""
    return float(np.mean(np.asarray(beta).max(1) >= 0.5))


def make_group_map(levels, group_of, n_sub=3):
    """低秩参数化的分组映射：规则 -> 共享组。

    分组依据（两级复合键）：
      1) 一级键 = MBRB 组号（X1 学习投入 / X2 成绩 / X3 资源使用 / X4 互动）；
      2) 二级键 = 该规则在组内的"整体档位水平"：先按档位和 sum(l1,l2,l3) 排序，
         和相同时按档位元组字典序，再在每个 MBRB 内部**等频**切成 n_sub 段
         （n_sub=3 -> 低/中/高整体档位，每段 9 条）。
    这样每组共享的 β 有明确语义："同一维度上、同类整体档位水平的规则，其
    信念调整方向应当一致"。

    参数：levels:(L,M) int 组内档位；group_of:(L,) int 组号；n_sub:int 每组分段数。
    返回：(gmap:(L,) int 全局组索引 ∈ [0, n_groups), n_groups:int)。
    """
    levels = np.asarray(levels)
    group_of = np.asarray(group_of)
    L = levels.shape[0]
    gmap = np.full(L, -1, dtype=np.int64)
    n_groups = 0
    for g in sorted(np.unique(group_of)):
        idx = np.where(group_of == g)[0]
        order = idx[np.lexsort((levels[idx, 2], levels[idx, 1], levels[idx, 0],
                                levels[idx].sum(1)))]
        for seg, part in enumerate(np.array_split(order, n_sub)):
            gmap[part] = n_groups + seg
        n_groups += n_sub
    assert (gmap >= 0).all(), "存在未分组的规则"
    return gmap, n_groups


class AnchoredProblem:
    """锚定优化问题：编解码 + 目标函数 + 验证集评估。"""

    def __init__(self, forward_fn, train_data, y_train, val_data, y_val,
                 theta0, delta0, beta0, lam=0.1, mu_d=1.0, mu_cir=1.0,
                 cir0=None, params="beta_delta", contrib=None, fit_n=6000, fit_seed=0,
                 param_mode="full", group_map=None, d_cap=D_CAP):
        self.forward_fn = forward_fn          # (data, theta, delta, beta, contrib) -> beliefs
        self.train_data = train_data
        self.y_train = torch.as_tensor(np.asarray(y_train), dtype=torch.long)
        self.val_data = val_data
        self.y_val = np.asarray(y_val)
        self.theta0 = np.asarray(theta0, dtype=np.float64)
        self.delta0 = np.asarray(delta0, dtype=np.float64)
        self.beta0 = np.asarray(beta0, dtype=np.float64)
        self.lam = float(lam)
        self.mu_d = float(mu_d)
        self.mu_cir = float(mu_cir)
        self.d_cap = float(d_cap)     # 保真上限（默认 0.30；松弛消融用 0.5）
        self.params = params
        self.contrib = contrib
        self.cir0 = cir_proxy(self.beta0) if cir0 is None else float(cir0)
        self.fit_n = int(fit_n)
        self.fit_seed = int(fit_seed)
        self.n_beta = self.beta0.size
        self.n_delta = self.delta0.size
        self.n_theta = self.theta0.size

        # ---- 参数模式：full（逐规则）/ grouped（组级共享偏移）----
        self.param_mode = param_mode
        if param_mode == "grouped":
            if group_map is None:
                raise ValueError("grouped 模式必须提供 group_map（见 make_group_map）")
            gmap = np.asarray(group_map, dtype=np.int64)
            assert gmap.shape[0] == self.beta0.reshape(-1, 3).shape[0], "group_map 长度与规则数不符"
            self.group_map = gmap
            self.n_groups = int(gmap.max()) + 1
            self.n_beta = 3 * self.n_groups          # 只搜索组级偏移
        else:
            self.group_map, self.n_groups = None, None

        self.dim = {"beta_delta": self.n_beta + self.n_delta,
                    "beta_delta_theta": self.n_beta + self.n_delta + self.n_theta}[params]
        self._n_evals = 0
        self.fit_data = self._subsample(train_data, np.asarray(y_train), fit_n, fit_seed)
        self.y_fit = None  # 由 _nll 使用 fit_data 对应标签（见 _subsample 存于 self._y_fit）

    def _subsample(self, data, y, n, seed):
        """[ASSUMPTION A-OPT-5] 优化目标在训练折的分层子样本上评估（默认 n=6000）以控制
        成本（实测全量 21k 需 215 ms/次，6000 约 65 ms/次）；模型选择仍在完整验证集上。
        n<=0 或 n>=len(y) 时用全量。"""
        if n <= 0 or n >= len(y):
            self._y_fit = torch.as_tensor(y, dtype=torch.long)
            return data
        rng = np.random.RandomState(seed)
        sel = []
        for c in np.unique(y):
            pos = np.where(y == c)[0]
            rng.shuffle(pos)
            k = max(1, int(round(n * len(pos) / len(y))))
            sel.append(pos[:k])
        sel = np.sort(np.concatenate(sel))
        self._y_fit = torch.as_tensor(y[sel], dtype=torch.long)
        if isinstance(data, dict):
            return {k: v[torch.as_tensor(sel)] for k, v in data.items()}
        return torch.as_tensor(np.asarray(data))[torch.as_tensor(sel)]

    # ---------- 编解码 ----------
    def decode(self, z):
        """z ∈ [0,1]^d -> (theta, delta, beta)（numpy）。

        grouped 模式：d_beta 是 G 个组级偏移（G×3），按 group_map 广播到组内全部规则；
        推理侧（IBRNet / FlatBRB）拿到的仍是逐规则 β(L,3)，故下游无需改动。
        """
        z = np.asarray(z, dtype=np.float64)
        off = 0
        d_beta = (2.0 * z[off:off + self.n_beta] - 1.0) * DELTA_MAX
        off += self.n_beta
        if self.param_mode == "grouped":
            d_rules = d_beta.reshape(self.n_groups, 3)[self.group_map]   # (L,3)
        else:
            d_rules = d_beta.reshape(-1, 3)                              # (L,3)
        beta = self.beta0.reshape(-1, 3) + d_rules
        beta = np.clip(beta, 0.0, 0.99)
        s = beta.sum(1, keepdims=True)
        beta = np.where(s > 1.0, beta / np.maximum(s, 1e-12), beta)
        d_delta = (2.0 * z[off:off + self.n_delta] - 1.0) * DELTA_MAX
        off += self.n_delta
        delta = np.clip(self.delta0 + d_delta, 0.01, 3.0)
        theta = self.theta0
        if self.params == "beta_delta_theta":
            d_theta = (2.0 * z[off:off + self.n_theta] - 1.0) * DELTA_MAX
            theta = np.clip(self.theta0 + d_theta, 0.05, 1.0)
        return theta, delta, beta

    # ---------- 目标函数 ----------
    def _nll(self, theta, delta, beta):
        bel = self.forward_fn(self.fit_data, theta, delta, beta, self.contrib)
        y = self._y_fit
        p = bel.clamp(min=1e-12).log()
        return float(-p[torch.arange(len(y)), y].mean())

    def loss_z(self, z):
        theta, delta, beta = self.decode(z)
        loss = self._nll(theta, delta, beta)
        if self.lam > 0:
            loss += self.lam * float(np.abs(beta - self.beta0.reshape(-1, 3)).mean())
        if self.mu_d > 0:
            d_beta = belief_change_rate(beta, self.beta0)
            loss += self.mu_d * max(0.0, d_beta - self.d_cap)
        if self.mu_cir > 0:
            cir = cir_proxy(beta)
            loss += self.mu_cir * max(0.0, self.cir0 - cir)
        self._n_evals += 1
        return float(loss)

    def loss_batch(self, Z):
        """Z: (λ, d) -> (λ,) 损失（PCMAES.run/tell 需要批量接口）。"""
        Z = np.atleast_2d(np.asarray(Z, dtype=np.float64))
        return np.array([self.loss_z(row) for row in Z])

    # ---------- 验证集评估（模型选择用） ----------
    def val_auc(self, z):
        theta, delta, beta = self.decode(z)
        bel = self.forward_fn(self.val_data, theta, delta, beta, self.contrib).numpy()
        return macro_ovr_auc(self.y_val, bel)

    def diagnostics(self, z):
        theta, delta, beta = self.decode(z)
        return {"D_theta": rule_change_rate(theta, self.theta0),
                "D_beta": belief_change_rate(beta, self.beta0),
                "CiR": cir_proxy(beta),
                "train_loss": self.loss_z(z)}


def macro_ovr_auc(y, prob):
    """macro OvR AUC（sklearn；单类缺失时退化为 accuracy 口径并标注）。"""
    from sklearn.metrics import roc_auc_score
    y = np.asarray(y)
    prob = np.asarray(prob)
    try:
        return float(roc_auc_score(y, prob, multi_class="ovr", average="macro"))
    except ValueError:
        return float((prob.argmax(1) == y).mean())


def run_cmaes(problem, seed=0, max_gen=50, popsize=10, sigma0=0.3, val_every=8,
              patience=60, verbose=False, tag=""):
    """CMA-ES（brb.pcmaes.PCMAES，ask/tell 手动循环以支持验证集选模与逐代日志）。

    选模规则（创新方案 §3.4"取满足全部约束且验证集 AUC 最高"）：
      - 候选集 = {先验 z=0.5} ∪ {每 val_every 代的分布均值}；
      - 先按"是否满足 D_θ≤0.30 且 D_β≤0.30"过滤，满足者中取 val AUC 最高；
      - 若无任何候选满足约束（含先验都满足不了的情况），回退到先验。
    先验必须进入候选集：它是零改动的基线，且 D=0 恒满足约束。
    """
    from brb.pcmaes import PCMAES
    es = PCMAES(np.full(problem.dim, 0.5), sigma0=sigma0, popsize=popsize, seed=seed,
                min_bound=0.0, max_bound=1.0)
    t0 = time.time()
    z0 = np.full(problem.dim, 0.5)
    # --- 先验作为第一个候选 ---
    v0 = problem.val_auc(z0)
    d0 = problem.diagnostics(z0)
    ok0 = (d0["D_theta"] <= problem.d_cap) and (d0["D_beta"] <= problem.d_cap)
    best_z, best_val, best_gen = z0.copy(), v0, 0
    best_ok = ok0
    log = {"optimizer": "cmaes", "tag": tag, "seed": seed, "dim": problem.dim,
           "param_mode": problem.param_mode,
           "n_beta_dim": problem.n_beta,
           "n_beta_groups": problem.n_groups,
           "sigma0": sigma0,
           "lambda": problem.lam, "mu_d": problem.mu_d, "mu_cir": problem.mu_cir,
           "d_cap": problem.d_cap,
           "cir0": problem.cir0, "popsize": es.lam, "max_gen": max_gen,
           "selection": "constraint_filtered_val_auc",
           "generations": [{"gen": -1, "note": "prior candidate", "val_auc": round(v0, 5),
                            "constraint_ok": bool(ok0),
                            **{k: round(x, 5) for k, x in d0.items()}}]}
    no_improve = 0
    prev = np.inf
    for gen in range(max_gen):
        X = es.ask()
        f = problem.loss_batch(X)
        es.tell(X, f)
        m = es.m.detach().cpu().numpy()
        if gen % val_every == 0 or gen == max_gen - 1:
            v = problem.val_auc(m)
            diag = problem.diagnostics(m)
            ok = (diag["D_theta"] <= problem.d_cap) and (diag["D_beta"] <= problem.d_cap)
            better = (ok and not best_ok) or (ok == best_ok and v > best_val)
            if better:
                best_val, best_z, best_gen, best_ok = v, m.copy(), gen, ok
                no_improve = 0
            else:
                no_improve += 1
            log["generations"].append(
                {"gen": gen, "best_train_loss": float(es.best_f), "sigma": es.sigma,
                 "val_auc": round(v, 5), "constraint_ok": bool(ok),
                 **{k: round(x, 5) for k, x in diag.items()}})
            if verbose and gen % 20 == 0:
                print(f"  [cmaes {tag}] gen {gen:3d} loss={es.best_f:.4f} "
                      f"val_auc={v:.4f} D_beta={diag['D_beta']:.3f} "
                      f"CiR={diag['CiR']:.3f} ok={ok} sigma={es.sigma:.3f}", flush=True)
        if prev - es.best_f < 1e-10:
            no_improve += 1
        else:
            no_improve = 0
        prev = es.best_f
        if no_improve >= patience and gen > 30:
            break
    log["best_gen"] = best_gen
    log["best_val_auc"] = round(float(best_val), 5)
    log["best_constraint_ok"] = bool(best_ok)
    log["wall_sec"] = round(time.time() - t0, 1)
    log["n_fitness_evals"] = problem._n_evals
    return best_z, float(best_val), log


def run_spsa(problem, seed=0, iters=800, a=0.15, c=0.08, val_every=50, tag=""):
    """SPSA（用户包报告自述优化器；备选，用于复现对比）。"""
    rng = np.random.RandomState(seed)
    z = np.full(problem.dim, 0.5)
    best_z, best_val = z.copy(), -np.inf
    t0 = time.time()
    log = {"optimizer": "spsa", "tag": tag, "seed": seed, "dim": problem.dim,
           "lambda": problem.lam, "mu_d": problem.mu_d, "mu_cir": problem.mu_cir,
           "cir0": problem.cir0, "iters": iters, "generations": []}
    for t in range(1, iters + 1):
        delta = rng.choice([-1.0, 1.0], size=problem.dim)
        at = a / (t + 10) ** 0.6
        ct = c / t ** 0.101
        zp = np.clip(z + ct * delta, 0, 1)
        zm = np.clip(z - ct * delta, 0, 1)
        fp, fm = problem.loss_z(zp), problem.loss_z(zm)
        g = (fp - fm) / (2 * ct * delta)
        z = np.clip(z - at * g, 0, 1)
        if t % val_every == 0 or t == iters:
            v = problem.val_auc(z)
            if v > best_val:
                best_val, best_z = v, z.copy()
            diag = problem.diagnostics(z)
            log["generations"].append(
                {"iter": t, "loss": round(float(problem.loss_z(z)), 5),
                 "val_auc": round(v, 5), **{k: round(x, 5) for k, x in diag.items()}})
    log["best_val_auc"] = round(float(best_val), 5)
    log["wall_sec"] = round(time.time() - t0, 1)
    log["n_fitness_evals"] = problem._n_evals
    return best_z, float(best_val), log


def save_log(log, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(log, f, ensure_ascii=False)
