"""BRB 超参数网格：参考值构建 + 单次配置评估（可多进程）。

网格维度
--------
n_ref      : 每个前件属性的参考值个数 {3,4,5}
ref_scheme : 参考值取值方式 {uniform 等距, quantile 分位}
init       : 初始信念度 {data 数据驱动核加权, uniform 1/N}
sigma0     : P-CMA-ES 初始步长 {0.3, 0.5, 0.8}
"""
import numpy as np
import torch

from brb.core import BeliefRuleBase
from brb.pcmaes import PCMAES
from brb.datasets import load

# ---- 网格 ----
N_REF_GRID = [3, 4, 5]
REF_SCHEME_GRID = ["uniform", "quantile"]
INIT_GRID = ["data", "uniform"]
SIGMA0_GRID = [0.3, 0.5, 0.8]
MAX_DIM = 800          # CMA-ES 搜索维度上限，超出则跳过该配置
DEFAULT_TRAIN_CAP = 1500   # 大数据集拟合时的训练样本上限
DELTA_FLOOR_W = 50.0   # δ̄ 硬下界违规惩罚权重（v23）：relu(floor-δ̄) 上限 0.1*M，
                       # 乘 50 后最大 15，相对 NLL(~0.5-1) 与 λβ 惩罚(≤1) 主导量级


def grid_configs():
    for nr in N_REF_GRID:
        for sc in REF_SCHEME_GRID:
            for it in INIT_GRID:
                for sg in SIGMA0_GRID:
                    yield dict(n_ref=nr, ref_scheme=sc, init=it, sigma0=sg)


def build_refs(X, n_ref, scheme, _min_gap_ratio=1e-6):
    """构造每个属性的参考值集合（严格递增）。

    quantile 方案在取值高度离散的属性上会退化：若属性的唯一值个数 < n_ref，
    多个分位点落在同一个值上，相邻参考值间距趋于 0，隶属度函数的支撑区间坍缩，
    几乎所有样本都匹配不到任何规则。此时自动回退到 uniform，避免产生无效配置。
    """
    refs = []
    for i in range(X.shape[1]):
        col = X[:, i]
        lo, hi = float(col.min()), float(col.max())
        span = hi - lo
        if span < 1e-12:                       # 常量属性
            refs.append(np.linspace(lo - 1e-9, hi + 1e-9, n_ref).astype(np.float64))
            continue
        a = np.quantile(col, np.linspace(0.0, 1.0, n_ref)) if scheme == "quantile" \
            else np.linspace(lo, hi, n_ref)
        a = np.asarray(a, dtype=np.float64)
        if np.diff(a).min() < _min_gap_ratio * span:      # 分位点重复 -> 回退
            a = np.linspace(lo, hi, n_ref)
        refs.append(a.astype(np.float64))
    return refs


def build_cons_refs(y, n_cons, scheme="uniform"):
    lo, hi = float(y.min()), float(y.max())
    span = hi - lo
    if span < 1e-12:
        return np.linspace(lo - 1e-9, hi + 1e-9, n_cons).astype(np.float64)
    if scheme == "quantile":
        a = np.asarray(np.quantile(y, np.linspace(0.0, 1.0, n_cons)), dtype=np.float64)
        if np.diff(a).min() < 1e-6 * span:      # 同上，离散标签也需回退
            a = np.linspace(lo, hi, n_cons)
    else:
        a = np.linspace(lo, hi, n_cons)
    for k in range(1, len(a)):
        if a[k] - a[k - 1] < 1e-9:
            a[k] = a[k - 1] + 1e-9
    return a.astype(np.float64)


def is_degenerate(X, n_ref):
    """旧版 quantile 参考值是否已退化（即本次修复是否改变了该配置）。"""
    X = np.asarray(X, dtype=np.float64)
    for i in range(X.shape[1]):
        col = X[:, i]
        span = col.max() - col.min()
        if span < 1e-12:
            continue
        a = np.quantile(col, np.linspace(0.0, 1.0, n_ref))
        if np.diff(a).min() < 1e-6 * span:
            return True
    return False


def make_brb(X, y, cfg, n_cons, device="cpu", dtype=torch.float64, A_init=None):
    """A_init：可选的 list[np.array(n_ref)]，**外部注入前件参考值切点**
    （SmartRisk 式约束 LLM：LLM 只输出属性映射，不碰规则/信念）。
    None 时走原有 uniform/quantile 划分（默认 None，历史结果逐位可复现）。
    """
    refs = build_refs(X, cfg["n_ref"], cfg["ref_scheme"])
    if A_init is not None:
        refs = [np.asarray(a, dtype=np.float64) for a in A_init]
        assert len(refs) == X.shape[1], "A_init 长度应等于特征数"
        for a in refs:
            assert len(a) == cfg["n_ref"], "每个特征的参考值数应等于 n_ref"
            assert np.all(np.diff(a) > 0), "参考值必须严格递增"
    if cfg["ref_scheme"] == "quantile":
        cons = build_cons_refs(y, n_cons, "quantile")
    else:
        cons = build_cons_refs(y, n_cons, "uniform")
    return BeliefRuleBase(refs, cons, device=device, dtype=dtype), refs, cons


def _sample_losses(brb, Xt, task, yt, onehot, Z):
    """返回 (pop, n) 的**样本级**损失（供组加权聚合用）。"""
    if task == "reg":
        yh, _ = brb.batch_predict_sparse(Xt, *brb.project_batch(Z))
        return ((yh - yt.unsqueeze(0)) ** 2)
    bel = brb.batch_forward_sparse(Xt, *brb.project_batch(Z))
    return -(onehot.unsqueeze(0) * (bel + 1e-12).log()).sum(-1)


def _run_group_dro(es, fitness, g_idx, G, max_gen=300, patience=60, tol=1e-10,
                   eta=0.5, brb=None, Xt=None, task="reg", yt=None, onehot=None):
    """方法一：组级动态加权 CMA-ES（RuleReasoner 的域感知采样思路，
    以 Group-DRO 形式落地，且**只用训练集内部的组**做反馈，无测试泄漏）。

    每代：加权损失 = Σ_g w_g · mean_{i∈g} loss_i；tell 后用当前最优参数
    重算各组损失，按 w_g ∝ w_g·exp(η·L_g/T) 更新（T=平均损失，防数值爆炸），
    并设 0.02/G 下限防止权重塌缩到单一组。
    """
    n = len(g_idx)
    w = np.full(n, 1.0 / n)
    no_improve, prev = 0, np.inf

    def wfitness(pop):
        Z = torch.as_tensor(pop, dtype=brb.dtype, device=brb.device)
        L = _sample_losses(brb, Xt, task, yt, onehot, Z)
        Lw = L * torch.as_tensor(w, dtype=brb.dtype, device=brb.device)
        return (Lw.sum(1) / max(w.sum(), 1e-12)).detach().cpu().numpy()

    for gen in range(max_gen):
        x = es.ask()
        f = np.asarray(wfitness(x), dtype=np.float64)
        cur = es.tell(x, f)
        # ---- 每代后用当前最优参数重算组损失，更新组权重（Group-DRO）----
        if brb is not None:
            bx = torch.as_tensor(es.best_x, dtype=brb.dtype, device=brb.device)
            with torch.no_grad():
                Lb = _sample_losses(brb, Xt, task, yt, onehot,
                                    bx.unsqueeze(0))[0].cpu().numpy()
            Lg = np.array([Lb[g_idx == g].mean() if (g_idx == g).any() else 0.0
                           for g in range(G)])
            T = max(Lg.mean(), 1e-12)
            wg = np.array([w[g_idx == g].mean() if (g_idx == g).any() else 0.0
                           for g in range(G)])
            wg = wg * np.exp(eta * (Lg - Lg.mean()) / T)
            wg = np.clip(wg, 0.02 / max(G, 1), None)
            wg = wg / wg.sum()
            w = wg[g_idx]
        if prev - cur < tol:
            no_improve += 1
        else:
            no_improve = 0
        prev = cur
        if no_improve >= patience:
            break
    return es.best_x, es.best_f


def init_params(brb, X, y, cfg, beta_init=None):
    """返回初始 (theta, delta, beta)。

    beta_init：可选的 (L, N) 数组，用于**外部注入信念先验**（LLM-BRB 路径 A）。
    None 时走原有初始化（默认 None，保证历史结果逐位可复现）。
    """
    if cfg["init"] == "data":
        return brb.init_from_data(X, y)
    N = brb.N
    theta = torch.ones(brb.L, dtype=brb.dtype, device=brb.device)
    delta = torch.ones(brb.M, dtype=brb.dtype, device=brb.device)
    if beta_init is None:
        beta = torch.full((brb.L, N), 1.0 / N, dtype=brb.dtype, device=brb.device)
    else:
        b = np.asarray(beta_init, dtype=np.float64)
        assert b.shape == (brb.L, N), f"beta_init 形状应为 {(brb.L, N)}，实为 {b.shape}"
        # 每行归一化，防止 LLM 输出的微小误差破坏 ER 的完整性约束
        b = np.clip(b, 0.0, None)
        b = b / b.sum(axis=1, keepdims=True)
        beta = torch.as_tensor(b, dtype=brb.dtype, device=brb.device)
    return theta, delta, beta


def cls_metrics(y, pred, K):
    """ACC / macro-P / macro-R / macro-F1。"""
    y = np.asarray(y, dtype=np.int64)
    pred = np.asarray(pred, dtype=np.int64)
    acc = float((y == pred).mean())
    ps, rs = [], []
    for k in range(K):
        tp = float(((pred == k) & (y == k)).sum())
        fp = float(((pred == k) & (y != k)).sum())
        fn = float(((pred != k) & (y == k)).sum())
        p = tp / (tp + fp) if tp + fp > 0 else 0.0
        r = tp / (tp + fn) if tp + fn > 0 else 0.0
        ps.append(p)
        rs.append(r)
    P = float(np.mean(ps))
    R = float(np.mean(rs))
    F1 = 2 * P * R / (P + R) if P + R > 0 else 0.0
    return dict(ACC=acc, Precision=P, Recall=R, F1=F1)


def reg_metrics(y, yhat):
    y = np.asarray(y, dtype=np.float64)
    yhat = np.asarray(yhat, dtype=np.float64)
    err = yhat - y
    mae = float(np.mean(np.abs(err)))
    mse = float(np.mean(err ** 2))
    sst = float(np.sum((y - y.mean()) ** 2))
    r2 = 1 - float(np.sum(err ** 2)) / sst if sst > 0 else float("nan")
    vaf = (1 - np.var(err) / np.var(y)) * 100 if np.var(y) > 0 else float("nan")
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.where(np.abs(y) > 1e-9, np.abs(err) / np.abs(y),
                       np.where(np.abs(err) <= 1e-6, 0.0, np.inf))
    return dict(MAE=mae, MSE=mse, RMSE=float(np.sqrt(mse)), R2=r2, VAF=vaf,
                P10=float(np.mean(rel <= 0.10) * 100))


def _split(n, y, seed, test_ratio=0.2):
    """分层划分（分类）/ 随机划分（回归）。返回 train, test 索引。"""
    rng = np.random.default_rng(seed)
    idx = rng.permutation(n)
    n_test = max(10, int(round(n * test_ratio)))
    return idx[n_test:], idx[:n_test]


def _stratified_split(y, seed, test_ratio=0.2):
    rng = np.random.default_rng(seed)
    tr, te = [], []
    for k in np.unique(y):
        idx = np.where(y == k)[0]
        rng.shuffle(idx)
        n_te = max(1, int(round(len(idx) * test_ratio)))
        te.append(idx[:n_te])
        tr.append(idx[n_te:])
    return np.concatenate(tr), np.concatenate(te)


def _group_split(groups, y=None, holdout=None, seed=0, min_group_n=10,
                 min_train_n=30):
    """分组留出划分（LOGO / LODO）。返回 (tr, te, holdout_used)。

    与 _split / _stratified_split 的区别：**测试集是完整的一组（或几组）**，
    训练集不含该组的任何样本 —— 这才是真正的分布外（跨上下文）外推。

    参数
    ----
    groups   : 长度 n 的分组标签数组（school / Course / Course ID ...）
    y        : 标签，仅用于诊断（检查训练集是否覆盖全部类别）
    holdout  : 指定留出的组标签；None 时按 seed 轮转选组
    seed     : holdout=None 时决定选哪一组（u[seed % len(u)]）
    min_group_n : 组内样本数下限，比它小的组直接跳过（避免 n=2 组的极端外推）
    min_train_n : 训练集样本数下限，不足则跳过

    返回
    ----
    tr, te   : 索引数组（互斥且并集为全集）
    holdout_used : 实际留出的组标签；若因太小被跳过则返回 None（调用方应跳过该折）
    """
    g = np.asarray(groups)
    u = sorted(set(g.tolist()))
    if holdout is not None:
        ho = holdout
    else:
        ho = u[int(seed) % len(u)]
    m = (g == ho)
    if m.sum() < min_group_n or (~m).sum() < min_train_n:
        return None, None, None
    te = np.where(m)[0]
    tr = np.where(~m)[0]
    return tr, te, ho


def _all_group_folds(groups, **kw):
    """枚举所有可用的分组留出折。返回 [(holdout, tr, te), ...]（已剔除过小组）。"""
    g = np.asarray(groups)
    out = []
    for ho in sorted(set(g.tolist())):
        tr, te, used = _group_split(g, holdout=ho, **kw)
        if used is not None:
            out.append((used, tr, te))
    return out


def evaluate_config(ds_key, cfg, seed, max_gen=300, patience=60, tol=1e-10,
                    train_cap=DEFAULT_TRAIN_CAP, device="cpu", dtype=None,
                    es_device=None, es_dtype=None, popsize=None,
                    groups=None, holdout=None, beta_init=None,
                    A_init=None, group_dro=False, dro_eta=0.5,
                    restrict_to=None, return_pred=False,
                    return_beliefs=False, return_params=False,
                    return_trace=False, beta_prior=None,
                    fidelity_lam=0.0, fidelity_mu=0.0,
                    fidelity_mask=None,
                    delta_prior=None, delta_lam=0.0, delta_floor=0.0):
    """在单个划分上训练并评估一个网格配置。返回 dict(metrics + 元信息)。

    beta_prior / fidelity_lam / fidelity_mu（v17 语义保真度约束，默认全关闭
    = 历史行为逐位不变）：在 CMA-ES 的适应度中加入
        L = L_pred + λ·mean|β_opt − β_prior|₁ + μ·mean 1[argmax 翻转]
    其中 β_prior 是外部给定的（LLM）语义先验，fidelity_mask 限定只在先验
    实际覆盖的规则行上施加约束（未覆盖行不惩罚，避免约束"发明"语义）。

    delta_prior / delta_lam / delta_floor（v23 δ̄ 通道约束，默认全关闭
    = 历史行为逐位不变）：在适应度中加入
        L = L_pred + λ_δ·||δ̄_opt − δ̄_prior||₁ + W·Σ relu(δ̄_floor − δ̄_opt)
    其中 δ̄ = δ/max(δ) 是归一化属性权重（core.py::activation 实际使用的形式），
    δ̄_prior 通常取初始化口径的均匀向量 [1/M]*M；delta_floor 是硬下界
    （W=DELTA_FLOOR_W=50，违规惩罚主导量级，阻止任何属性权重被压到接近零，
    即阻止"前件绕过/bypass"型语义消解）。仅分类分支实现（回归分支的
    batch_predict_sparse 不解包 delta，暂不支持）。
    """
    """在单个划分上训练并评估一个网格配置。返回 dict(metrics + 元信息)。

    dtype=None 时自动选择：GPU 用 float32（A5000 的 FP64 吞吐仅 FP32 的 1/32），
    CPU 用 float64。ER 融合已改为对数域实现，float32 下不会下溢。

    es_device / es_dtype 控制 CMA-ES 优化器运行在哪里。默认与 BRB 前端一致。
    实测：让优化器与前向同处 GPU 可避免每代搬运种群（λ×d），端到端再快 4~9 倍。

    groups / holdout（LODO 外部验证，默认 None = 完全不影响历史行为）：
      groups 非 None 时改用分组留出划分替代随机划分，实现跨上下文（跨学校/
      跨课程）分布外外推。holdout 指定留出哪一组，None 则按 seed 轮转。
      结果 dict 会带上 holdout / n_train / n_test，便于事后追溯。
    """
    # 默认精度策略（由 precision_check.py 实测确定）：
    #   GPU  -> 前向 float64 + 优化器 float32（"混合B"），相对 CPU-f64 加速 1.1~6.2x
    #           且测试集指标与 CPU 基准一致；若前向也用 float32，
    #           por_early_cls 这类弱信号分类任务会退化成预测多数类（F1 0.216 -> 0.054）。
    #   CPU  -> 全程 float64
    if dtype is None:
        dtype = torch.float64
    if es_device is None:
        es_device = device
    if es_dtype is None:
        es_dtype = torch.float32 if es_device != "cpu" else torch.float64
    d = load(ds_key)
    X, y, task = d["X"], d["y"], d["task"]
    n = len(y)
    # restrict_to：样本索引白名单。用于"训练集内部的组留出诊断"——
    # 先把数据限制在训练集内，再按组留出，确保内层诊断不接触测试折。
    if restrict_to is not None:
        restrict_to = np.asarray(restrict_to, dtype=np.int64)
        X, y = X[restrict_to], y[restrict_to]
        n = len(y)
        d = dict(d)
        d["groups"] = (np.asarray(d["groups"])[restrict_to]
                       if d.get("groups") is not None else None)
    holdout_used = ""
    if groups is not None:
        # LODO：整组留出。groups 优先取调用方传入，其次取数据集自带的分组元数据。
        # restrict_to 生效时，d["groups"] 已被限制到同一批样本内，
        # 必须用它（调用方传入的全量 groups 会与限制后的数据长度不匹配）。
        if restrict_to is not None:
            g = d["groups"]
        else:
            g = groups if not isinstance(groups, str) else d.get("groups")
        if g is None:
            raise ValueError(f"{ds_key} 无分组元数据，无法做 LODO")
        tr, te, holdout_used = _group_split(g, y, holdout=holdout, seed=seed)
        if holdout_used is None:
            return dict(ds=ds_key, skipped=True, reason="group_too_small",
                        seed=seed, **cfg)
    elif task == "cls":
        tr, te = _stratified_split(y, seed)
    else:
        tr, te = _split(n, y, seed)
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]

    # 大数据集：CMA-ES 拟合用子采样（BRB 是小样本模型，测试集仍为完整 holdout）
    # train_cap=None 表示不截断（样本量效应检验用；默认仍为 1500）
    fit_idx = tr                      # fit 样本在原始数据集中的行号（group_dro 需对齐）
    if train_cap is not None and len(tr) > train_cap:
        rng = np.random.default_rng(seed + 7777)
        sub = rng.choice(len(tr), train_cap, replace=False)
        fit_idx = tr[sub]
        Xfit, yfit = Xtr[sub], ytr[sub]
    else:
        Xfit, yfit = Xtr, ytr

    brb, refs, cons = make_brb(Xfit, yfit, cfg, d["n_cons"], device=device,
                               dtype=dtype, A_init=A_init)
    dim = brb.n_params
    if dim > MAX_DIM:
        return dict(ds=ds_key, skipped=True, dim=dim, n_rules=brb.L, **cfg, seed=seed)

    theta0, delta0, beta0 = init_params(brb, Xfit, yfit, cfg, beta_init=beta_init)
    x0 = brb.pack(theta0, delta0, beta0).detach().cpu().numpy().astype(np.float64)
    Xt = torch.as_tensor(Xfit, dtype=brb.dtype, device=brb.device)
    yt = torch.as_tensor(yfit, dtype=brb.dtype, device=brb.device)

    if task == "reg":
        yt_vec = yt
        _bp, _mask = beta_prior, fidelity_mask
        if _bp is not None:
            _bp = torch.as_tensor(np.asarray(_bp), dtype=brb.dtype,
                                  device=brb.device)
            if _mask is None:
                _mask = torch.ones(_bp.shape[0], dtype=torch.bool,
                                   device=brb.device)
            else:
                _mask = torch.as_tensor(np.asarray(_mask), dtype=torch.bool,
                                        device=brb.device)
        _lam, _mu = float(fidelity_lam), float(fidelity_mu)
        _dp = delta_prior
        if _dp is not None:
            _dp = torch.as_tensor(np.asarray(_dp, dtype=np.float64),
                                  dtype=brb.dtype, device=brb.device)
        _dl, _df = float(delta_lam), float(delta_floor)

        def fitness(pop):
            Z = torch.as_tensor(pop, dtype=brb.dtype, device=brb.device)
            th_s, de_s, be_s = brb.project_batch(Z)
            yh, _ = brb.batch_predict_sparse(Xt, th_s, de_s, be_s)
            loss = ((yh - yt_vec.unsqueeze(0)) ** 2).mean(1)
            if _bp is not None and (_lam > 0 or _mu > 0):
                dbe = (be_s - _bp.unsqueeze(0)).abs().sum(-1)   # (P, L)
                pen = _lam * dbe[:, _mask].mean(1)
                if _mu > 0:
                    flip = (be_s.argmax(-1) != _bp.argmax(-1)).float()
                    pen = pen + _mu * flip[:, _mask].mean(1)
                loss = loss + pen
            if _dp is not None and (_dl > 0 or _df > 0):
                mx = de_s.amax(dim=-1, keepdim=True).clamp(min=brb.tiny)
                dbar = de_s / mx                            # (P, M)
                pend = _dl * (dbar - _dp.unsqueeze(0)).abs().sum(-1)
                if _df > 0:
                    pend = pend + DELTA_FLOOR_W * torch.relu(
                        _df - dbar).sum(-1)
                loss = loss + pend
            return loss.detach().cpu().numpy()
    else:
        onehot = torch.nn.functional.one_hot(
            torch.as_tensor(yfit, dtype=torch.long, device=brb.device), brb.N).to(brb.dtype)
        _bp, _mask = beta_prior, fidelity_mask
        if _bp is not None:
            _bp = torch.as_tensor(np.asarray(_bp), dtype=brb.dtype,
                                  device=brb.device)
            if _mask is None:
                _mask = torch.ones(_bp.shape[0], dtype=torch.bool,
                                   device=brb.device)
            else:
                _mask = torch.as_tensor(np.asarray(_mask), dtype=torch.bool,
                                        device=brb.device)
        _lam, _mu = float(fidelity_lam), float(fidelity_mu)
        _dp = delta_prior
        if _dp is not None:
            _dp = torch.as_tensor(np.asarray(_dp, dtype=np.float64),
                                  dtype=brb.dtype, device=brb.device)
        _dl, _df = float(delta_lam), float(delta_floor)

        def fitness(pop):
            Z = torch.as_tensor(pop, dtype=brb.dtype, device=brb.device)
            th_s, de_s, be_s = brb.project_batch(Z)
            bel = brb.batch_forward_sparse(Xt, th_s, de_s, be_s)
            loss = (-(onehot.unsqueeze(0) * (bel + 1e-12).log())
                    .sum(-1).mean(1))
            if _bp is not None and (_lam > 0 or _mu > 0):
                dbe = (be_s - _bp.unsqueeze(0)).abs().sum(-1)   # (P, L)
                pen = _lam * dbe[:, _mask].mean(1)
                if _mu > 0:
                    flip = (be_s.argmax(-1) != _bp.argmax(-1)).float()
                    pen = pen + _mu * flip[:, _mask].mean(1)
                loss = loss + pen
            if _dp is not None and (_dl > 0 or _df > 0):
                # δ̄ = δ/max(δ)（activation 实际使用的归一化属性权重）
                mx = de_s.amax(dim=-1, keepdim=True).clamp(min=brb.tiny)
                dbar = de_s / mx                            # (P, M)
                pend = _dl * (dbar - _dp.unsqueeze(0)).abs().sum(-1)
                if _df > 0:
                    pend = pend + DELTA_FLOOR_W * torch.relu(
                        _df - dbar).sum(-1)
                loss = loss + pend
            return loss.detach().cpu().numpy()

    es = PCMAES(x0, sigma0=cfg["sigma0"], seed=seed, popsize=popsize,
                device=es_device, dtype=es_dtype)
    if group_dro and groups is not None:
        # 方法一（RuleReasoner 思路）：组级动态加权（Group-DRO 风格）。
        # 反馈信号**只来自训练集内部的组**（holdout 组已被 tr/te 切掉），
        # 每代 tell 后用当前最优参数重算各组训练损失，损失高的组获得更高权重，
        # 让优化器更"关注"训练集内表现差的组——零测试集信息泄漏。
        g_tr = np.asarray((groups if not isinstance(groups, str)
                           else d["groups"]))[fit_idx]   # 与 Xfit 行对齐
        g_tr = np.asarray(g_tr).astype(str)
        uniq = sorted(set(g_tr.tolist()))
        g_idx = np.array([uniq.index(v) for v in g_tr.tolist()])
        bx, bf = _run_group_dro(es, fitness, g_idx, len(uniq),
                                max_gen=max_gen, patience=patience,
                                tol=tol, eta=dro_eta, brb=brb, Xt=Xt, task=task,
                                yt=yt, onehot=(onehot if task == "cls" else None))
    else:
        bx, bf = es.run(fitness, max_gen=max_gen, patience=patience, tol=tol)
    z = torch.as_tensor(bx, dtype=brb.dtype, device=brb.device)
    p = brb.project(z)

    Xte_t = torch.as_tensor(Xte, dtype=brb.dtype, device=brb.device)
    if task == "reg":
        yhat, bel = brb.predict(Xte_t, *p)
        m = reg_metrics(yte, yhat.detach().cpu().numpy())
    else:
        bel = brb.forward(Xte_t, *p)
        pred = bel.argmax(1).detach().cpu().numpy()
        m = cls_metrics(yte, pred, brb.N)

    out = dict(ds=ds_key, skipped=False, dim=dim, n_rules=brb.L, gens=len(es.history),
               train_loss=float(bf), seed=seed, n_train=len(tr), n_test=len(te),
               n_fit=len(yfit), holdout=holdout_used,
               n_train_groups=len(set(np.asarray(
                   (d["groups"] if restrict_to is not None else
                    (groups if not isinstance(groups, str) else d["groups"])))[tr].tolist()))
               if groups is not None else 0)
    if return_pred:
        out["pred"] = pred.tolist() if task == "cls" else yhat.detach().cpu().numpy().tolist()
    if return_beliefs and task == "cls":
        out["beliefs"] = bel.detach().cpu().numpy().tolist()   # (n_test, N)
    if return_params:
        # 优化后的参数（规则语义保留率 / 规则冗余度分析用）
        out["theta"] = p[0].detach().cpu().numpy().tolist()
        out["delta"] = p[1].detach().cpu().numpy().tolist()
        out["beta"] = p[2].detach().cpu().numpy().tolist()
        out["n_rules_eff"] = int((p[0] > 1e-3).sum())
    if return_trace and task == "cls":
        # 样本级规则激活数（w 已在 activation 内归一化）
        w = brb.activation(Xte_t, p[0], p[1])
        out["act_w"] = (w > 1e-6).sum(1).tolist()
        out["theta_all"] = p[0].detach().cpu().numpy().tolist()
    out.update(cfg)
    out.update({k: float(v) for k, v in m.items()})
    return out


def _worker(args):
    ds_key, cfg, seed, kw = args
    try:
        return evaluate_config(ds_key, cfg, seed, **kw)
    except Exception as e:  # 单格失败不影响整张网格
        r = dict(ds=ds_key, skipped=False, error=f"{type(e).__name__}: {e}", seed=seed)
        r.update(cfg)
        return r
