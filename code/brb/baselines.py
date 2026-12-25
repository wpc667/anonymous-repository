"""对比基线：BPNN(GPU) / DT / RF / SVM / KNN / LogReg。
与 BRB 网格使用完全相同的划分（seed 一致）。
"""
import numpy as np
import torch
import torch.nn as nn
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression

from brb.datasets import load
from brb.grid import (_split, _stratified_split, _group_split, cls_metrics,
                      reg_metrics)


def _train_bpnn(Xtr, ytr, task, n_out, device, seed=0, epochs=300, hidden=64, lr=1e-2):
    torch.manual_seed(seed)
    Xt = torch.as_tensor(Xtr, dtype=torch.float32, device=device)
    if task == "cls":
        yt = torch.as_tensor(ytr, dtype=torch.long, device=device)
        lossf = nn.CrossEntropyLoss()
    else:
        yt = torch.as_tensor(ytr, dtype=torch.float32, device=device).unsqueeze(1)
        lossf = nn.MSELoss()
    m = nn.Sequential(nn.Linear(Xtr.shape[1], hidden), nn.ReLU(),
                      nn.Linear(hidden, hidden), nn.ReLU(),
                      nn.Linear(hidden, n_out)).to(device)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    m.train()
    for _ in range(epochs):
        opt.zero_grad()
        loss = lossf(m(Xt), yt)
        loss.backward()
        opt.step()
    m.eval()
    return m


def run_baselines(ds_key, seeds=(1000, 1001, 1002), device=None, verbose=False,
                  groups=None, holdouts=None):
    """在所有 seed 划分上跑基线，返回 list[dict(model, seed, metrics...)]。

    groups 非 None 时改用分组留出（LODO），需与 evaluate_config 用同一 holdout 组
    才可比。holdout 组由 seed 轮转决定：u[seed % len(u)]。

    holdouts 非 None 时**显式指定留出组**（推荐）：可用折数 < 总组数时（如 hese_reg
    4 折 / 9 组），seed 轮转 u[0..n_folds-1] 会漏掉实际可用的折——因为排序后的前
    n_folds 个组里可能有多个 n<min_group_n 被跳过，导致只跑出 1 折。LODO 对照
    必须用这个参数逐折枚举，才能与 BRB 的折严格对齐。
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"
    d = load(ds_key)
    X, y, task = d["X"], d["y"], d["task"]
    n = len(y)
    g = None
    if groups is not None:
        g = groups if not isinstance(groups, str) else d.get("groups")
        if g is None:
            raise ValueError(f"{ds_key} 无分组元数据，无法做 LODO")

    # 标准化（树模型无所谓，SVM/KNN/BPNN 需要）
    mu, sd = X.mean(0), X.std(0) + 1e-12
    Xs = (X - mu) / sd

    rows = []
    if holdouts is not None:
        # 显式枚举：每个 holdout 组作为一个"seed"。
        # 组标签可能是任意值（如 Course=171），不能直接当 random_state 用，
        # 故映射成组内整数索引来驱动随机性，标签本身另存到 holdout 字段。
        u_all = sorted(set(np.asarray(g).tolist()))
        seed_of = {h: i for i, h in enumerate(u_all)}
        seeds = [seed_of[h] for h in holdouts]
        ho_label = {seed_of[h]: h for h in holdouts}
    else:
        ho_label = {}
    for seed in seeds:
        holdout_used = ""
        if g is not None:
            ho_kw = {"holdout": ho_label[seed]} if holdouts is not None else {"seed": seed}
            tr, te, holdout_used = _group_split(g, y, **ho_kw)
            if holdout_used is None:
                continue  # 组太小，该 seed 跳过
        elif task == "cls":
            tr, te = _stratified_split(y, seed)
        else:
            tr, te = _split(n, y, seed)
        Xtr, ytr, Xte, yte = Xs[tr], y[tr], Xs[te], y[te]
        K = d["n_cons"]

        def rec(mname, pred_or_yhat):
            if task == "cls":
                m = cls_metrics(yte, pred_or_yhat, K)
            else:
                m = reg_metrics(yte, pred_or_yhat)
            rows.append(dict(ds=ds_key, model=mname, seed=seed, holdout=holdout_used,
                             n_train=len(tr), n_test=len(te),
                             **{k: float(v) for k, v in m.items()}))

        m = _train_bpnn(Xtr, ytr, task, K if task == "cls" else 1, device, seed=seed)
        with torch.no_grad():
            out = m(torch.as_tensor(Xte, dtype=torch.float32, device=device))
            if task == "cls":
                pred = out.argmax(1).cpu().numpy()
            else:
                pred = out.squeeze(1).cpu().numpy()
        rec("BPNN", pred)

        if task == "cls":
            rec("DT", DecisionTreeClassifier(random_state=seed).fit(Xtr, ytr).predict(Xte))
            rec("RF", RandomForestClassifier(n_estimators=200, random_state=seed)
                .fit(Xtr, ytr).predict(Xte))
            rec("SVM", SVC(kernel="rbf", random_state=seed).fit(Xtr, ytr).predict(Xte))
            rec("KNN", KNeighborsClassifier(n_neighbors=5).fit(Xtr, ytr).predict(Xte))
            rec("LogReg", LogisticRegression(max_iter=2000).fit(Xtr, ytr).predict(Xte))
            rec("Majority", np.full(len(yte), np.bincount(ytr, minlength=K).argmax()))
        else:
            rec("DT", DecisionTreeRegressor(random_state=seed).fit(Xtr, ytr).predict(Xte))
            rec("RF", RandomForestRegressor(n_estimators=200, random_state=seed)
                .fit(Xtr, ytr).predict(Xte))
            rec("SVM", SVR().fit(Xtr, ytr.ravel()).predict(Xte))
            rec("KNN", KNeighborsRegressor(n_neighbors=5).fit(Xtr, ytr).predict(Xte))
            rec("Linear", LinearRegression().fit(Xtr, ytr).predict(Xte))
            rec("MeanBaseline", np.full(len(yte), ytr.mean()))
        if verbose:
            print(f"  [{ds_key} seed={seed}] baselines done", flush=True)
    return rows
