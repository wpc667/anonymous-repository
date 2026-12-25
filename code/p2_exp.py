"""p2_exp.py — paper2 实验入口：CLI 参数化单次运行 + E0–E4 阶段矩阵 + 分片并行。

三件套 + 单库对照的完整实验矩阵（指令阶段八/九）：
  E0  Wang 复现：split=wang（33.3/16.7/50 分层）+ refs=full（用户包口径），
      flat/ibrnet × llm × {none, l1_0.1} + flat × {uniform, random_42, expert} × none
      + 黑箱基线（LR / HistGB / SVM-RBF）——用于 REPORT_V2 的"与原报告对比"一节；
  E1  核心消融：{flat, ibrnet} × {llm, random, uniform, expert} × 5 seeds × 5 folds
      （group_kfold，无优化，refs=train）——随机先验按种子各自生成；
  E2  L1 锚定：flat × llm × {l1_0.0, l1_0.1, l1_0.5, l1_1.0, l1_3.0} × 5 seeds
      × 5 folds（group_kfold）+ none 臂（先验参照）；
  E2G 低秩参数化 λ 扫描（grouped，v2.1 新增，见 SPEC.md）；
  E3  决策层校准：E1/E2 验证集 AUC 选出的 best config × {threshold × 3 种风险分数}
      × 5 seeds × 5 folds（none 臂复用 E1/E2 行，不重复跑）；
  E4  主实验：best config × 5×2 CV × 5 seeds（cv5x2 划分）。

每次运行落盘（指令硬性要求）：
  {output}/{stage}/{tag}/predictions.npz —— 测试集预测概率、真实标签、规则激活
      权重 (N,108)、β(108,3)、θ(108,)、δ(12,)、贡献权重、种子、train/val/test 划分索引；
  {output}/{stage}/{tag}/metrics.json  —— 测试指标 + bootstrap 95% CI + 验证集指标；
  {output}/{stage}/{tag}/optim_log.json / calib_params_{kind}.json —— 有优化/校准时；
  {output}/{stage}/summary_{shard}.csv  —— 汇总行（分片文件避免写冲突）。

[ASSUMPTION A-EXP-1] refs（参考状态 P10/P50/P90）默认只在训练折上计算（防泄漏）；
  E0 用 refs=full 复现用户包口径。见 p2_infer [ASSUMPTION A-INF-3]。
[ASSUMPTION A-EXP-2] E2 的 l1_0.0（λ=0）保留 μ_D/μ_CiR 约束（否则"纯数据驱动"
  会违反方法自身的可解释性契约，且与 λ>0 配置不可比）；完全无约束变体可用
  --mu-d 0 --mu-cir 0 单跑。
[ASSUMPTION A-EXP-3] best config 按"验证集 macro-OvR AUC 均值最高"选取
  （创新方案 §3.4 收敛判据），在 E1/E2 全部 calibrate=none 行上选取；E3 的 none 臂
  直接引用该行，不重复跑。
[ASSUMPTION A-EXP-4] 线程：每进程 torch.set_num_threads(P2_THREADS，默认 2)，
  阶段矩阵用 --shard/--n-shards 多进程并行（40 核机器建议 8 片）。

用法示例：
  # 单次运行
  python p2_exp.py --arch flat --rules llm --optim none --calibrate none \
      --split group_kfold --seed 0 --fold 0 --output ../results
  # 阶段矩阵（8 片并行中的第 i 片）
  python p2_exp.py --stage E1 --shard 0 --n-shards 8 --output ../results
  python p2_exp.py --stage E2 --shard 3 --n-shards 8 --max-gen 200
"""
import argparse
import csv
import json
import os
import sys
import time
import traceback

import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
torch.set_num_threads(int(os.environ.get("P2_THREADS", "2")))

from p2_calibrate import apply_thresholds, risk_score, save_params, search_thresholds
from p2_data import FEATURES, get_data, get_splits
from p2_flat import FlatBRB
from p2_ibrnet import IBRNet
from p2_metrics import bootstrap_ci, classification_metrics, save_json
from p2_optim import (AnchoredProblem, belief_change_rate, cir_proxy, make_group_map,
                      rule_change_rate, run_cmaes, run_spsa, save_log)
from p2_rules import RuleSet

GROUP_KEYS = ["X1", "X2", "X3", "X4"]
CALIB_KINDS = ["belief_weighted", "entropy", "maxbeta"]

# ---------------------------------------------------------------- 数据/规则缓存
_DF_CACHE = {}
_RS_CACHE = {}


def get_df():
    if "df" not in _DF_CACHE:
        df, X, y = get_data()
        _DF_CACHE.update(df=df, X=X, y=y)
    return _DF_CACHE["df"], _DF_CACHE["X"], _DF_CACHE["y"]


def get_ruleset(source, seed):
    key = (source, seed)
    if key not in _RS_CACHE:
        from p2_rules import load_package
        if source == "llm":
            rs, _, _ = load_package()
        elif source == "uniform":
            rs, _, _ = load_package()
            rs = rs.uniform_beliefs()
        elif source == "random":
            rs = RuleSet.load(os.path.join(HERE, "..", "data",
                                           f"p2_rules_random_{seed}.json"))
        elif source == "expert":
            _, rs, _ = load_package()
        else:
            raise ValueError(f"未知规则来源: {source}")
        _RS_CACHE[key] = rs
    return _RS_CACHE[key]


def build_refs(X, tr_idx, mode="train", quantiles=(10, 50, 90)):
    """参考状态。mode=train（默认，防泄漏）只用训练折；full 用全量（用户包口径）。"""
    from p2_infer import reference_states
    refs_idx = reference_states(X, None if mode == "full" else tr_idx, quantiles)
    return {FEATURES[i]: refs_idx[i] for i in range(len(FEATURES))}


def get_split(mode, seed, fold):
    """返回 (train, val, test) 索引数组。
    mode="inline"：对当前（可能已抽样的）数据取 arange——冒烟测试用
    （500 样本上训练=验证=测试，与诊断报告冒烟口径一致）。"""
    if mode == "inline":
        _, _, y = get_df()
        idx = np.arange(len(y))
        return idx, idx, idx
    splits = get_splits(mode)
    s = splits[str(seed)]
    if mode == "group_kfold":
        sp = s[str(fold)]
    elif mode == "cv5x2":
        rep, half = divmod(fold, 2)
        sp = s[str(rep)][str(half)]
    else:
        sp = s
    return (np.asarray(sp["train"]), np.asarray(sp["val"]), np.asarray(sp["test"]))


# ---------------------------------------------------------------- 单次运行

def run_one(cfg, outroot, verbose=False):
    """执行一次实验并落盘。cfg 键见 iter_configs。返回汇总行 dict。"""
    t0 = time.time()
    df, X, y = get_df()
    tr, va, te = get_split(cfg["split"], cfg["seed"], cfg.get("fold", 0))
    rules_seed = cfg.get("rules_seed", cfg["seed"] if cfg["rules"] == "random" else 42)
    rs = get_ruleset(cfg["rules"], rules_seed)
    refs = build_refs(X, tr, cfg.get("refs_mode", "train"))
    arch = cfg["arch"]

    if arch == "ibrnet":
        if not rs.groups:
            raise ValueError("ibrnet 需要分层规则集（llm/random/uniform）；expert 仅支持 flat")
        model = IBRNet(rs, refs, gamma=cfg.get("gamma", 0.0))
        membs = model.memberships(X)
        contrib = model.contrib0
        train_data = {k: membs[k][tr] for k in membs}
        val_data = {k: membs[k][va] for k in membs}
        test_data = {k: membs[k][te] for k in membs}
        theta0, delta0, beta0 = (model.theta0.numpy(), model.delta0.numpy(),
                                 model.beta0.numpy())

        def fwd(data, th, dl, bt, cb):
            return model.forward(data, th, dl, bt, cb)[0]
    else:
        rules = rs.flat_rules() if rs.groups else rs.baseline
        group_of = np.repeat(np.arange(4), 27) if rs.groups else None
        model = FlatBRB(rules, refs, group_of,
                        delta0=rs.delta_vector() if rs.groups else None)
        contrib = None
        # 对数隶属度每折只算一次（性能关键：全量重算占单次前向 ~18%）
        log_tr, log_va, log_te = (model.log_members(X[i]) for i in (tr, va, te))
        train_data, val_data, test_data = log_tr, log_va, log_te
        theta0, delta0, beta0 = (model.theta0.numpy(),
                                 rs.delta_vector() if rs.groups else np.ones(2),
                                 model.beta0.numpy())

        def fwd(data, th, dl, bt, cb):
            return model.forward(theta=th, delta=dl, beta=bt, log_memb=data)[0]

    # ---- 低秩参数化的分组映射（v2.1；full 模式为 None）----
    param_mode = cfg.get("param_mode", "full")
    group_map = None
    if param_mode == "grouped" and cfg["optim"] == "l1":
        if rs.groups is None:
            raise ValueError("grouped 低秩参数化需要分层规则集（llm/random/uniform）")
        group_map, _ = make_group_map(model.levels.numpy(),
                                      np.repeat(np.arange(4), 27),
                                      n_sub=cfg.get("n_beta_groups", 3))

    # ---- 优化 ----
    theta, delta, beta = theta0, delta0, beta0
    z = None
    opt_log = None
    val_sel = None
    if cfg["optim"] == "l1":
        prob = AnchoredProblem(
            fwd, train_data, y[tr], val_data, y[va], theta0, delta0, beta0,
            lam=cfg.get("lam", 0.1), mu_d=cfg.get("mu_d", 1.0),
            mu_cir=cfg.get("mu_cir", 1.0), cir0=cir_proxy(beta0),
            params=cfg.get("params", "beta_delta"), contrib=contrib,
            param_mode=param_mode, group_map=group_map, d_cap=cfg.get("d_cap", 0.30))
        if cfg.get("optimizer", "cmaes") == "cmaes":
            z, val_sel, opt_log = run_cmaes(
                prob, seed=cfg["seed"], max_gen=cfg.get("max_gen", 200),
                popsize=cfg.get("popsize"), val_every=cfg.get("val_every", 10),
                sigma0=cfg.get("sigma0", 0.3),
                patience=cfg.get("patience", 60), verbose=verbose, tag=cfg["tag"])
        else:
            z, val_sel, opt_log = run_spsa(
                prob, seed=cfg["seed"], iters=cfg.get("iters", 800), tag=cfg["tag"])
        theta, delta, beta = prob.decode(z)

    # ---- 测试/验证信念 ----
    bel_te = fwd(test_data, theta, delta, beta, contrib).numpy()
    bel_va = fwd(val_data, theta, delta, beta, contrib).numpy()
    m_test = classification_metrics(y[te], bel_te)
    ci = bootstrap_ci(y[te], bel_te, n=cfg.get("bootstrap", 1000), seed=cfg["seed"])
    m_val = classification_metrics(y[va], bel_va)
    diag = {"D_theta": rule_change_rate(theta, theta0),
            "D_beta": belief_change_rate(beta, beta0),
            "CiR": cir_proxy(beta)}

    # ---- 校准 ----
    calib_results = {}
    if cfg["calibrate"] == "threshold":
        for kind in cfg.get("calib_kinds", CALIB_KINDS):
            params = search_thresholds(bel_va, y[va], kind=kind)
            scores_te = risk_score(bel_te, kind, params["w1"], params["w2"])
            pred_te = apply_thresholds(scores_te, params["t_low"], params["t_high"])
            m_cal = classification_metrics(y[te], bel_te, pred=pred_te)
            calib_results[kind] = (m_cal, params)

    # ---- 落盘 ----
    stage_dir = os.path.join(outroot, cfg["stage"])
    run_dir = os.path.join(stage_dir, cfg["tag"])
    os.makedirs(run_dir, exist_ok=True)
    if arch == "ibrnet":
        acts = torch.cat([model.forward(test_data, theta, delta, beta, contrib)[3][k]
                          for k in GROUP_KEYS], dim=1).numpy()
        contrib_np = contrib.numpy()
    else:
        acts = model.forward(theta=theta, delta=delta, beta=beta,
                             log_memb=test_data)[2].numpy()
        contrib_np = np.zeros(0)
    np.savez_compressed(
        os.path.join(run_dir, "predictions.npz"),
        probs=bel_te.astype(np.float32), labels=y[te],
        activations=acts.astype(np.float32),
        beta=beta.astype(np.float32), theta=theta.astype(np.float32),
        delta=delta.astype(np.float32), contrib=contrib_np.astype(np.float32),
        train_idx=tr, val_idx=va, test_idx=te,
        seed=cfg["seed"], fold=cfg.get("fold", 0), config=json.dumps(cfg))
    metrics_payload = {
        "config": cfg, "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "test": m_test, "test_bootstrap_ci": ci, "val": m_val, "diagnostics": diag,
        "val_sel_auc": None if val_sel is None else round(float(val_sel), 5),
        "calibrated": {k: v[0] for k, v in calib_results.items()},
        "calib_params": {k: v[1] for k, v in calib_results.items()},
        "wall_sec": round(time.time() - t0, 1),
    }
    save_json(metrics_payload, os.path.join(run_dir, "metrics.json"))
    if opt_log is not None:
        save_log(opt_log, os.path.join(run_dir, "optim_log.json"))
    for kind, (_, params) in calib_results.items():
        save_params(params, os.path.join(run_dir, f"calib_params_{kind}.json"))

    # ---- 汇总行 ----
    row = {"stage": cfg["stage"], "tag": cfg["tag"], "arch": arch, "rules": cfg["rules"],
           "rules_seed": rules_seed, "optim": cfg["optim"], "lam": cfg.get("lam"),
           "calibrate": cfg["calibrate"], "split": cfg["split"], "seed": cfg["seed"],
           "fold": cfg.get("fold", 0), "refs_mode": cfg.get("refs_mode", "train"),
           "optimizer": cfg.get("optimizer", "cmaes"),
           "param_mode": cfg.get("param_mode", "full"),
           "n_beta_groups": cfg.get("n_beta_groups") if cfg.get("param_mode") == "grouped" else None,
           "dim": (3 * (4 * cfg.get("n_beta_groups", 3)) + 12) if cfg.get("param_mode") == "grouped" else 336,
           "d_cap": cfg.get("d_cap", 0.30),
           "n_train": len(tr), "n_val": len(va), "n_test": len(te),
           "acc": round(m_test["acc"], 4), "macroF1": round(m_test["macroF1"], 4),
           "auc": round(m_test["auc"], 4), "kappa": round(m_test["cohen_kappa"], 4),
           "warn_recall_S": round(m_test["warn_recall_S"], 4),
           "val_auc": round(m_val["auc"], 4), "val_macroF1": round(m_val["macroF1"], 4),
           "D_theta": round(diag["D_theta"], 4), "D_beta": round(diag["D_beta"], 4),
           "CiR": round(diag["CiR"], 4),
           "ci_acc": f"[{ci['acc']['ci_low']:.4f},{ci['acc']['ci_high']:.4f}]",
           "ci_macroF1": f"[{ci['macroF1']['ci_low']:.4f},{ci['macroF1']['ci_high']:.4f}]",
           "ci_auc": f"[{ci['auc']['ci_low']:.4f},{ci['auc']['ci_high']:.4f}]",
           "wall_sec": metrics_payload["wall_sec"]}
    for kind, (m_cal, _) in calib_results.items():
        row[f"acc_cal_{kind}"] = round(m_cal["acc"], 4)
        row[f"macroF1_cal_{kind}"] = round(m_cal["macroF1"], 4)
        row[f"warn_recall_cal_{kind}"] = round(m_cal["warn_recall_S"], 4)
    if verbose:
        print(f"[run] {cfg['tag']} acc={row['acc']:.4f} F1={row['macroF1']:.4f} "
              f"auc={row['auc']:.4f} val_auc={row['val_auc']:.4f} "
              f"D_beta={row['D_beta']:.3f} CiR={row['CiR']:.3f} "
              f"({row['wall_sec']}s)", flush=True)
    return row


# ---------------------------------------------------------------- 阶段配置

def _cfg(stage, arch, rules, optim, calibrate, split, seed, fold=0, **kw):
    lam = kw.pop("lam", None)
    tag = f"{arch}_{rules}_{optim}"
    if lam is not None:
        tag += f"_lam{lam}"
    if calibrate != "none":
        tag += f"_{calibrate}"
    tag += f"_{split}_s{seed}_f{fold}"
    if kw.get("param_mode") == "grouped":
        tag += f"_gp{kw.get('n_beta_groups', 3)}"
        if kw.get("sigma0", 0.3) != 0.3:
            tag += f"_sg{kw['sigma0']}"
    if kw.get("d_cap", 0.30) != 0.30:
        tag += f"_d{kw['d_cap']}"
    cfg = {"stage": stage, "tag": tag, "arch": arch, "rules": rules, "optim": optim,
           "calibrate": calibrate, "split": split, "seed": seed, "fold": fold, "lam": lam}
    cfg.update(kw)
    return cfg


def iter_configs(stage, args, best_cfg=None):
    cfgs = []
    seeds = args.seeds
    folds = list(range(args.folds))
    if stage == "E0":
        for arch in ["flat", "ibrnet"]:
            cfgs.append(_cfg("E0", arch, "llm", "none", "none", "wang", 0,
                             refs_mode="full"))
            cfgs.append(_cfg("E0", arch, "llm", "l1", "none", "wang", 0,
                             refs_mode="full", lam=0.1))
        for rules in ["uniform", "random", "expert"]:
            cfgs.append(_cfg("E0", "flat", rules, "none", "none", "wang", 0,
                             refs_mode="full", rules_seed=42))
    elif stage == "E1":
        for arch in ["flat", "ibrnet"]:
            for rules in ["llm", "random", "uniform", "expert"]:
                if arch == "ibrnet" and rules == "expert":
                    continue
                for s in seeds:
                    for f in folds:
                        cfgs.append(_cfg("E1", arch, rules, "none", "none",
                                         "group_kfold", s, f))
    elif stage == "E2":
        for lam in [0.0, 0.1, 0.5, 1.0, 3.0]:
            for s in seeds:
                for f in folds:
                    cfgs.append(_cfg("E2", "flat", "llm", "l1", "none",
                                     "group_kfold", s, f, lam=lam,
                                     mu_d=args.mu_d, mu_cir=args.mu_cir,
                                     max_gen=args.max_gen, optimizer=args.optimizer,
                                     fit_n=args.fit_samples))
        for s in seeds:  # none 臂（先验，无优化）作为 λ 旋钮的参照
            for f in folds:
                cfgs.append(_cfg("E2", "flat", "llm", "none", "none",
                                 "group_kfold", s, f))
    elif stage == "E2G":
        # v2.1 低秩参数化 λ 扫描：只搜索组级共享偏移，其余与 E2 完全一致
        # （同 λ 网格、同折、同预算、同约束、同选模规则），便于与 full 模式配对对比。
        for lam in [0.0, 0.1, 0.5, 1.0, 3.0]:
            for s in seeds:
                for f in folds:
                    cfgs.append(_cfg("E2G", "flat", "llm", "l1", "none",
                                     "group_kfold", s, f, lam=lam,
                                     mu_d=args.mu_d, mu_cir=args.mu_cir,
                                     max_gen=args.max_gen, optimizer=args.optimizer,
                                     fit_n=args.fit_samples,
                                     param_mode="grouped",
                                     n_beta_groups=args.n_beta_groups,
                                     sigma0=args.sigma0))
        for s in seeds:  # 先验参照臂（与 E2 的 none 臂同配置，独立跑一份便于配对）
            for f in folds:
                cfgs.append(_cfg("E2G", "flat", "llm", "none", "none",
                                 "group_kfold", s, f, param_mode="none",
                                 n_beta_groups=args.n_beta_groups))
    elif stage == "E3":
        bc = best_cfg or {"arch": "flat", "rules": "llm", "optim": "none"}
        for s in seeds:
            for f in folds:
                cfgs.append(_cfg("E3", bc["arch"], bc["rules"], bc.get("optim", "none"),
                                 "threshold", "group_kfold", s, f,
                                 lam=bc.get("lam"), max_gen=args.max_gen,
                                 optimizer=args.optimizer, mu_d=args.mu_d,
                                 mu_cir=args.mu_cir, fit_n=args.fit_samples))
    elif stage == "E4":
        bc = best_cfg or {"arch": "flat", "rules": "llm", "optim": "none"}
        for s in seeds:
            for rep in range(5):
                for half in [0, 1]:
                    fold = rep * 2 + half
                    cfgs.append(_cfg("E4", bc["arch"], bc["rules"], bc.get("optim", "none"),
                                     "none", "cv5x2", s, fold, lam=bc.get("lam"),
                                     max_gen=args.max_gen, optimizer=args.optimizer,
                                     mu_d=args.mu_d, mu_cir=args.mu_cir,
                                     fit_n=args.fit_samples))
    else:
        raise ValueError(f"未知阶段: {stage}")
    return cfgs


def run_blackbox_baselines(outroot, seed=0, verbose=True):
    """E0 的黑箱基线：LR / HistGB / SVM-RBF（标准化后的 12 特征），Wang 划分。"""
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.svm import SVC
    df, X, y = get_df()
    tr, va, te = get_split("wang", seed, 0)
    sc = StandardScaler().fit(X[tr])
    rows = []
    for name, clf in [("LR", LogisticRegression(max_iter=2000)),
                      ("HistGB", HistGradientBoostingClassifier(random_state=0)),
                      ("SVM_RBF", SVC(probability=True, random_state=0))]:
        clf.fit(sc.transform(X[tr]), y[tr])
        p = clf.predict_proba(sc.transform(X[te]))
        m = classification_metrics(y[te], p)
        ci = bootstrap_ci(y[te], p, n=1000, seed=seed)
        row = {"stage": "E0", "tag": f"BB_{name}_wang_s{seed}", "arch": "blackbox",
               "rules": "-", "optim": "-", "calibrate": "-", "split": "wang",
               "seed": seed, "fold": 0, "refs_mode": "-", "optimizer": "-",
               "n_train": len(tr), "n_val": len(va), "n_test": len(te),
               "acc": round(m["acc"], 4), "macroF1": round(m["macroF1"], 4),
               "auc": round(m["auc"], 4), "kappa": round(m["cohen_kappa"], 4),
               "warn_recall_S": round(m["warn_recall_S"], 4),
               "val_auc": float("nan"), "val_macroF1": float("nan"),
               "D_theta": 0.0, "D_beta": 0.0, "CiR": float("nan"),
               "ci_acc": f"[{ci['acc']['ci_low']:.4f},{ci['acc']['ci_high']:.4f}]",
               "ci_macroF1": f"[{ci['macroF1']['ci_low']:.4f},{ci['macroF1']['ci_high']:.4f}]",
               "ci_auc": f"[{ci['auc']['ci_low']:.4f},{ci['auc']['ci_high']:.4f}]",
               "wall_sec": 0.0}
        rows.append(row)
        if verbose:
            print(f"[BB] {name}: acc={row['acc']:.4f} F1={row['macroF1']:.4f} "
                  f"auc={row['auc']:.4f}", flush=True)
    return rows


def select_best_config(outroot, stages=("E1", "E2"), metric="val_auc"):
    """[ASSUMPTION A-EXP-3] 按验证集 AUC 均值选 best config。"""
    rows = []
    for st in stages:
        d = os.path.join(outroot, st)
        if not os.path.isdir(d):
            continue
        for fn in sorted(os.listdir(d)):
            if fn.startswith("summary_") and fn.endswith(".csv"):
                rows.extend(pd.read_csv(os.path.join(d, fn)).to_dict("records"))
    rows = [r for r in rows if r.get("calibrate") == "none" and r.get("arch") != "blackbox"]
    if not rows:
        return None
    df = pd.DataFrame(rows)
    grp = df.groupby(["arch", "rules", "optim", "lam"], dropna=False)[metric].mean()
    best = grp.idxmax()
    return {"arch": best[0], "rules": best[1], "optim": best[2],
            "lam": None if (isinstance(best[3], float) and np.isnan(best[3])) else best[3]}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description="paper2 实验入口")
    ap.add_argument("--stage", default=None, help="E0/E1/E2/E3/E4；缺省则单次运行")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--n-shards", type=int, default=1)
    ap.add_argument("--output", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--arch", default="flat", choices=["flat", "ibrnet"])
    ap.add_argument("--rules", default="llm",
                    choices=["llm", "random", "uniform", "expert"])
    ap.add_argument("--rules-seed", type=int, default=None)
    ap.add_argument("--optim", default="none", choices=["none", "l1"])
    ap.add_argument("--optimizer", default="cmaes", choices=["cmaes", "spsa"])
    ap.add_argument("--lam", type=float, default=0.1)
    ap.add_argument("--mu-d", type=float, default=1.0)
    ap.add_argument("--mu-cir", type=float, default=1.0)
    ap.add_argument("--params", default="beta_delta",
                    choices=["beta_delta", "beta_delta_theta"])
    ap.add_argument("--param-mode", default="full", choices=["full", "grouped"],
                    help="beta 参数化：full=逐规则 324 维（默认，向后兼容）；"
                         "grouped=组级共享偏移（低秩）")
    ap.add_argument("--n-beta-groups", type=int, default=3,
                    help="grouped 模式下每个 MBRB 的共享组数（默认 3 -> 4x3=12 组 -> 48 维）")
    ap.add_argument("--d-cap", type=float, default=0.30,
                    help="保真上限 D（默认 0.30；松弛消融用 0.5）")
    ap.add_argument("--sigma0", type=float, default=0.3,
                    help="CMA-ES 初始步长（z 空间）。0.3 为 v2 默认；"
                         "D<=0.30 的合规半径约 0.074（见 SPEC.md）")
    ap.add_argument("--max-gen", type=int, default=50)
    ap.add_argument("--fit-samples", type=int, default=4000,
                    help="优化目标的分层子样本量（0=用整个训练折）")
    ap.add_argument("--popsize", type=int, default=10)
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--calibrate", default="none", choices=["none", "threshold"])
    ap.add_argument("--split", default="group_kfold",
                    choices=["random", "stratified", "group_kfold", "wang", "cv5x2"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0)
    ap.add_argument("--refs-mode", default="train", choices=["train", "full"])
    ap.add_argument("--gamma", type=float, default=0.0)
    ap.add_argument("--bootstrap", type=int, default=1000)
    ap.add_argument("--best-config", default=None, help="JSON 字符串，覆盖自动选择")
    ap.add_argument("--smoke", action="store_true", help="500 样本冒烟（单次运行）")
    ap.add_argument("--skip-existing", action="store_true",
                    help="已存在 metrics.json 的配置跳过（断点续跑）")
    ap.add_argument("--only", default=None,
                    help="只跑 tag 包含该子串的配置（阶段重跑用，如 --only ibrnet）")
    args = ap.parse_args()

    os.makedirs(args.output, exist_ok=True)
    best_cfg = json.loads(args.best_config) if args.best_config else None

    if args.stage is None:
        # ---------- 单次运行 ----------
        if args.smoke:
            df, X, y = get_df()
            rng = np.random.RandomState(0)
            idx = rng.permutation(len(y))[:500]
            _DF_CACHE.clear()
            _DF_CACHE.update(df=df.iloc[idx].reset_index(drop=True), X=X[idx], y=y[idx])
            args.split = "inline"
        cfg = _cfg("single", args.arch, args.rules, args.optim, args.calibrate,
                   args.split, args.seed, args.fold,
                   rules_seed=args.rules_seed if args.rules_seed is not None
                   else (args.seed if args.rules == "random" else 42),
                   refs_mode=args.refs_mode, gamma=args.gamma, lam=args.lam,
                   mu_d=args.mu_d, mu_cir=args.mu_cir, params=args.params,
                   max_gen=args.max_gen, popsize=args.popsize, val_every=args.val_every,
                   optimizer=args.optimizer, bootstrap=args.bootstrap,
                   fit_n=args.fit_samples, param_mode=args.param_mode,
                   n_beta_groups=args.n_beta_groups, sigma0=args.sigma0,
                   d_cap=args.d_cap)
        row = run_one(cfg, args.output, verbose=True)
        _append_summary(args.output, "single", args.shard, [row])
        return

    # ---------- 阶段矩阵 ----------
    if args.stage in ("E3", "E4") and best_cfg is None:
        best_cfg = select_best_config(args.output)
        if best_cfg is None:
            print(f"[{args.stage}] 找不到 E1/E2 汇总，无法自动选 best config；"
                  "请先跑 E1/E2 或用 --best-config 指定", flush=True)
            sys.exit(1)
        print(f"[{args.stage}] 自动选择 best config: {best_cfg}", flush=True)

    cfgs = iter_configs(args.stage, args, best_cfg)
    if args.only:
        cfgs = [c for c in cfgs if args.only in c["tag"]]
    mine = [c for i, c in enumerate(cfgs) if i % args.n_shards == args.shard]
    print(f"[{args.stage}] 总配置 {len(cfgs)}，本片 {len(mine)}（shard {args.shard}/"
          f"{args.n_shards}）", flush=True)
    rows = []
    for cfg in mine:
        if args.skip_existing and os.path.exists(
                os.path.join(args.output, cfg["stage"], cfg["tag"], "metrics.json")):
            continue
        try:
            row = run_one(cfg, args.output, verbose=True)
            rows.append(row)
        except Exception as e:  # 单次失败不阻塞整片
            traceback.print_exc()
            rows.append({"stage": cfg["stage"], "tag": cfg["tag"], "error": str(e)})
            print(f"[ERROR] {cfg['tag']}: {e}", flush=True)
        if len(rows) % 5 == 0:
            _append_summary(args.output, args.stage, args.shard, rows)
            rows = []
    _append_summary(args.output, args.stage, args.shard, rows)
    if args.stage == "E0" and args.shard == 0:
        bb = run_blackbox_baselines(args.output)
        _append_summary(args.output, "E0", args.shard, bb)
    print(f"[{args.stage}] 本片完成", flush=True)


def _append_summary(outroot, stage, shard, rows):
    """追加汇总行。列以文件已有表头为准（缺失列填空），避免不同批次字段不同导致列错位。"""
    if not rows:
        return
    d = os.path.join(outroot, stage)
    os.makedirs(d, exist_ok=True)
    path = os.path.join(d, f"summary_{shard}.csv")
    keys = sorted({k for r in rows for k in r.keys()})
    if os.path.exists(path):
        with open(path, newline="", encoding="utf-8") as f:
            header = next(csv.reader(f), None)
        if header:
            keys = header          # 以已有表头为准（DictWriter 会忽略多余键）
    write_header = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        if write_header:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})


if __name__ == "__main__":
    main()
