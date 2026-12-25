"""p2_nsub_report.py — n_sub（组内分段数）敏感性：维度-合规-收益曲线。

输入：{results}/E2G/*/metrics.json 中 lambda=0.5、param_mode=grouped 的运行
      （n_sub ∈ {2,3,5,9}，由 `--n-beta-groups` 控制，tag 后缀 `_gp{n}` 区分）
输出（新增文件）：
  {results}/v2_nsub_sweep_raw.csv      逐 run 明细
  {results}/v2_nsub_sweep_summary.csv  每个 n_sub 的配对检验与合规统计

维度公式：dim = 3·(4·n_sub) + 12
  n_sub=2 ->  8 组 -> 24 个 β 偏移 + 12 δ =  36 维
  n_sub=3 -> 12 组 -> 36 + 12 =  48 维
  n_sub=5 -> 20 组 -> 60 + 12 =  72 维
  n_sub=9 -> 36 组 -> 108 + 12 = 120 维（= 逐规则，退化为 full 的 β 部分）

配对口径：每个 (seed, fold) 与同 fold 的先验配对（先验为 seed 0 的 5 次运行，
group_kfold 测试折与种子无关）。同时给出按折先平均的 n=5 保守检验。

依赖：numpy、pandas、scipy。
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
D_CAP = 0.30
LAM = 0.5


def load_all():
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "..", "results", "E2G", "*", "metrics.json"))):
        d = json.load(open(p, encoding="utf-8"))
        c = d["config"]
        if c["optim"] == "none":
            rows.append({"kind": "prior", "seed": int(c["seed"]), "fold": int(c.get("fold", 0)),
                         "f1": d["test"]["macroF1"], "auc": d["test"]["auc"],
                         "d_beta": 0.0, "n_sub": None, "dim": None,
                         "n_compliant_candidates": 0, "min_D_beta_seen": 0.0})
            continue
        if abs(float(c.get("lam", -1)) - LAM) > 1e-9:
            continue
        lp = os.path.join(os.path.dirname(p), "optim_log.json")
        lg = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
        gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
        nsub = c.get("n_beta_groups")
        if nsub is None or c.get("param_mode") != "grouped":
            continue
        rows.append({"kind": "opt", "seed": int(c["seed"]), "fold": int(c.get("fold", 0)),
                     "f1": d["test"]["macroF1"], "auc": d["test"]["auc"],
                     "d_beta": d["diagnostics"]["D_beta"], "n_sub": int(nsub),
                     "dim": lg.get("dim"),
                     "n_compliant_candidates": int(sum(1 for g in gens if g.get("constraint_ok"))),
                     "min_D_beta_seen": float(min(g["D_beta"] for g in gens)) if gens else np.nan})
    return pd.DataFrame(rows)


def paired_block(d, metric):
    x, y = d[metric].values, d[f"{metric}_prior"].values
    diff = x - y
    if np.allclose(diff, 0):
        return dict(mean=0.0, p_t=1.0, p_w=1.0, d=np.nan)
    t, pt = stats.ttest_rel(x, y)
    try:
        _, pw = stats.wilcoxon(x, y)
    except ValueError:
        pw = 1.0
    sd = diff.std(ddof=1)
    return dict(mean=float(diff.mean()), p_t=float(pt), p_w=float(pw),
                d=float(diff.mean() / sd) if sd > 0 else np.nan)


def main():
    root = os.path.join(HERE, "..", "results")
    df = load_all()
    pri = df[df.kind == "prior"].set_index(["seed", "fold"])[["f1", "auc"]].rename(
        columns={"f1": "f1_prior", "auc": "auc_prior"})
    opt = df[df.kind == "opt"].join(pri, on=["seed", "fold"])
    opt["dF1"] = opt.f1 - opt.f1_prior
    opt["dAUC"] = opt.auc - opt.auc_prior
    opt["compliant"] = opt.d_beta <= D_CAP
    opt["better_than_prior"] = (opt.dF1 > 0) | (opt.dAUC > 0)

    raw = opt[["n_sub", "dim", "seed", "fold", "f1", "auc", "d_beta", "compliant",
               "better_than_prior", "dF1", "dAUC", "n_compliant_candidates",
               "min_D_beta_seen"]].sort_values(["n_sub", "seed", "fold"])
    raw.to_csv(os.path.join(root, "v2_nsub_sweep_raw.csv"), index=False, encoding="utf-8")

    rows = []
    for ns, d in opt.groupby("n_sub"):
        bf1, bauc = paired_block(d, "f1"), paired_block(d, "auc")
        g = d.groupby("fold").agg(f1=("f1", "mean"), auc=("auc", "mean"),
                                  f1_prior=("f1_prior", "mean"), auc_prior=("auc_prior", "mean"))
        bf1_5, bauc_5 = paired_block(g.reset_index(), "f1"), paired_block(g.reset_index(), "auc")
        rows.append({
            "n_sub": int(ns), "dim": int(d.dim.iloc[0]), "n_runs": len(d),
            "compliant_rate": float(d.compliant.mean()),
            "mean_dF1": bf1["mean"], "p_ttest_F1": bf1["p_t"], "p_wilcox_F1": bf1["p_w"],
            "mean_dAUC": bauc["mean"], "p_ttest_AUC": bauc["p_t"], "p_wilcox_AUC": bauc["p_w"],
            "cohen_d_AUC": bauc["d"],
            "p_ttest_AUC_byfold": bauc_5["p_t"], "mean_dAUC_byfold": bauc_5["mean"],
            "p_ttest_F1_byfold": bf1_5["p_t"],
            "mean_D_beta": float(d.d_beta.mean()),
            "mean_n_compliant_candidates": float(d.n_compliant_candidates.mean()),
            "min_D_beta_seen": float(d.min_D_beta_seen.min()),
            "n_compliant_and_better": int((d.compliant & d.better_than_prior).sum()),
            "better_rate": float(d.better_than_prior.mean()),
            "mean_F1": float(d.f1.mean()), "mean_AUC": float(d.auc.mean()),
        })
    summ = pd.DataFrame(rows).sort_values("n_sub").reset_index(drop=True)
    summ.to_csv(os.path.join(root, "v2_nsub_sweep_summary.csv"), index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    print(f"[nsub] λ={LAM}；覆盖 n_sub={sorted(summ.n_sub.tolist())}，共 {len(opt)} runs")
    print()
    print(summ[["n_sub", "dim", "n_runs", "compliant_rate", "mean_dF1", "p_ttest_F1",
                "mean_dAUC", "p_ttest_AUC", "p_wilcox_AUC", "cohen_d_AUC",
                "p_ttest_AUC_byfold", "mean_D_beta", "mean_n_compliant_candidates",
                "n_compliant_and_better"]].round(4).to_string(index=False))
    print()
    print("结论要素：")
    best = summ.loc[summ.mean_dAUC.idxmax()]
    bp = summ.loc[summ.p_ttest_AUC.idxmin()]
    print(f"  ΔAUC 最大: n_sub={int(best.n_sub)} (dim={int(best.dim)}), "
          f"ΔAUC={best.mean_dAUC:+.4f}, p={best.p_ttest_AUC:.4f}")
    print(f"  p 最小:    n_sub={int(bp.n_sub)} (dim={int(bp.dim)}), "
          f"ΔAUC={bp.mean_dAUC:+.4f}, p={bp.p_ttest_AUC:.4f}")
    if (summ.p_ttest_AUC < 0.05).any():
        print("  => 存在显著 AUC 增益，n_sub 拐点见上表。")
    else:
        print("  => 所有 n_sub 的 ΔAUC 均不显著（p≥0.05）：低秩参数化恢复可行性，"
              "但收益在噪声内。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
