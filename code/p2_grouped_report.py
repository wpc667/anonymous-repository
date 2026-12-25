"""p2_grouped_report.py — 低秩参数化（grouped）λ 扫描的聚合、合规判定与配对检验。

输入：{results}/E2G/*/metrics.json（p2_exp.py --stage E2G 的产物）
输出（全部为**新增**文件，不改动任何已有 CSV）：
  {results}/v2_optim_grouped_runs.csv          逐 run 明细（λ、fold、指标、D_β、选模代）
  {results}/v2_optim_grouped_lambda_scan.csv   按 λ 聚合（mean±std、合规率、vs 先验差值）
  {results}/v2_optim_grouped_paired_tests.csv  同 fold 配对检验（λ vs 先验）

判定口径（与创新方案 §3.4 一致）：
  "合规" = D_θ ≤ 0.30 且 D_β ≤ 0.30；
  "优于先验" = 同一 fold 上 macro-F1 或 AUC 高于先验（两者分别统计）。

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
METRICS = ["acc", "macroF1", "auc", "cohen_kappa", "warn_recall_S"]


def load_runs(outroot):
    rows = []
    for p in sorted(glob.glob(os.path.join(outroot, "E2G", "*", "metrics.json"))):
        d = json.load(open(p, encoding="utf-8"))
        c = d["config"]
        row = {"tag": c["tag"], "param_mode": c.get("param_mode", "full"),
               "lam": c.get("lam"), "fold": c.get("fold", 0), "seed": c.get("seed", 0),
               "optim": c["optim"], "n_beta_groups": c.get("n_beta_groups")}
        for m in METRICS:
            row[m] = d["test"][m]
        row["val_auc"] = d["val"]["auc"]
        row["val_macroF1"] = d["val"]["macroF1"]
        row["D_theta"] = d["diagnostics"]["D_theta"]
        row["D_beta"] = d["diagnostics"]["D_beta"]
        row["CiR"] = d["diagnostics"]["CiR"]
        row["wall_sec"] = d.get("wall_sec")
        # 选模信息（有 optim_log 时）
        lp = os.path.join(os.path.dirname(p), "optim_log.json")
        if os.path.exists(lp):
            lg = json.load(open(lp, encoding="utf-8"))
            row["dim"] = lg.get("dim")
            row["best_gen"] = lg.get("best_gen")
            row["best_val_auc"] = lg.get("best_val_auc")
            row["best_constraint_ok"] = lg.get("best_constraint_ok")
            gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
            row["n_compliant_candidates"] = int(sum(1 for g in gens if g.get("constraint_ok")))
            row["min_D_beta_seen"] = float(min(g["D_beta"] for g in gens)) if gens else np.nan
        else:
            row.update(dim=None, best_gen=None, best_val_auc=None,
                       best_constraint_ok=True, n_compliant_candidates=0,
                       min_D_beta_seen=0.0)
        row["compliant"] = bool(row["D_theta"] <= D_CAP and row["D_beta"] <= D_CAP)
        row["label"] = "prior" if c["optim"] == "none" else f"lam={c['lam']}"
        rows.append(row)
    return pd.DataFrame(rows)


def aggregate(df):
    out = []
    pri = df[df.label == "prior"]
    for lab, d in df.groupby("label", sort=False):
        r = {"label": lab, "param_mode": d.param_mode.iloc[0],
             "n_runs": len(d), "dim": d.dim.iloc[0],
             "n_compliant": int(d.compliant.sum()),
             "compliant_rate": float(d.compliant.mean())}
        for m in METRICS + ["val_auc", "D_beta", "CiR"]:
            r[f"{m}_mean"] = float(d[m].mean())
            r[f"{m}_std"] = float(d[m].std(ddof=1)) if len(d) > 1 else 0.0
        # 与先验的逐 fold 差值（同 fold 配对）
        j = d.merge(pri, on="fold", suffixes=("", "_p"))
        if len(j):
            r["dF1_vs_prior"] = float((j.macroF1 - j.macroF1_p).mean())
            r["dAUC_vs_prior"] = float((j.auc - j.auc_p).mean())
            r["n_folds_F1_better"] = int((j.macroF1 > j.macroF1_p).sum())
            r["n_folds_AUC_better"] = int((j.auc > j.auc_p).sum())
        # 合规且优于先验
        if len(j):
            better = (j.macroF1 > j.macroF1_p) | (j.auc > j.auc_p)
            r["n_compliant_and_better"] = int((j.compliant & better).sum())
        out.append(r)
    cols = ["label", "param_mode", "dim", "n_runs", "n_compliant", "compliant_rate",
            "macroF1_mean", "macroF1_std", "auc_mean", "auc_std", "acc_mean", "acc_std",
            "D_beta_mean", "D_beta_std", "dF1_vs_prior", "dAUC_vs_prior",
            "n_folds_F1_better", "n_folds_AUC_better", "n_compliant_and_better",
            "CiR_mean", "val_auc_mean"]
    return pd.DataFrame(out).reindex(columns=cols)   # prior 臂未到时部分列不存在


def paired(df):
    pri = df[df.label == "prior"][["fold", "macroF1", "auc", "D_beta"]]
    rows = []
    for lab, d in df.groupby("label", sort=False):
        if lab == "prior":
            continue
        j = d.merge(pri, on="fold", suffixes=("", "_p"))
        if len(j) < 2:
            continue
        for metric in ["macroF1", "auc"]:
            x, y = j[metric].values, j[f"{metric}_p"].values
            diff = x - y
            if np.allclose(diff, 0):
                t_p, w_p = 1.0, 1.0
                t_stat = w_stat = np.nan
            else:
                t_stat, t_p = stats.ttest_rel(x, y)
                w_stat, w_p = stats.wilcoxon(x, y)
            rows.append({"pair": f"{lab} vs prior", "metric": metric, "n_pairs": len(j),
                         "mean_lambda": float(np.mean(x)), "mean_prior": float(np.mean(y)),
                         "mean_diff": float(diff.mean()),
                         "std_diff": float(diff.std(ddof=1)),
                         "t_stat": t_stat, "t_p": t_p,
                         "wilcoxon_stat": w_stat, "wilcoxon_p": w_p})
    return pd.DataFrame(rows)


def main(outroot):
    df = load_runs(outroot)
    if df.empty:
        print("[grouped] 没有 E2G runs")
        return 1
    df = df.sort_values(["label", "fold"]).reset_index(drop=True)
    p_runs = os.path.join(outroot, "v2_optim_grouped_runs.csv")
    p_scan = os.path.join(outroot, "v2_optim_grouped_lambda_scan.csv")
    p_pair = os.path.join(outroot, "v2_optim_grouped_paired_tests.csv")
    df.to_csv(p_runs, index=False, encoding="utf-8")
    agg = aggregate(df)
    agg.to_csv(p_scan, index=False, encoding="utf-8")
    pt = paired(df)
    pt.to_csv(p_pair, index=False, encoding="utf-8")

    print(f"[grouped] runs={len(df)}  -> {p_runs}")
    print()
    print(agg[["label", "dim", "n_runs", "n_compliant", "macroF1_mean", "auc_mean",
               "D_beta_mean", "dF1_vs_prior", "dAUC_vs_prior",
               "n_compliant_and_better"]].round(4).to_string(index=False))
    print()
    if len(pt):
        print(pt.round(5).to_string(index=False))
    print()
    # 判断
    ok = agg[(agg.compliant_rate > 0)]
    hit = ok[(ok.dF1_vs_prior > 0) | (ok.dAUC_vs_prior > 0)]
    if len(hit):
        print("[判断] 存在合规且优于先验的 λ：",
              ", ".join(f"{r.label}(D={r.D_beta_mean:.3f}, dF1={r.dF1_vs_prior:+.4f}, "
                        f"dAUC={r.dAUC_vs_prior:+.4f})" for r in hit.itertuples()))
        print("       => L1 锚定在低秩参数化下重新有意义。")
    else:
        mn = df[df.label != "prior"].sort_values("D_beta").iloc[0]
        print(f"[判断] 无合规且优于先验的 λ；最小 D_beta={mn.D_beta:.4f}（{mn.label}, fold{mn.fold}）")
        print("       => 当前预算下仍无法找到合规解。")
    return 0


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "..", "results")
    sys.exit(main(os.path.abspath(root)))
