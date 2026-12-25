"""p2_d050_report.py — D≤0.5 松弛消融（grouped 48 维，λ=0.5）：配对检验与 D=0.30 对照。

输入：
  {root}/results_d050/single/*/metrics.json          D=0.5 的 25 次运行
  {root}/results/E2G/*none*/metrics.json             同种子同折先验（25 个）
  {root}/results/v2_grouped_multiseed_summary.csv    D=0.30 的既有汇总（用于并列对比）
输出（新增文件）：
  {root}/results/v2_d050_raw.csv      列：lambda, seed, fold, f1, auc, d_beta, compliant, better_than_prior …
  {root}/results/v2_d050_summary.csv  25 对配对检验 + 与 D=0.30 的并列行

判定：compliant = D_β ≤ 0.5；better_than_prior = 同种子同折下 F1 或 AUC 更高。
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
D_CAP = 0.5


def read(p, tag_kind):
    d = json.load(open(p, encoding="utf-8"))
    c = d["config"]
    lp = os.path.join(os.path.dirname(p), "optim_log.json")
    lg = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
    return {
        "kind": tag_kind,
        "lambda": None if c["optim"] == "none" else float(c.get("lam")),
        "seed": int(c["seed"]), "fold": int(c.get("fold", 0)),
        "f1": d["test"]["macroF1"], "auc": d["test"]["auc"], "acc": d["test"]["acc"],
        "d_beta": d["diagnostics"]["D_beta"],
        "dim": lg.get("dim"), "d_cap": lg.get("d_cap"),
        "n_candidates": int(sum(1 for g in gens if g.get("constraint_ok"))),
        "min_D_beta": float(min(g["D_beta"] for g in gens)) if gens else 0.0,
        "best_gen": lg.get("best_gen"), "wall_sec": d.get("wall_sec"),
    }


def paired(x, y):
    diff = np.asarray(x) - np.asarray(y)
    if np.allclose(diff, 0):
        return 0.0, 1.0, 1.0, np.nan
    t, pt = stats.ttest_rel(x, y)
    try:
        _, pw = stats.wilcoxon(x, y)
    except ValueError:
        pw = 1.0
    sd = diff.std(ddof=1)
    return float(diff.mean()), float(pt), float(pw), (float(diff.mean() / sd) if sd > 0 else np.nan)


def main():
    opt = pd.DataFrame([read(p, "opt") for p in sorted(glob.glob(
        os.path.join(ROOT, "results_d050", "single", "*", "metrics.json")))])
    pri = pd.DataFrame([read(p, "prior") for p in sorted(glob.glob(
        os.path.join(ROOT, "results", "E2G", "*none*", "metrics.json")))])
    pri = pri[["seed", "fold", "f1", "auc"]].rename(
        columns={"f1": "f1_prior", "auc": "auc_prior"})

    df = opt.merge(pri, on=["seed", "fold"], how="left")
    df["dF1"] = df.f1 - df.f1_prior
    df["dAUC"] = df.auc - df.auc_prior
    df["compliant"] = df.d_beta <= D_CAP
    df["better_than_prior"] = (df.dF1 > 1e-12) | (df.dAUC > 1e-12)

    cols = ["lambda", "seed", "fold", "f1", "auc", "d_beta", "compliant", "better_than_prior",
            "acc", "dF1", "dAUC", "f1_prior", "auc_prior", "dim", "d_cap",
            "n_candidates", "min_D_beta", "best_gen", "wall_sec"]
    df[cols].sort_values(["seed", "fold"]).to_csv(
        os.path.join(ROOT, "results", "v2_d050_raw.csv"), index=False, encoding="utf-8")

    mf1, pf1, wf1, df1 = paired(df.f1, df.f1_prior)
    mauc, pauc, wauc, dauc = paired(df.auc, df.auc_prior)

    # D=0.30 的并列参照
    ref = pd.read_csv(os.path.join(ROOT, "results", "v2_grouped_multiseed_summary.csv"))
    r30 = ref[np.isclose(ref["lambda"], 0.5)].iloc[0]

    rows = [
        {"setting": "grouped, D<=0.30, lam=0.5", "dim": 48, "n_pairs": int(r30.n_pairs),
         "mean_dF1": r30.mean_dF1, "p_ttest_F1": r30.p_ttest_F1, "p_wilcox_F1": r30.p_wilcox_F1,
         "mean_dAUC": r30.mean_dAUC, "p_ttest_AUC": r30.p_ttest_AUC,
         "p_wilcox_AUC": r30.p_wilcox_AUC, "cohen_d_AUC": r30.cohen_d_AUC,
         "compliant_rate": r30.compliant_rate, "better_rate": r30.better_rate,
         "mean_D_beta": r30.mean_D_beta,
         "mean_n_candidates": float(r30.mean_n_compliant_candidates),
         "n_compliant_and_better": int(r30.n_compliant_and_better)},
        {"setting": "grouped, D<=0.50, lam=0.5", "dim": int(df.dim.iloc[0]), "n_pairs": len(df),
         "mean_dF1": mf1, "p_ttest_F1": pf1, "p_wilcox_F1": wf1,
         "mean_dAUC": mauc, "p_ttest_AUC": pauc, "p_wilcox_AUC": wauc,
         "cohen_d_AUC": dauc,
         "compliant_rate": float(df.compliant.mean()),
         "better_rate": float(df.better_than_prior.mean()),
         "mean_D_beta": float(df.d_beta.mean()),
         "mean_n_candidates": float(df.n_candidates.mean()),
         "n_compliant_and_better": int((df.compliant & df.better_than_prior).sum())},
    ]
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(ROOT, "results", "v2_d050_summary.csv"),
                index=False, encoding="utf-8")

    pd.set_option("display.width", 220)
    print(summ.round(4).to_string(index=False))
    print()
    print(f"D=0.5：合规 {int(df.compliant.sum())}/{len(df)}；优于先验 {int(df.better_than_prior.sum())}/{len(df)}；"
          f"D_β 范围 {df.d_beta.min():.4f}–{df.d_beta.max():.4f}；"
          f"合规候选/run 均值 {df.n_candidates.mean():.2f}")
    print(f"对比：D=0.30 的 ΔAUC = {r30.mean_dAUC:+.4f}（p={r30.p_ttest_AUC:.4f}）；"
          f"D=0.50 的 ΔAUC = {mauc:+.4f}（p={pauc:.4f}）")
    sig = (pauc < 0.05) or (pf1 < 0.05)
    print("[判断] " + ("D≤0.5 下存在 p<0.05 的对比（见上表）" if sig
                      else f"D≤0.5 下仍无显著对比；最小 AUC p = {pauc:.4f}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
