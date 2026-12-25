"""p2_e0l1_report.py — E0 的 ibrnet+l1 臂：逐折结果与配对比较。

输入：
  {root}/results_e0l1/single/*/metrics.json   本次补跑的 ibrnet+L1（λ=0.5，D≤0.30）
  {root}/results/E1/ibrnet_llm_none_group_kfold_s0_f*/metrics.json   同折无优化对照（group_kfold）
  {root}/results/E0/ibrnet_llm_none_wang_s0_f0/metrics.json          同划分无优化对照（wang）
输出（新增文件）：
  {root}/results/v2_e0_l1_runs.csv     逐 run（split, fold, macroF1, auc, d_beta, compliant,
                                       better_than_prior, reverted_to_prior, n_candidates, min_D_beta）
  {root}/results/v2_e0_l1_paired.csv   与无优化臂的配对差（同 split 同 fold）

判定口径：D_β ≈ 0 即"回退先验"（选模在无合规候选时按规格返回先验）；因此这里同时报
compliant（D≤0.30，形式上成立）与 reverted_to_prior（实质未优化），避免把"0 也是合规"误读成成功。
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
D_CAP = 0.30


def read_run(p):
    d = json.load(open(p, encoding="utf-8"))
    c = d["config"]
    lp = os.path.join(os.path.dirname(p), "optim_log.json")
    lg = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
    return {
        "split": c["split"], "fold": int(c.get("fold", 0)), "arch": c["arch"],
        "rules": c["rules"], "optim": c["optim"], "lam": c.get("lam"),
        "macroF1": d["test"]["macroF1"], "auc": d["test"]["auc"], "acc": d["test"]["acc"],
        "d_beta": d["diagnostics"]["D_beta"], "d_theta": d["diagnostics"]["D_theta"],
        "CiR": d["diagnostics"]["CiR"],
        "dim": lg.get("dim"), "best_gen": lg.get("best_gen"),
        "n_candidates": int(sum(1 for g in gens if g.get("constraint_ok"))),
        "min_D_beta": float(min(g["D_beta"] for g in gens)) if gens else 0.0,
        "wall_sec": d.get("wall_sec"),
    }


def main():
    # group_kfold 取 refs=train 的那批（results_e0l1b），与 E1 的 ibrnet_llm_none 口径一致；
    # wang 取 refs=full 的那批（results_e0l1），与 E0 其他臂一致。
    runs = [read_run(p) for p in sorted(glob.glob(
        os.path.join(ROOT, "results_e0l1b", "single", "*", "metrics.json")))]
    for p in sorted(glob.glob(os.path.join(ROOT, "results_e0l1", "single", "*", "metrics.json"))):
        r = read_run(p)
        if r["split"] == "wang":
            runs.append(r)
    df = pd.DataFrame(runs)

    # 无优化对照
    pri = []
    for p in glob.glob(os.path.join(ROOT, "results", "E1",
                                    "ibrnet_llm_none_group_kfold_s0_f*", "metrics.json")):
        pri.append(read_run(p))
    for p in glob.glob(os.path.join(ROOT, "results", "E0",
                                    "ibrnet_llm_none_wang_s0_f0", "metrics.json")):
        pri.append(read_run(p))
    ref = pd.DataFrame(pri)[["split", "fold", "macroF1", "auc", "acc"]].rename(
        columns={"macroF1": "f1_prior", "auc": "auc_prior", "acc": "acc_prior"})

    df = df.merge(ref, on=["split", "fold"], how="left")
    df["dF1"] = df.macroF1 - df.f1_prior
    df["dAUC"] = df.auc - df.auc_prior
    df["compliant"] = df.d_beta <= D_CAP
    df["reverted_to_prior"] = df.d_beta.abs() < 1e-9
    df["better_than_prior"] = (df.dF1 > 1e-12) | (df.dAUC > 1e-12)

    cols = ["split", "fold", "macroF1", "auc", "d_beta", "compliant", "better_than_prior",
            "reverted_to_prior", "acc", "dF1", "dAUC", "f1_prior", "auc_prior",
            "n_candidates", "min_D_beta", "best_gen", "dim", "CiR", "wall_sec"]
    df[cols].to_csv(os.path.join(ROOT, "results", "v2_e0_l1_runs.csv"),
                    index=False, encoding="utf-8")

    # 配对比较（按 split 分组）
    rows = []
    for sp, d in df.groupby("split"):
        rows.append({
            "split": sp, "n": len(d),
            "mean_F1": float(d.macroF1.mean()), "mean_F1_prior": float(d.f1_prior.mean()),
            "mean_dF1": float(d.dF1.mean()),
            "mean_AUC": float(d.auc.mean()), "mean_AUC_prior": float(d.auc_prior.mean()),
            "mean_dAUC": float(d.dAUC.mean()),
            "mean_D_beta": float(d.d_beta.mean()),
            "n_reverted": int(d.reverted_to_prior.sum()),
            "n_candidates_total": int(d.n_candidates.sum()),
            "min_D_beta": float(d.min_D_beta.min()),
        })
    summ = pd.DataFrame(rows)
    summ.to_csv(os.path.join(ROOT, "results", "v2_e0_l1_paired.csv"),
                index=False, encoding="utf-8")

    pd.set_option("display.width", 200)
    print(df[["split", "fold", "macroF1", "auc", "d_beta", "n_candidates",
              "min_D_beta", "best_gen", "dF1", "dAUC"]].round(4).to_string(index=False))
    print()
    print(summ.round(4).to_string(index=False))
    print()
    print(f"回退先验 {int(df.reverted_to_prior.sum())}/{len(df)}；"
          f"合规候选合计 {int(df.n_candidates.sum())} 个；"
          f"轨迹最小 D_β {df.min_D_beta.min():.4f}")
    print("结论：" + ("336 维下 ibrnet+L1 完全失效（全部回退先验），与 E2 full 模式一致"
                     if df.reverted_to_prior.all() else "存在部分未回退的折，需逐折核对"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
