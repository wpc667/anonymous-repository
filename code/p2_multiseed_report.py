"""p2_multiseed_report.py — grouped 模式的 5 种子复现：逐 run 明细、配对检验、合规统计。

输入：{results}/E2G/*/metrics.json（`p2_exp.py --stage E2G` 的产物；含多 seed）
      以及 {results}/E2G/*/optim_log.json（取选模与合规候选信息）
输出（全部为**新增**文件，不改动任何已有 CSV）：
  {results}/v2_grouped_multiseed_raw.csv     列：lambda, seed, fold, f1, auc, d_beta, compliant, better_than_prior
  {results}/v2_grouped_multiseed_summary.csv 每个 λ 的 25 对配对检验与合规统计
  {results}/v2_grouped_multiseed_byfold.csv  按折聚合（n=5）的保守检验，作为独立性对照

配对口径（严格同种子、同折）：
  对每个 (λ, seed, fold) 与**同 fold 的先验**配对。group_kfold 的测试折只由模块划分决定、
  与种子无关（`p2_data_splits_group_kfold.json` 各 seed 的 test 索引相同），因此同 fold
  的测试集完全一致，配对成立；先验臂按指令复用 seed 0 的 5 次运行。
  [统计注意] 25 对中只有 5 个独立测试集（每折被 5 个种子重复观测），配对观测之间不独立，
  故同时给出"按折先聚合再检验"（n=5）的保守结果。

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


def load():
    rows = []
    for p in sorted(glob.glob(os.path.join(HERE, "..", "results", "E2G", "*", "metrics.json"))):
        d = json.load(open(p, encoding="utf-8"))
        c = d["config"]
        if c["optim"] != "none" and c.get("n_beta_groups") not in (None, 3):
            continue          # 本脚本只看 n_sub=3（48 维）；n_sub 扫描见 p2_nsub_report.py
        lp = os.path.join(os.path.dirname(p), "optim_log.json")
        lg = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
        gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
        rows.append({
            "lambda": None if c["optim"] == "none" else c.get("lam"),
            "seed": int(c["seed"]), "fold": int(c.get("fold", 0)),
            "f1": d["test"]["macroF1"], "auc": d["test"]["auc"],
            "acc": d["test"]["acc"], "d_beta": d["diagnostics"]["D_beta"],
            "n_beta_groups": c.get("n_beta_groups"), "dim": lg.get("dim"),
            "best_gen": lg.get("best_gen"),
            "n_compliant_candidates": int(sum(1 for g in gens if g.get("constraint_ok"))),
            "min_D_beta_seen": float(min(g["D_beta"] for g in gens)) if gens else np.nan,
            "wall_sec": d.get("wall_sec"),
            "is_prior": c["optim"] == "none",
        })
    return pd.DataFrame(rows)


def add_compliance(df):
    """主配对：同种子、同折（先验也依赖训练折 → refs 分位数随种子变）；
    附加对照：复用 seed0 先验（指令原口径）。两者差异用于排除 refs 混淆。"""
    df["compliant"] = df.d_beta <= D_CAP
    prior_same = df[df.is_prior].set_index(["seed", "fold"])[["f1", "auc"]].rename(
        columns={"f1": "f1_prior", "auc": "auc_prior"})
    df = df.join(prior_same, on=["seed", "fold"])
    prior_s0 = df[df.is_prior & (df.seed == 0)].set_index("fold")[["f1", "auc"]].rename(
        columns={"f1": "f1_prior_s0", "auc": "auc_prior_s0"})
    df = df.join(prior_s0, on="fold")
    opt = ~df.is_prior
    df["dF1"] = df.f1 - df.f1_prior
    df["dAUC"] = df.auc - df.auc_prior
    df["dF1_s0"] = df.f1 - df.f1_prior_s0
    df["dAUC_s0"] = df.auc - df.auc_prior_s0
    df["better_than_prior"] = np.where(opt, (df.dF1 > 0) | (df.dAUC > 0), False)
    df["better_F1"] = np.where(opt, df.dF1 > 0, False)
    df["better_AUC"] = np.where(opt, df.dAUC > 0, False)
    return df


def cohen_d_paired(x, y):
    diff = np.asarray(x) - np.asarray(y)
    sd = diff.std(ddof=1)
    return float(diff.mean() / sd) if sd > 0 else float("nan")


def paired_block(d, metric):
    """d 已按 (seed, fold) 与先验对齐；返回检验结果。"""
    x, y = d[f"{metric}"].values, d[f"{metric}_prior"].values
    diff = x - y
    if np.allclose(diff, 0):
        return dict(mean=0.0, p_t=1.0, p_w=1.0, d=np.nan, t=np.nan)
    t, pt = stats.ttest_rel(x, y)
    try:
        w, pw = stats.wilcoxon(x, y)
    except ValueError:
        pw, w = 1.0, np.nan
    return dict(mean=float(diff.mean()), p_t=float(pt), p_w=float(pw),
                d=cohen_d_paired(x, y), t=float(t))


def main():
    root = os.path.join(HERE, "..", "results")
    df = add_compliance(load())
    opt = df[~df.is_prior].copy()
    pri = df[df.is_prior]

    # ---------- raw ----------
    raw = opt[["lambda", "seed", "fold", "f1", "auc", "d_beta", "compliant",
               "better_than_prior", "acc", "dF1", "dAUC", "dF1_s0", "dAUC_s0",
               "f1_prior", "auc_prior", "dim", "n_beta_groups",
               "n_compliant_candidates", "min_D_beta_seen", "best_gen", "wall_sec"]]
    raw = raw.sort_values(["lambda", "seed", "fold"]).reset_index(drop=True)
    raw.to_csv(os.path.join(root, "v2_grouped_multiseed_raw.csv"), index=False, encoding="utf-8")
    print(f"[raw] {len(raw)} 优化 runs -> v2_grouped_multiseed_raw.csv")
    print(f"[raw] λ × seed × fold 覆盖: "
          f"{raw.groupby('lambda').size().to_dict()} | seeds={sorted(raw.seed.unique())}")

    # ---------- summary（n=25 配对）----------
    rows = []
    for lam, d in opt.groupby("lambda"):
        d = d.sort_values(["seed", "fold"])
        bf1, bauc = paired_block(d, "f1"), paired_block(d, "auc")
        rows.append({
            "lambda": lam, "n_pairs": len(d),
            "mean_dF1": bf1["mean"], "p_ttest_F1": bf1["p_t"], "p_wilcox_F1": bf1["p_w"],
            "cohen_d_F1": bf1["d"],
            "mean_dAUC": bauc["mean"], "p_ttest_AUC": bauc["p_t"], "p_wilcox_AUC": bauc["p_w"],
            "cohen_d_AUC": bauc["d"],
            "compliant_rate": float(d.compliant.mean()),
            "better_rate": float(d.better_than_prior.mean()),
            "n_compliant_and_better": int((d.compliant & d.better_than_prior).sum()),
            "n_all": len(d),
            "mean_dAUC_s0prior": float(d.dAUC_s0.mean()),
            "p_ttest_AUC_s0prior": paired_block(
                d.rename(columns={"f1_prior": "_f", "auc_prior": "_a"})
                 .assign(f1_prior=d.f1_prior_s0, auc_prior=d.auc_prior_s0), "auc")["p_t"],
            "mean_D_beta": float(d.d_beta.mean()), "std_D_beta": float(d.d_beta.std(ddof=1)),
            "mean_F1": float(d.f1.mean()), "mean_AUC": float(d.auc.mean()),
            "mean_n_compliant_candidates": float(d.n_compliant_candidates.mean()),
        })
    summ = pd.DataFrame(rows).sort_values("lambda").reset_index(drop=True)
    summ.to_csv(os.path.join(root, "v2_grouped_multiseed_summary.csv"), index=False, encoding="utf-8")

    # ---------- by-fold（n=5 保守）----------
    rows5 = []
    for lam, d in opt.groupby("lambda"):
        g = d.groupby("fold").agg(f1=("f1", "mean"), auc=("auc", "mean"),
                                  f1_prior=("f1_prior", "mean"), auc_prior=("auc_prior", "mean"),
                                  d_beta=("d_beta", "mean"), compliant=("compliant", "mean"))
        bf1 = paired_block(g.reset_index(), "f1")
        bauc = paired_block(g.reset_index(), "auc")
        rows5.append({"lambda": lam, "n_folds": len(g),
                      "mean_dF1": bf1["mean"], "p_ttest_F1": bf1["p_t"], "p_wilcox_F1": bf1["p_w"],
                      "mean_dAUC": bauc["mean"], "p_ttest_AUC": bauc["p_t"],
                      "p_wilcox_AUC": bauc["p_w"], "cohen_d_AUC": bauc["d"],
                      "mean_D_beta": float(g.d_beta.mean())})
    byfold = pd.DataFrame(rows5).sort_values("lambda").reset_index(drop=True)
    byfold.to_csv(os.path.join(root, "v2_grouped_multiseed_byfold.csv"), index=False, encoding="utf-8")

    # ---------- 打印 ----------
    pd.set_option("display.width", 200)
    print()
    print(summ[["lambda", "n_pairs", "mean_dF1", "p_ttest_F1", "p_wilcox_F1",
                "mean_dAUC", "p_ttest_AUC", "p_wilcox_AUC", "cohen_d_AUC",
                "compliant_rate", "better_rate", "n_compliant_and_better",
                "mean_D_beta"]].round(4).to_string(index=False))
    print()
    print("refs 混淆检验（复用 seed0 先验 vs 同种子先验）：")
    print(summ[["lambda", "mean_dAUC", "mean_dAUC_s0prior",
                "p_ttest_AUC", "p_ttest_AUC_s0prior"]].round(4).to_string(index=False))
    print()
    print("按折保守检验（n=5，先按折内 5 个种子平均再配对）：")
    print(byfold.round(4).to_string(index=False))
    print()
    print("每 λ 的 run 数 / 合规候选均值 / 轨迹最小 D_β：")
    print(summ[["lambda", "n_all", "mean_n_compliant_candidates"]].round(2).to_string(index=False))

    # ---------- 判断 ----------
    print()
    hit = summ[(summ.p_ttest_AUC < 0.05) | (summ.p_ttest_F1 < 0.05)
               | (summ.p_wilcox_AUC < 0.05) | (summ.p_wilcox_F1 < 0.05)]
    if len(hit):
        print("[判断] 存在 p<0.05 的 λ：")
        for _, r in hit.iterrows():
            print(f"   λ={r['lambda']}: ΔAUC={r.mean_dAUC:+.4f} (p_t={r.p_ttest_AUC:.4g}, "
                  f"p_w={r.p_wilcox_AUC:.4g}, d={r.cohen_d_AUC:+.3f}) | "
                  f"ΔF1={r.mean_dF1:+.4f} (p_t={r.p_ttest_F1:.4g}, p_w={r.p_wilcox_F1:.4g})")
        print("   => 分支 A")
    else:
        best = summ.loc[summ[["p_ttest_AUC", "p_wilcox_AUC"]].min(axis=1).idxmin()]
        print(f"[判断] 全部 λ 的 p≥0.05；最小 p_AUC={best.p_ttest_AUC:.4f}"
              f"（λ={best['lambda']}, n={int(best.n_pairs)}）。=> 分支 B")
    print()
    print("合规且优于先验的绝对次数（每 λ，满分 25）：",
          {float(r['lambda']): int(r.n_compliant_and_better) for _, r in summ.iterrows()})
    return 0


if __name__ == "__main__":
    sys.exit(main())
