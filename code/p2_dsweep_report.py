"""p2_dsweep_report.py — D∈{0.4,0.6,0.8} 扫描 + E0 flat+L1(wang) 聚合。

输入：
  ../results_dsweep/single/*/metrics.json      D=0.4/0.6/0.8 各 25 次（共 75）
  ../results/E2G/*none*/metrics.json           同种子同折先验（与 D=0.50 消融同一批，保证可比）
  ../results/v2_d050_summary.csv               D=0.30 / 0.50 的既有汇总（只读，不改）
输出（全部新增文件）：
  ../results/v2_d040_d060_d080_raw.csv
  ../results/v2_d_sweep_summary.csv           D∈{0.3,0.4,0.5,0.6,0.8} 五行
  ../results/v2_d_sweep_curve.png
  ../results/v2_e0_flat_l1_wang.csv
配对：(seed, fold) 一一配对，不混算。
"""
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
RES = os.path.join(ROOT, "results")


def read(p):
    d = json.load(open(p, encoding="utf-8"))
    c = d["config"]
    lp = os.path.join(os.path.dirname(p), "optim_log.json")
    lg = json.load(open(lp, encoding="utf-8")) if os.path.exists(lp) else {}
    gens = [g for g in lg.get("generations", []) if "D_beta" in g and g["gen"] >= 0]
    return {
        "d_cap": float(c.get("d_cap", 0.30)),
        "lambda": None if c["optim"] == "none" else float(c.get("lam")),
        "seed": int(c["seed"]), "fold": int(c.get("fold", 0)),
        "f1": d["test"]["macroF1"], "auc": d["test"]["auc"], "acc": d["test"]["acc"],
        "d_beta": d["diagnostics"]["D_beta"], "CiR": d["diagnostics"]["CiR"],
        "dim": lg.get("dim"),
        "n_candidates": int(sum(1 for g in gens if g.get("constraint_ok"))),
        "min_D_beta": float(min(g["D_beta"] for g in gens)) if gens else 0.0,
        "wall_sec": d.get("wall_sec"),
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
    opt = pd.DataFrame([read(p) for p in sorted(glob.glob(
        os.path.join(ROOT, "results_dsweep", "single", "*", "metrics.json")))])
    if opt.empty:
        raise SystemExit("results_dsweep 还没有结果")

    pri = pd.DataFrame([read(p) for p in sorted(glob.glob(
        os.path.join(RES, "E2G", "*none*", "metrics.json")))])
    pri = pri[["seed", "fold", "f1", "auc"]].rename(
        columns={"f1": "f1_prior", "auc": "auc_prior"})
    pri15 = pri.drop_duplicates(subset=["seed", "fold"])

    df = opt.merge(pri15, on=["seed", "fold"], how="left")
    miss = int(df.f1_prior.isna().sum())
    df["dF1"] = df.f1 - df.f1_prior
    df["dAUC"] = df.auc - df.auc_prior
    df["compliant"] = df.d_beta <= df.d_cap + 1e-9
    df["better_than_prior"] = (df.dF1 > 1e-12) | (df.dAUC > 1e-12)

    cols = ["d_cap", "lambda", "seed", "fold", "f1", "auc", "d_beta", "compliant",
            "better_than_prior", "acc", "dF1", "dAUC", "f1_prior", "auc_prior",
            "dim", "n_candidates", "min_D_beta", "wall_sec"]
    out = df[cols].sort_values(["d_cap", "seed", "fold"])
    out.to_csv(os.path.join(RES, "v2_d040_d060_d080_raw.csv"), index=False, encoding="utf-8")
    print(f"raw {len(out)} 行（先验缺失 {miss}）")
    print(out.groupby("d_cap").size().to_string())

    rows = []
    for cap, g in df.groupby("d_cap"):
        mf1, pf1, wf1, _ = paired(g.f1, g.f1_prior)
        mauc, pauc, wauc, dauc = paired(g.auc, g.auc_prior)
        rows.append({
            "setting": "grouped, D<=%.2f, lam=0.5" % cap, "dim": int(g.dim.dropna().iloc[0]),
            "n_pairs": len(g), "mean_dF1": mf1, "p_ttest_F1": pf1, "p_wilcox_F1": wf1,
            "mean_dAUC": mauc, "p_ttest_AUC": pauc, "p_wilcox_AUC": wauc, "cohen_d_AUC": dauc,
            "compliant_rate": float(g.compliant.mean()),
            "better_rate": float(g.better_than_prior.mean()),
            "mean_D_beta": float(g.d_beta.mean()),
            "mean_n_candidates": float(g.n_candidates.mean()),
            "n_compliant_and_better": int((g.compliant & g.better_than_prior).sum()),
        })
    new = pd.DataFrame(rows)

    old = pd.read_csv(os.path.join(RES, "v2_d050_summary.csv"))
    merged = pd.concat([old[new.columns.intersection(old.columns).tolist()], new], ignore_index=True) \
        if set(old.columns) == set(new.columns) else pd.concat([old, new], ignore_index=True)
    merged["cap"] = merged.setting.str.extract(r"D<=([\d.]+)").astype(float)
    merged = merged.sort_values("cap").reset_index(drop=True)
    merged.drop(columns=["cap"]).to_csv(os.path.join(RES, "v2_d_sweep_summary.csv"),
                                        index=False, encoding="utf-8")

    pd.set_option("display.width", 240)
    show = ["setting", "n_pairs", "mean_D_beta", "mean_n_candidates", "mean_dF1", "p_ttest_F1",
            "mean_dAUC", "p_ttest_AUC", "p_wilcox_AUC", "cohen_d_AUC", "n_compliant_and_better"]
    print("\n=== D 扫描汇总 ===")
    print(merged[show].round(4).to_string(index=False))

    # ---------- 曲线 ----------
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.ticker as tk
        fig, ax = plt.subplots(figsize=(6.6, 4.3), dpi=200)
        ax.axhline(0, color="0.55", lw=0.9)
        ax.plot(merged.cap, merged.mean_dAUC, "o-", color="#2b6cb0", lw=1.8, ms=6,
                label=r"$\Delta$AUC (mean, n=25 pairs)")
        for _, r in merged.iterrows():
            ax.annotate("p=%.3f" % r.p_ttest_AUC, (r.cap, r.mean_dAUC),
                        textcoords="offset points", xytext=(6, 7), fontsize=7.5, color="0.25")
        ax.set_xlabel("fidelity cap  D")
        ax.set_ylabel(r"$\Delta$AUC vs same-fold prior")
        ax.set_title(r"D sweep, 48 dims, $\lambda$=0.5, 25 paired runs per cap")
        ax.set_xticks(merged.cap.tolist())
        ax.xaxis.set_major_formatter(tk.FormatStrFormatter("%.1f"))
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=8, loc="upper left")
        fig.tight_layout()
        png = os.path.join(RES, "v2_d_sweep_curve.png")
        fig.savefig(png)
        print("\ncurve ->", png)
    except Exception as e:
        print("plot failed:", e)

    # ---------- E0 flat+L1 wang ----------
    e0 = sorted(glob.glob(os.path.join(ROOT, "results_e0flatl1", "single", "*", "metrics.json")))
    if e0:
        r = read(e0[0])
        row = {"split": "wang", "fold": r["fold"], "arch": "flat", "rules": "llm", "optim": "l1",
               "lambda": r["lambda"], "macroF1": r["f1"], "auc": r["auc"], "acc": r["acc"],
               "d_beta": r["d_beta"], "CiR": r["CiR"], "dim": r["dim"],
               "n_candidates": r["n_candidates"], "min_D_beta": r["min_D_beta"],
               "compliant": r["d_beta"] <= 0.30 + 1e-9,
               "better_than_prior": None, "wall_sec": r["wall_sec"]}
        # 与同划分的 flat 无优化臂配对（E0 的 flat_llm_none wang）
        cand = glob.glob(os.path.join(RES, "E0", "*flat_llm_none_wang*", "metrics.json"))
        if cand:
            pr = read(cand[0])
            row.update({"f1_prior": pr["f1"], "auc_prior": pr["auc"],
                        "dF1": r["f1"] - pr["f1"], "dAUC": r["auc"] - pr["auc"],
                        "better_than_prior": (r["auc"] > pr["auc"] or r["f1"] > pr["f1"])})
        pd.DataFrame([row]).to_csv(os.path.join(RES, "v2_e0_flat_l1_wang.csv"),
                                   index=False, encoding="utf-8")
        print("\n=== E0 flat+L1 (wang) ===")
        print(pd.DataFrame([row]).round(4).to_string(index=False))
    else:
        print("\nE0 flat+L1 尚未完成")


if __name__ == "__main__":
    main()
