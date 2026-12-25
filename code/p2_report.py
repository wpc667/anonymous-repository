"""p2_report.py — paper2 结果聚合与统计检验：从 summary CSV 生成报告用表（禁止手算）。

职责：
  1. 合并各阶段的 summary_{shard}.csv（按 tag 去重，保留最后一次写入）；
  2. 生成 E0–E4 的均值±标准差表；
  3. 配对检验（配对单位 = 同折同种子，绝不跨折混算）：
     - E1：flat vs ibrnet（同 rules/seed/fold）；llm vs random、llm vs uniform；
     - E2：各 λ 与 λ=0 / 先验（none）逐折配对；
     - E3：校准后 vs 裸 argmax（同 config 同行配对）；
     - E4：5×2 CV 下两配置逐 (seed, rep, half) 配对；
  4. 输出 paper2/results/v2/aggregated/*.csv + stats.json（报告直接引用）。

用法：python p2_report.py [--results ../results]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys_path = os.path.join(HERE, "..", "results", "v2", "aggregated")
METRICS = ["acc", "macroF1", "auc", "kappa", "warn_recall_S", "val_auc", "val_macroF1",
           "D_beta", "CiR"]


def load_stage(root, stage):
    files = sorted(glob.glob(os.path.join(root, stage, "summary_*.csv")))
    if not files:
        return pd.DataFrame()
    dfs = []
    for f in files:
        try:
            d = pd.read_csv(f)
        except Exception:
            continue
        if len(d):
            dfs.append(d)
    if not dfs:
        return pd.DataFrame()
    df = pd.concat(dfs, ignore_index=True)
    df = df[df.get("error").isna()] if "error" in df.columns else df
    df = df.drop_duplicates(subset=["tag"], keep="last")
    return df


def ms(df, cols=METRICS):
    """均值±标准差（跳过全 NaN 列）。"""
    out = {}
    for c in cols:
        if c in df.columns:
            v = pd.to_numeric(df[c], errors="coerce").dropna()
            if len(v):
                out[c] = f"{v.mean():.4f}±{v.std(ddof=1):.4f}" if len(v) > 1 else f"{v.iloc[0]:.4f}"
    out["n"] = len(df)
    return out


def paired(df_a, df_b, keys=("seed", "fold"), metric="macroF1", names=("a", "b")):
    """按 keys 对齐后做配对 t / Wilcoxon。"""
    from p2_metrics import paired_tests
    a = df_a.set_index(list(keys))[metric]
    b = df_b.set_index(list(keys))[metric]
    idx = a.index.intersection(b.index)
    if len(idx) < 3:
        return None
    return paired_tests(a.loc[idx].values, b.loc[idx].values, names=names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default=os.path.join(HERE, "..", "results"))
    args = ap.parse_args()
    root = args.results
    outdir = os.path.join(root, "v2", "aggregated")
    os.makedirs(outdir, exist_ok=True)
    stats = {}

    # ---------- E0：Wang 复现 + 黑箱基线 ----------
    e0 = load_stage(root, "E0")
    if len(e0):
        rows = []
        for _, r in e0.iterrows():
            rows.append({"tag": r["tag"], "arch": r["arch"], "rules": r["rules"],
                         "optim": r["optim"], "acc": r["acc"], "macroF1": r["macroF1"],
                         "auc": r["auc"], "warn_recall_S": r["warn_recall_S"],
                         "ci_auc": r.get("ci_auc")})
        e0t = pd.DataFrame(rows)
        e0t.to_csv(os.path.join(outdir, "E0_wang_table.csv"), index=False)
        stats["E0"] = rows

    # ---------- E1：结构级 × 组件级消融 ----------
    e1 = load_stage(root, "E1")
    if len(e1):
        g = e1.groupby(["arch", "rules"])
        rows = []
        for (arch, rules), d in g:
            row = {"arch": arch, "rules": rules, **ms(d)}
            rows.append(row)
        e1t = pd.DataFrame(rows)
        e1t.to_csv(os.path.join(outdir, "E1_ablation.csv"), index=False)
        stats["E1_table"] = rows

        # 配对检验：flat vs ibrnet（同 rules）
        tests = []
        for rules in ["llm", "random", "uniform"]:
            a = e1[(e1.arch == "flat") & (e1.rules == rules)]
            b = e1[(e1.arch == "ibrnet") & (e1.rules == rules)]
            for metric in ["macroF1", "auc", "acc"]:
                t = paired(a, b, metric=metric, names=(f"flat_{rules}", f"ibrnet_{rules}"))
                if t:
                    t["metric"] = metric
                    tests.append(t)
        # 配对检验：llm vs random / uniform（同 arch）
        for arch in ["flat", "ibrnet"]:
            for other in ["random", "uniform"]:
                a = e1[(e1.arch == arch) & (e1.rules == "llm")]
                b = e1[(e1.arch == arch) & (e1.rules == other)]
                for metric in ["macroF1", "auc"]:
                    t = paired(a, b, metric=metric, names=(f"llm_{arch}", f"{other}_{arch}"))
                    if t:
                        t["metric"] = metric
                        tests.append(t)
        # flat+expert vs ibrnet+llm（"9 条专家表 vs 分层 LLM"）
        a = e1[(e1.arch == "flat") & (e1.rules == "expert")]
        b = e1[(e1.arch == "ibrnet") & (e1.rules == "llm")]
        for metric in ["macroF1", "auc"]:
            t = paired(a, b, metric=metric, names=("flat_expert", "ibrnet_llm"))
            if t:
                t["metric"] = metric
                tests.append(t)
        pd.DataFrame(tests).to_csv(os.path.join(outdir, "E1_paired_tests.csv"), index=False)
        stats["E1_tests"] = tests

    # ---------- E2：λ 扫描 ----------
    e2 = load_stage(root, "E2")
    if len(e2):
        e2["lam_label"] = e2.apply(
            lambda r: "prior(none)" if r["optim"] == "none" else f"lambda={r['lam']}", axis=1)
        rows = []
        for lab, d in e2.groupby("lam_label"):
            rows.append({"config": lab, **ms(d)})
        pd.DataFrame(rows).sort_values("config").to_csv(
            os.path.join(outdir, "E2_lambda_scan.csv"), index=False)
        stats["E2_table"] = rows
        tests = []
        base = e2[e2.optim == "none"]
        for lab, d in e2[e2.optim == "l1"].groupby("lam_label"):
            for metric in ["macroF1", "auc", "D_beta"]:
                t = paired(d, base, metric=metric, names=(lab, "prior(none)"))
                if t:
                    t["metric"] = metric
                    tests.append(t)
        pd.DataFrame(tests).to_csv(os.path.join(outdir, "E2_paired_tests.csv"), index=False)
        stats["E2_tests"] = tests

    # ---------- E3：决策层校准 ----------
    e3 = load_stage(root, "E3")
    if len(e3):
        # 与 E1/E2 的同配置 none 行配对（校准不改变模型，只改判类阈值）
        pool = pd.concat([d for d in [e1, e2] if len(d)], ignore_index=True)
        pool = pool[(pool.calibrate == "none") & (pool.arch != "blackbox")]
        rows, tests = [], []
        for kind in ["belief_weighted", "entropy", "maxbeta"]:
            col = f"macroF1_cal_{kind}"
            if col not in e3.columns:
                continue
            d = e3.dropna(subset=[col])
            rows.append({"calib": kind, "macroF1": f"{d[col].mean():.4f}±{d[col].std(ddof=1):.4f}",
                         "acc": f"{d['acc_cal_' + kind].mean():.4f}±{d['acc_cal_' + kind].std(ddof=1):.4f}",
                         "warn_recall_S": f"{d['warn_recall_cal_' + kind].mean():.4f}±{d['warn_recall_cal_' + kind].std(ddof=1):.4f}",
                         "n": len(d)})
            # 配对：同 (seed,fold) 的校准 vs 裸 argmax（E3 行内自带 acc/macroF1）
            a = d.set_index(["seed", "fold"])[col]
            b = d.set_index(["seed", "fold"])["macroF1"]
            idx = a.index.intersection(b.index)
            if len(idx) >= 3:
                from p2_metrics import paired_tests
                t = paired_tests(a.loc[idx].values, b.loc[idx].values,
                                 names=(f"cal_{kind}", "argmax"))
                t["metric"] = "macroF1"
                tests.append(t)
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "E3_calibration.csv"), index=False)
        pd.DataFrame(tests).to_csv(os.path.join(outdir, "E3_paired_tests.csv"), index=False)
        stats["E3_table"] = rows
        stats["E3_tests"] = tests

    # ---------- E4：5×2 CV 主实验 ----------
    e4 = load_stage(root, "E4")
    if len(e4):
        e4["cfg"] = e4.apply(lambda r: f"{r['arch']}_{r['rules']}_{r['optim']}"
                             + ("" if pd.isna(r["lam"]) else f"_lam{r['lam']}"), axis=1)
        rows = []
        for cfg, d in e4.groupby("cfg"):
            rows.append({"config": cfg, **ms(d)})
        pd.DataFrame(rows).to_csv(os.path.join(outdir, "E4_cv5x2.csv"), index=False)
        stats["E4_table"] = rows
        # 两配置逐 (seed, rep, half) 配对
        cfgs = sorted(e4.cfg.unique())
        tests = []
        for i in range(len(cfgs)):
            for j in range(i + 1, len(cfgs)):
                a = e4[e4.cfg == cfgs[i]]
                b = e4[e4.cfg == cfgs[j]]
                for metric in ["macroF1", "auc"]:
                    t = paired(a, b, metric=metric, names=(cfgs[i], cfgs[j]))
                    if t:
                        t["metric"] = metric
                        tests.append(t)
        pd.DataFrame(tests).to_csv(os.path.join(outdir, "E4_paired_tests.csv"), index=False)
        stats["E4_tests"] = tests

    with open(os.path.join(outdir, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=1, default=float)
    print(f"[report] 聚合表 -> {outdir}")
    for k in stats:
        print(f"  {k}: {len(stats[k])} 行")


if __name__ == "__main__":
    main()
