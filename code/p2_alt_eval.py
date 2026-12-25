# -*- coding: utf-8 -*-
"""p2_alt_eval.py — 把换模型得到的规则先验（RuleSet canonical）放进与 E1/E3 完全相同的
5 折流程里评一遍，并与 data/llm_rules.json（原 DeepSeek 先验）及对照先验做折级配对比较。

只在论文口径的 group_kfold、seed=0、folds 0..4、optim=none 下跑（与 5.1/5.3 一致）；
directly 复用 p2_exp.run_one（同特征、同隶属函数、同参考状态、同 ER/CCR 引擎），
唯一替换的是 get_ruleset("alt") 返回的 RuleSet。

用法：
  python p2_alt_eval.py --rules-file ../data/p2_rules_alt_<slug>.json --tag alt_<slug>
  python p2_alt_eval.py --rules-file ../data/p2_rules_parsed.json --tag sanity_llm --out ../results_alt_sanity
输出：
  <out>/E1/<arch>_<tag>_none_group_kfold_s0_f{f}/metrics.json  （同 E1 结构）
  <out>/alt_rows_<tag>.csv
  <out>/alt_vs_baselines_<tag>.csv
"""
import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
sys.path.insert(0, HERE)

import p2_exp                         # noqa: E402
from p2_rules import RuleSet          # noqa: E402

BASELINE_PRIORS = ["llm", "uniform", "random"]
METRICS = ["acc", "macroF1", "auc", "warn_recall_S"]


def load_e1(arch, prior, seed=0, folds=5, results_dir=None):
    results_dir = results_dir or os.path.join(ROOT, "results")
    rows = []
    for f in range(folds):
        p = os.path.join(results_dir, "E1", "%s_%s_none_group_kfold_s%d_f%d" % (arch, prior, seed, f),
                         "metrics.json")
        if not os.path.exists(p):
            continue
        d = json.load(open(p))
        t = d["test"]
        rows.append(dict(arch=arch, prior=prior, fold=f, **{m: t[m] for m in METRICS}))
    return pd.DataFrame(rows)


def paired_stats(a, b):
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    tp = float(stats.ttest_rel(a, b).pvalue) if np.allclose(d, 0) is False else 1.0
    try:
        wp = float(stats.wilcoxon(d).pvalue)
    except Exception:
        wp = 1.0
    return d.mean(), int((d > 0).sum()), tp, wp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rules-file", required=True, help="p2_rules save 格式（RuleSet canonical）")
    ap.add_argument("--tag", default="alt")
    ap.add_argument("--out", default=os.path.join(ROOT, "results_alt"))
    ap.add_argument("--archs", nargs="+", default=["flat", "ibrnet"], choices=["flat", "ibrnet"])
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--calibrate", default="none", choices=["none", "threshold"])
    ap.add_argument("--results-dir", default=os.path.join(ROOT, "results"),
                    help="E1/E3 基线结果所在目录（只读比较用）")
    args = ap.parse_args()

    rs = RuleSet.load(args.rules_file)
    rs.source = "alt"
    orig_get = p2_exp.get_ruleset

    def get_ruleset(source, seed):
        if source == "alt":
            return rs
        return orig_get(source, seed)

    p2_exp.get_ruleset = get_ruleset
    os.makedirs(args.out, exist_ok=True)

    rows = []
    for arch in args.archs:
        for f in range(args.folds):
            cfg = p2_exp._cfg("E1", arch, "alt", "none", args.calibrate, "group_kfold",
                              args.seed, fold=f)
            cfg["tag"] = "%s_%s_none%s_group_kfold_s%d_f%d" % (
                arch, args.tag, "" if args.calibrate == "none" else "_" + args.calibrate,
                args.seed, f)
            row = p2_exp.run_one(cfg, args.out, verbose=True)
            rows.append(row)
    df = pd.DataFrame(rows)
    out_csv = os.path.join(args.out, "alt_rows_%s%s.csv" % (
        args.tag, "" if args.calibrate == "none" else "_" + args.calibrate))
    df.to_csv(out_csv, index=False)
    print("\n[saved]", out_csv)

    # ---------- 与 E1 基线（n=5）配对比较 ----------
    o = []
    for arch in args.archs:
        alt = df[df.arch == arch].sort_values("fold")
        for prior in BASELINE_PRIORS:
            if prior == "uniform":
                b = load_e1(arch, "uniform", args.seed, args.folds, args.results_dir)
            elif prior == "random":
                b = load_e1(arch, "random", args.seed, args.folds, args.results_dir)
            else:
                b = load_e1(arch, "llm", args.seed, args.folds, args.results_dir)
            if len(b) == 0:
                continue
            b = b.sort_values("fold")
            for m in METRICS:
                dm, w, tp, wp = paired_stats(alt[m].values[:len(b)], b[m].values)
                o.append(dict(arch=arch, prior=prior, metric=m,
                              alt_mean=round(float(alt[m].mean()), 4),
                              alt_sd=round(float(alt[m].std(ddof=1)), 4),
                              base_mean=round(float(b[m].mean()), 4),
                              base_sd=round(float(b[m].std(ddof=1)), 4),
                              diff=round(float(dm), 4), wins="%d/%d" % (w, len(b)),
                              t_p=round(tp, 4), wilcoxon_p=round(wp, 4)))
    oc = pd.DataFrame(o)
    if len(oc):
        oc["metric"] = pd.Categorical(oc["metric"], METRICS, ordered=True)
        oc = oc.sort_values(["arch", "prior", "metric"])
        out2 = os.path.join(args.out, "alt_vs_baselines_%s%s.csv" % (
            args.tag, "" if args.calibrate == "none" else "_" + args.calibrate))
        oc.to_csv(out2, index=False)
        print("\n[saved]", out2)
        print(oc.to_string(index=False))

    # ---------- 如跑了校准：报 argmax→threshold 的折级增量 ----------
    if args.calibrate == "threshold":
        g = []
        for arch in args.archs:
            sub = df[df.arch == arch].sort_values("fold")
            if "macroF1_cal_belief_weighted" not in sub:
                continue
            for kind in ["belief_weighted", "entropy", "maxbeta"]:
                base_f1 = sub["macroF1"].values
                cal_f1 = sub["macroF1_cal_" + kind].values
                g.append(dict(arch=arch, score=kind,
                              argmax=round(float(base_f1.mean()), 4),
                              calibrated=round(float(cal_f1.mean()), 4),
                              gain=round(float((cal_f1 - base_f1).mean()), 4),
                              folds_better="%d/%d" % (int((cal_f1 > base_f1).sum()), len(sub))))
        if g:
            gd = pd.DataFrame(g)
            gd.to_csv(os.path.join(args.out, "alt_calibration_gain_%s.csv" % args.tag), index=False)
            print("\n", gd.to_string(index=False))


if __name__ == "__main__":
    main()
