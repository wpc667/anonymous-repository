# -*- coding: utf-8 -*-
"""p2_interp_summary.py — 把 §6.5 引用的派生聚合值落盘（可溯源）。"""
import csv, glob, os
import numpy as np, pandas as pd
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")


def main():
    rows = []
    cf = pd.read_csv(os.path.join(OUT, "v6_counterfactual.csv"))
    for m in ("low_rank_BRB", "MLP"):
        sub = cf[(cf.model == m) & (cf.grid == "ref_all")]
        rows.append(("cf_all_attr_dist", m, round(float(sub.dist.mean()), 2), "sd 单位 L1"))
        sub1 = cf[(cf.model == m) & (cf.grid == "ref")]
        rows.append(("cf_single_attr_flip_share", m, round(float(sub1.found.mean()), 3), "比例"))
    cal = pd.read_csv(os.path.join(OUT, "v6_calibration_interpretation.csv"))
    rows.append(("calibration_decision_flip_pct", "flat+LLM", round(float(cal.disagree_share.mean()) * 100, 1), "%"))
    # 漂移率（重算，与 p9 同口径）
    rs = G.ruleset_for("llm"); rules = rs.flat_rules()
    prior = np.stack([r.belief for r in rules]).argmax(1)
    flips = tot = 0
    for p_ in sorted(glob.glob(os.path.join(G.ROOT, "results/E2G/*lam0.5*gp3/predictions.npz"))):
        am = np.load(p_)["beta"].argmax(1)
        flips += int((am != prior).sum()); tot += len(prior)
    rows.append(("anchoring_argmax_flip_pct", "flat λ=0.5", round(100 * flips / tot, 1), "%"))
    st = pd.read_csv(os.path.join(OUT, "v6_stability_e2g.csv"))
    rows.append(("seed_tau_after_anchoring", "flat λ=0.5", round(float(st.tau_mean.mean()), 3), "Kendall τ-b"))
    sp = pd.read_csv(os.path.join(OUT, "v6_sparsity_coverage.csv"))
    spf = sp[sp.config == "flat_llm"]
    rows.append(("mean_active_rules", "flat+LLM", round(float(spf.mean_active.mean()), 1), "α>0.01"))
    fa = pd.read_csv(os.path.join(OUT, "v6_faithfulness_deletion_insertion.csv"))
    sub = fa[(fa.config == "flat_llm") & (fa.ordering == "alpha")]
    rows.append(("deletion_auc_alpha", "flat+LLM", round(float(sub.deletion_auc.mean()), 3), "越低越忠实"))
    ra = pd.read_csv(os.path.join(OUT, "v6_rule_audit.csv"))
    con_rules = set(ra[ra.kind == "conflict"].rule_a) | set(ra[ra.kind == "conflict"].rule_b)
    rows.append(("conflict_pairs", "OULAD", int((ra.kind == "conflict").sum()), "距离≤1 且 argmax 相反"))

    rows.append(("mean_active_rules", "ibrnet+LLM", round(float(sp[sp.config == "ibrnet_llm"].mean_active.mean()), 2), "α>0.01"))
    rows.append(("never_fired_rules", "flat+LLM", round(float(spf.n_never_activated.mean()), 1), "条"))
    rows.append(("never_fired_pct", "flat+LLM", round(100 * float(spf.frac_never.mean()), 1), "%"))
    rows.append(("conflict_rule_share_pct", "OULAD", round(100 * len(con_rules) / 108, 1), "%"))
    p = os.path.join(OUT, "v6_interp_summary.csv")
    with open(p, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "config", "value", "unit"]); w.writerows(rows)
    print(open(p).read())


if __name__ == "__main__":
    main()
