# -*- coding: utf-8 -*-
"""p2_interp_p6.py — 阶段六：校准对解释的影响。

校准是**决策层**变换：s = w1·β_M + w2·β_S，双阈值判类；它不触碰 α、β、θ，
因此"哪些规则重要"的排序在做完校准后**恒等**（τ=1 是构造性的，不是实证发现）。
本阶段测的是另一件事：校准改变了多少**决策**，以及这些决策的证据结构。
"""
import csv, glob, json, os
import numpy as np, torch
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_calibration_interpretation.csv")


def apply_thr(s, t_lo, t_hi):
    return np.where(s >= t_hi, 2, np.where(s >= t_lo, 1, 0))


def main():
    rows = []
    for mp in sorted(glob.glob(os.path.join(G.ROOT, "results/E3/*/metrics.json"))):
        d = json.load(open(mp))
        tag = d["config"]["tag"]
        cp = d["calib_params"]["belief_weighted"]
        npz = np.load(os.path.join(os.path.dirname(mp), "predictions.npz"))
        probs = npz["probs"].astype(np.float64)
        a = G.T(npz["activations"])
        s = cp["w1"] * probs[:, 1] + cp["w2"] * probs[:, 2]
        dec = apply_thr(s, cp["t_low"], cp["t_high"])
        raw = probs.argmax(1)
        disagree = dec != raw
        # 不一致样本的证据结构：它们被"下推/上推"到哪一类
        rows.append(dict(
            run=tag, n_test=int(len(probs)),
            disagree_share=float(disagree.mean()),
            calib_acc=float((dec == npz["labels"]).mean()),
            raw_acc=float((raw == npz["labels"]).mean()),
            t_low=cp["t_low"], t_high=cp["t_high"], w1=cp["w1"], w2=cp["w2"],
            tau_alpha_ranking=1.0,
            note="calibration is post-hoc; alpha/beta/theta unchanged -> rule ranking identical by construction",
        ))
    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    import pandas as pd
    d = pd.DataFrame(rows)
    print(d[["run", "n_test", "disagree_share", "calib_acc", "raw_acc"]].to_string(index=False))
    print("\n平均：不一致 %.1f%% | 校准前 ACC %.4f → 校准后 %.4f" % (
        100 * d.disagree_share.mean(), d.raw_acc.mean(), d.calib_acc.mean()))

    # C1/C2：从 trace 读回决策与阈值
    for i in (1, 2):
        t = json.load(open(os.path.join(G.GROOT if False else G.ROOT, "manuscript/cases/case%d_trace.json" % i)))
        fus = t["fusion"]
        print("C%d: final=%s | npz_probs=%s | steps=%d" % (
            i, fus.get("final_prediction"), [round(float(x), 3) for x in fus.get("npz_probs", [])],
            len(fus.get("steps", []))))


if __name__ == "__main__":
    main()
