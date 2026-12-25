# -*- coding: utf-8 -*-
"""p2_interp_fig4.py — Fig 4：可解释性-性能 Pareto（AUC × 忠实度差）。"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
FIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "manuscript", "figures")


def main():
    d = pd.read_csv(os.path.join(OUT, "v6_pareto.csv"))
    g = d.groupby("config").agg(auc=("auc", "mean"), gap=("faith_gap", "mean"),
                                sd_auc=("auc", "std"), sd_gap=("faith_gap", "std")).reset_index()
    g = g.dropna()
    g = g[g.config != "flat_uniform"]              # 退化配置（gap≡0）不参与前沿
    label = {"flat_llm": "flat + LLM", "ibrnet_llm": "IBRNet + LLM",
             "flat_expert": "flat + Expert(9)", "flat_random": "flat + Random",
             "ibrnet_random": "IBRNet + Random", "flat_llm_calibrated": "flat + LLM + calib"}
    for name, (w, h) in {"single": (3.5, 3.0), "double": (7.0, 4.2)}.items():
        fig, ax = plt.subplots(figsize=(w, h))
        # Pareto 前沿：AUC 与 gap 同时最大
        pts = g.sort_values("auc", ascending=False)
        best_gap, front = -1, []
        for _, r in pts.iterrows():
            if r.gap > best_gap:
                front.append(r); best_gap = r.gap
        fr = pd.DataFrame(front).sort_values("auc")
        ax.plot(fr.auc, fr.gap, "--", color="0.6", lw=1, zorder=1, label="Pareto front")
        for _, r in g.iterrows():
            ax.errorbar(r.auc, r.gap, xerr=r.sd_auc, yerr=r.sd_gap, fmt="o", ms=5,
                        color="#2b6cb0" if "llm" in r.config else "0.45",
                        capsize=2, lw=0.8, zorder=3)
            ax.annotate(label.get(r.config, r.config), (r.auc, r.gap),
                        textcoords="offset points", xytext=(5, 5), fontsize=6.5 if w < 5 else 8)
        ax.set_xlabel("Macro-OvR AUC (group_kfold)", fontsize=8)
        ax.set_ylabel("Faithfulness gap  AUC$_{del}$(random) − AUC$_{del}$($\\alpha$)", fontsize=8)
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.25, ls=":")
        ax.legend(fontsize=7, frameon=False, loc="lower right")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = os.path.join(FIG, "fig4_pareto_%s.%s" % (name, ext))
            fig.savefig(p, dpi=300, bbox_inches="tight")
            print("saved", p)
        plt.close(fig)
    print(g.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
