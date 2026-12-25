# -*- coding: utf-8 -*-
"""p2_interp_fig5.py — Fig 5：可解释性证据矩阵（7 维归一化条形图，修复前后对照）。"""
import csv, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "manuscript", "figures")

# (维度, 修复前, 修复后, 状态)  归一化到 0–1，定义见 README/报告
ROWS = [
    ("Faithfulness (deletion AUC gap)", 1.000, 1.000, "strong"),
    ("Perturbation stability (τ, 1% noise)", 0.882, 0.882, "strong"),
    ("Sparsity (top-5 coverage)", 0.927, 0.927, "strong"),
    ("SHAP agreement (Spearman ρ)", 0.799, 0.799, "strong"),
    ("Seed stability (τ after anchoring)", 0.695, 0.822, "mitigated"),
    ("Rule-conflict resolution", 0.000, 0.843, "mitigated"),
    ("Counterfactual existence (single-attr)", 0.000, 0.000, "structural"),
]
COL = {"strong": "#2f855a", "mitigated": "#d69e2e", "structural": "#a0aec0"}


def main():
    for name, (w, h) in {"single": (3.5, 3.4), "double": (7.0, 4.0)}.items():
        fig, ax = plt.subplots(figsize=(w, h))
        y = np.arange(len(ROWS))[::-1]
        for yi, (label, pre, post, status) in zip(y, ROWS):
            ax.barh(yi, post, height=0.55, color=COL[status], alpha=0.9, zorder=2)
            if status == "mitigated":
                ax.plot([pre, pre], [yi - 0.32, yi + 0.32], color="0.25", lw=1.4,
                        ls=(0, (2, 2)), zorder=3)
            lab = ("%.3f" % post) if abs(post - 0.8) < 0.006 else ("%.2f" % post)
            ax.text(max(post, pre) + 0.02, yi, lab, va="center",
                    fontsize=6.5 if w < 5 else 7.5, color="0.2")
        ax.set_yticks(y)
        ax.set_yticklabels([r[0] for r in ROWS], fontsize=6.3 if w < 5 else 7.6)
        ax.set_xlim(0, 1.12)
        ax.set_xlabel("Normalised evidence score (0–1)", fontsize=7.5)
        ax.axvline(0.8, color="0.55", lw=0.8, ls=":", zorder=1)
        ax.text(0.805, len(ROWS) - 0.55, "0.8", fontsize=6, color="0.45")
        ax.grid(axis="x", alpha=0.25, ls=":")
        ax.tick_params(labelsize=6.5)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        import matplotlib.patches as mp
        ax.legend(handles=[mp.Patch(color=COL["strong"], label="validated strength"),
                           mp.Patch(color=COL["mitigated"], label="limitation, mitigated (dashed = before)"),
                           mp.Patch(color=COL["structural"], label="structural, not a defect")],
                  fontsize=6.0 if w < 5 else 7.0, frameon=False, loc="lower right")
        fig.tight_layout()
        for ext in ("pdf", "png"):
            p = os.path.join(FIG, "fig5_interpretability_matrix_%s.%s" % (name, ext))
            fig.savefig(p, dpi=300, bbox_inches="tight")
            print("saved", p)
        plt.close(fig)


if __name__ == "__main__":
    main()
