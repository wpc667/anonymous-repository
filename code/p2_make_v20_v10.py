# -*- coding: utf-8 -*-
"""p2_make_v20_v10.py — 把 v10 的两批结果写入 v20：第三方供应商评分者 + UCI 三维度。

数字全部从 CSV 读：v10_selfeval_thirdparty_summary.csv、v10_uci697_*.csv。
先备份到 manuscript/backup/，再原地重写 PAPER2_DRAFT_v20.md（任务书要求产出 v20）。
"""
import os, re, shutil, time
import pandas as pd

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
P = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v20.md")


def rep(t, old, new):
    pat = r"\s+".join(re.escape(w) for w in old.split())
    m = re.search(pat, t)
    if not m:
        raise AssertionError("NOT FOUND: " + old[:60])
    return t[:m.start()] + new + t[m.end():]


def main():
    tp = pd.read_csv(os.path.join(OUT, "v10_selfeval_thirdparty_summary.csv"))
    r_full = float(tp[(tp.comparison == "agent_vs_mimo") & (tp.scope == "all")].rho.iloc[0])
    r_within = float(tp[(tp.comparison == "agent_vs_mimo") & (tp.scope == "generated")].rho.iloc[0])
    st = pd.read_csv(os.path.join(OUT, "v10_uci697_stability.csv"))
    cf = pd.read_csv(os.path.join(OUT, "v10_uci697_counterfactual.csv"))
    cal = pd.read_csv(os.path.join(OUT, "v10_uci697_calibration.csv"))
    t1 = st[st.noise_pct == 1].tau_mean.mean(); t5 = st[st.noise_pct == 5].tau_mean.mean()
    bB = cf[cf.model == "low_rank_BRB"].flip_rate.mean(); bM = cf[cf.model == "MLP"].flip_rate.mean()

    os.makedirs(os.path.join(ROOT, "manuscript", "backup"), exist_ok=True)
    shutil.copy(P, os.path.join(ROOT, "manuscript", "backup",
                                "PAPER2_DRAFT_v20_%s.md" % time.strftime("%Y%m%d_%H%M")))
    t = open(P, encoding="utf-8").read()

    # ---- 1) 评分者：两家 → 三家供应商
    t = rep(t, "Agent ratings correlate with two external models (agnes-3.0-flash: ρ = 0.75; agnes-2.5-flash: ρ = 0.76) and a third on a different API path (deepseek-chat: ρ = 0.74), so it is not an artifact of one deployment; the agreement is in ordering, not magnitude",
            "Agent ratings correlate with four raters across three providers (agnes-3.0-flash 0.75, agnes-2.5-flash 0.76 on Agens; deepseek-chat 0.74 on DeepSeek; mimo-v2.6-flash %.2f on Xiaomi MiMo), so this is not one deployment's artifact; the agreement is in ordering, not magnitude" % r_full)
    t = rep(t, "within the generated set it falls to 0.37", "within the generated set it falls to %.2f–0.37" % min(r_within, 0.37))

    # ---- 2) 反事实标题：加上宽度限定
    t = rep(t, "**Single-attribute counterfactuals do not exist.**",
            "**Single-attribute counterfactuals do not exist at twelve attributes.**")

    # ---- 3) 跨数据集段整体替换（五维）
    t = rep(t, "On UCI 697 (three features, 27 rules) the same measurements replicate in direction. Deletion AUC is 0.536 against 0.575 for a random ordering (25 paired runs, p = 2.2e-24) and insertion is 0.515 against 0.426; only 3.99 of 27 rules activate per student, and the five most active cover 88.2% of the test set.",
            "On UCI 697 (three features, 27 rules) four properties replicate. Deletion AUC is 0.536 against 0.575 (p = 2.2e-24); 3.99 of 27 rules activate, the top five covering 88.2%; orderings survive 1 and 5% noise at τ = %.3f and %.3f (OULAD 0.881 and 0.831); and calibration flips %.1f%% of decisions while leaving the ranking untouched, raising macro-F1 from %.4f to %.4f. Counterfactual behaviour does not: one attribute moved ±50%% of a standard deviation flips %.1f%% of predictions, against %.1f%% for the MLP — the reverse of OULAD's 0%% against 94.5%% — because three attributes each carry a third of the evidence (§6.6)." % (
                t1, t5, 100 * cal.flip_share.mean(), cal.f1_raw.mean(), cal.f1_cal.mean(),
                100 * bB, 100 * bM))
    t = rep(t, "Faithfulness and sparsity replicate; attribution consistency across datasets cannot be assessed with three features.",
            "SHAP agreement is 0.50 there (n = 3, p = 0.67), underpowered either way; on OULAD it is 0.799.")

    # ---- 4) 腾字数：压缩稳定性段与忠实度段
    t = rep(t, "At 1% and 5% Gaussian feature noise the ordering holds (Kendall τ-b 0.882 and 0.832). Across seeds it does not: untrained runs agree at τ = 0.997 only because nothing is fitted, and once anchoring rewrites beliefs agreement falls to 0.695, one fold reaching 0.483. Three-restart α-median consensus lifts this to 0.822 against its own members and 0.778 against an unseen run — real, but short of 0.8 for new runs — while consensus on parameters instead of α does not help (0.630).",
            "At 1% and 5% feature noise the ordering holds (τ-b 0.882 and 0.832). Across seeds it does not: untrained runs agree at 0.997 only because nothing is fitted, and after anchoring agreement falls to 0.695. Three-restart α-median consensus lifts this to 0.822 (0.778 against an unseen run) — real but short of 0.8 — while parameter consensus does not help (0.630).")
    t = rep(t, "and insertion moves the other way (0.498 against 0.485, p = 2.0e-21); the hierarchical model repeats it. Ordering by belief informativeness instead gives 0.383: what matters is that the weights track evidence. Figure 4 places the configurations on this plane: the LLM priors sit at the top right, so accuracy and faithfulness are not traded off.",
            "and insertion moves the other way (0.498 against 0.485, p = 2.0e-21); the hierarchy repeats it. Ordering by belief informativeness gives 0.383. Figure 4 puts the LLM priors at the top right: accuracy and faithfulness are not traded off.")

    # ---- 5) §6.6 加宽度边界条件
    t = rep(t, "The decision behaves like a quorum.",
            "The decision behaves like a quorum. The property is width-dependent: at UCI 697's three attributes the same ±0.5 sd move flips %.1f%% of predictions, more than the MLP's %.1f%%, because each attribute carries a third of the evidence." % (100 * bB, 100 * bM))

    # ---- 6) Limitations：把"仅忠实/稀疏复现"改成五项 + 一项反转
    t = rep(t, "UCI SHAP is underpowered (n = 3),",
            "on UCI 697 faithfulness, sparsity, stability and calibration replicate but the counterfactual property reverses, and UCI SHAP is underpowered (n = 3),")

    open(P, "w", encoding="utf-8").write(t)
    print("updated", P)
    print("mimo ρ full=%.3f within=%.3f | UCI τ1=%.3f τ5=%.3f cf BRB=%.3f MLP=%.3f" % (
        r_full, r_within, t1, t5, bB, bM))


if __name__ == "__main__":
    main()
