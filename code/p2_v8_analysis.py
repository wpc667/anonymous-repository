# -*- coding: utf-8 -*-
"""p2_v8_analysis.py — 方案 A 的相关性与预注册判读。

三个评分来源（同一 rubric、同一 60 条文本）：
  agent  : §6.5 的 agent 评分（原始叙事 20 + 生成解释 40）
  agnes  : agnes-3.0-flash，每格 2 次取中位
  mimo   : mimo-v2.6-flash，每格 2 次取中位
预注册判读（不事后调整）：ρ>0.7 保留 / 0.5<ρ≤0.7 只报方向 / ρ≤0.5 撤回。
主判据为 **readability**（这正是论文的核心断言）；causal 作次要报告。
"""
import glob
import json
import os
import re

import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
RAW = os.path.join(OUT, "v8_selfeval_raw3")


TAGRE = re.compile(r"^(.*?)_(original|agent_generated)(?:_(en|zh))?$")


def load_external():
    rows = []
    for p in glob.glob(os.path.join(RAW, "*.json")):
        d = json.load(open(p))
        m = TAGRE.match(d["tag"])
        if not m:
            continue
        item, src, lang = m.group(1), m.group(2), m.group(3) or "en"
        rows.append(dict(item_id=item, source=src, language=lang, dim=d["dim"],
                         model=d["model"], value=d["median"], spread=d["spread"],
                         n_ratings=len(d["values"])))
    return pd.DataFrame(rows)


def load_agent():
    j = pd.read_csv(os.path.join(OUT, "v7_llm_judge_agent.csv"))
    e = pd.read_csv(os.path.join(OUT, "v7_llm_explanations.csv"))
    rev = j[j.role == "reviewer"].set_index("item_id")
    tea = j[j.role == "teacher"].set_index("item_id")
    rows = []
    for iid in rev.index:
        rows.append(dict(item_id=iid, source="original", language="en",
                         causal=float(rev.loc[iid, "causal"]),
                         readability=float(tea.loc[iid, "readability"])))
    for _, r in e.iterrows():
        rows.append(dict(item_id=r.item_id, source="agent_generated", language=r.language,
                         causal=float(r.causal_score), readability=float(r.readability_score)))
    return pd.DataFrame(rows)


def main():
    ext = load_external()
    agent = load_agent()
    print("外部评分格子 %d（应有 %d）" % (len(ext), 60 * 2 * 2))
    print(ext.groupby(["model", "dim"]).size().to_string())
    print("按来源×语种：")
    print(ext.groupby(["source", "language"]).size().to_string())

    # 评分者内一致性（重复 2 次）
    sp = ext.groupby(["model", "dim"]).spread.agg(["mean", "count",
                                                   lambda s: float((s == 0).mean())])
    sp.columns = ["mean_spread", "n", "exact_repeat_rate"]
    print("\n重复一致性：")
    print(sp.round(3).to_string())

    wide = ext.pivot_table(index=["item_id", "source", "language"], columns=["model", "dim"], values="value")
    wide.columns = ["%s_%s" % c for c in wide.columns]
    wide = wide.reset_index().merge(
        agent, on=["item_id", "source", "language"], how="left", suffixes=("", "_agent"))
    wide.to_csv(os.path.join(OUT, "v8_selfeval_matrix.csv"), index=False)

    rows = []
    MODELS = [m for m in ("agnes-3.0-flash", "agnes-2.5-flash")
              if any(m in str(c) for c in wide.columns)]
    for dim, col in (("readability", "readability"), ("causal", "causal")):
        for m in MODELS:
            k = "%s_%s" % (m, dim)
            if k not in wide:
                continue
            sub = wide[[col, k]].dropna()
            if len(sub) < 5 or sub[k].nunique() < 2 or sub[col].nunique() < 2:
                rows.append(dict(dimension=dim, pair="agent_vs_%s" % m,
                                 rho=float("nan"), p=float("nan"), n=len(sub),
                                 note="方差不足，相关不可定义"))
                continue
            rho, p = stats.spearmanr(sub[col], sub[k])
            rows.append(dict(dimension=dim, pair="agent_vs_%s" % m,
                             rho=float(rho), p=float(p), n=len(sub), note=""))
        if len(MODELS) < 2:
            continue
        ka, kb = "%s_%s" % (MODELS[0], dim), "%s_%s" % (MODELS[1], dim)
        if ka in wide and kb in wide:
            sub = wide[[ka, kb]].dropna()
            if len(sub) >= 5 and sub[ka].nunique() > 1 and sub[kb].nunique() > 1:
                rho, p = stats.spearmanr(sub[ka], sub[kb])
                rows.append(dict(dimension=dim, pair="%s_vs_%s" % (MODELS[0], MODELS[1]), rho=float(rho),
                                 p=float(p), n=len(sub), note="外部模型间一致性（可靠性上界）"))
            else:
                rows.append(dict(dimension=dim, pair="%s_vs_%s" % (MODELS[0], MODELS[1]), rho=float("nan"),
                                 p=float("nan"), n=len(sub), note="方差不足"))

    d = pd.DataFrame(rows)
    # 预注册判读（只看 readability 的 agent-vs-external）
    prim = d[(d.dimension == "readability") & d.pair.str.startswith("agent_vs_")].dropna(subset=["rho"])
    if len(prim) == 0:
        verdict = "undefined"
    else:
        lo = prim.rho.min()
        verdict = "retain" if lo > 0.7 else ("direction_only" if lo > 0.5 else "withdraw")
    d["pre_registered_verdict"] = ""
    d.loc[d.dimension == "readability", "pre_registered_verdict"] = verdict

    d.to_csv(os.path.join(OUT, "v8_selfeval_summary.csv"), index=False)
    dd = d.copy()
    dd["rho"] = dd.rho.map(lambda x: "%.3f" % x if pd.notna(x) else "n/a")
    dd["p"] = dd.p.map(lambda x: "%.2e" % x if pd.notna(x) else "n/a")
    print("\n" + dd.to_string(index=False))
    print("\n>>> 预注册判读（readability，取两外部模型 ρ 的较小值）：%s" % verdict)

    # 分数水平对照
    print("\n分数水平（中位数/均值）：")
    for src in ("original", "agent_generated"):
        s = wide[wide.source == src]
        vals = [round(s["%s_readability" % m].mean(), 2) if "%s_readability" % m in s else "n/a"
                for m in MODELS]
        print("  %-16s n=%3d | agent %.2f | %s" % (src, len(s), s.readability.mean(), vals))


if __name__ == "__main__":
    main()
