# -*- coding: utf-8 -*-
"""p2_v10_analysis.py — 第三方供应商评分者（mimo，小米 MiMo）与前四位的相关性。

预注册判读（任务书）：
  全量 ρ>0.7 且 类内(仅生成集) ρ>0.5 → cross-provider validation succeeds
  全量 ρ>0.7 但 类内 ρ≤0.5            → direction confirmed, within-class ordering noisy
  全量 ρ≤0.7                          → does not replicate
"""
import glob, json, os, re
import pandas as pd
from scipy import stats

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
OUT = os.path.join(ROOT, "results")
TAGRE = re.compile(r"^(.*?)_(original|agent_generated)(?:_(en|zh))?$")


def load_agent():
    j = pd.read_csv(os.path.join(OUT, "v7_llm_judge_agent.csv"))
    e = pd.read_csv(os.path.join(OUT, "v7_llm_explanations.csv"))
    tea = j[j.role == "teacher"].set_index("item_id")
    rows = [dict(item_id=i, source="original", language="en", agent=float(tea.loc[i, "readability"]))
            for i in tea.index]
    rows += [dict(item_id=r.item_id, source="agent_generated", language=r.language,
                  agent=float(r.readability_score)) for _, r in e.iterrows()]
    return pd.DataFrame(rows)


def load_cells(raw_dir, key, pattern="*readability*.json"):
    rows = []
    for p in glob.glob(os.path.join(OUT, raw_dir, pattern)):
        d = json.load(open(p))
        m = TAGRE.match(d.get("tag", ""))
        if not m:
            continue
        v = d.get("median", d.get("readability_score"))
        if v is None:
            continue
        rows.append(dict(item_id=m.group(1), source=m.group(2), language=m.group(3) or "en",
                         **{key: float(v)}))
    return pd.DataFrame(rows)


def main():
    df = load_agent()
    for raw_dir, key in (("v8_selfeval_raw3", None),):
        for model in ("agnes-3.0-flash", "agnes-2.5-flash"):
            rows = []
            for p in glob.glob(os.path.join(OUT, raw_dir, "*readability*.json")):
                d = json.load(open(p))
                if d.get("model") != model or d.get("median") is None:
                    continue
                m = TAGRE.match(d["tag"])
                rows.append(dict(item_id=m.group(1), source=m.group(2),
                                 language=m.group(3) or "en", **{model: float(d["median"])}))
            df = df.merge(pd.DataFrame(rows), on=["item_id", "source", "language"], how="left")
    df = df.merge(load_cells("v9_deepseek_raw", "deepseek-chat", "*.json"),
                  on=["item_id", "source", "language"], how="left")
    df = df.merge(load_cells("v10_thirdparty_raw", "mimo-v2.6-flash", "*.json"),
                  on=["item_id", "source", "language"], how="left")
    df.to_csv(os.path.join(OUT, "v10_selfeval_matrix.csv"), index=False)
    print("配对样本 %d：" % len(df)); print(df.groupby(["source", "language"]).size().to_string())

    M = "mimo-v2.6-flash"
    pairs = [("agent", M, "agent_vs_mimo"), (M, "deepseek-chat", "mimo_vs_deepseek"),
             (M, "agnes-3.0-flash", "mimo_vs_agnes-3.0"), (M, "agnes-2.5-flash", "mimo_vs_agnes-2.5")]
    rows = []
    for a, b, name in pairs:
        if a not in df or b not in df:
            continue
        for scope, sub in (("all", df), ("generated", df[df.source == "agent_generated"])):
            s = sub[[a, b]].dropna()
            if len(s) < 5 or s[a].nunique() < 2 or s[b].nunique() < 2:
                rows.append(dict(comparison=name, scope=scope, rho=float("nan"),
                                 p=float("nan"), n=len(s))); continue
            rho, p = stats.spearmanr(s[a], s[b])
            rows.append(dict(comparison=name, scope=scope, rho=round(float(rho), 4),
                             p=float(p), n=len(s)))
    d = pd.DataFrame(rows)
    full = d[(d.comparison == "agent_vs_mimo") & (d.scope == "all")].rho.iloc[0]
    within = d[(d.comparison == "agent_vs_mimo") & (d.scope == "generated")].rho.iloc[0]
    verdict = ("cross-provider validation succeeds" if (full > 0.7 and within > 0.5)
               else ("direction confirmed, within-class ordering noisy" if full > 0.7
                     else "cross-provider validation does not replicate"))
    d["verdict"] = ""
    d.loc[d.comparison == "agent_vs_mimo", "verdict"] = verdict
    d.to_csv(os.path.join(OUT, "v10_selfeval_thirdparty_summary.csv"), index=False)
    print("\n" + d.to_string(index=False))
    print("\n>>> 判读：%s（全量 ρ=%.3f，类内 ρ=%.3f）" % (verdict, full, within))
    print("\n各类均值（含 mimo）：")
    print(df.groupby(["source", "language"])[["agent", "agnes-3.0-flash", "agnes-2.5-flash",
                                              "deepseek-chat", M]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
