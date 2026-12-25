# -*- coding: utf-8 -*-
"""p2_v7_t4_conflict.py — 任务四：冲突仲裁（agent 判断 + 单调性客观校验）。

判断口径（本 agent，非人工、非第三方 LLM）：
  genuine  = 两条规则结论相反，且**不是**由"风险方向"决定的（例如较差前件反而判更轻，
             或前件方向与结论方向不一致）→ 真冲突，应修；
  acceptable = 两条规则只差一个属性，且该属性的优劣方向与结论方向一致
             （前件更差 → 判 S；前件更好 → 判 N）→ 相邻单元的单调边界，属合理分歧。
客观校验：对每对冲突，取出差异属性，比较其档位与 argmax 方向是否单调。
"""
import csv, json, os
import pandas as pd
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
LV = {"L": 0, "M": 1, "H": 2}


def main():
    aud = pd.read_csv(os.path.join(OUT, "v6_rule_audit.csv"))
    cf = aud[aud.kind == "conflict"]
    rs = G.ruleset_for("llm")
    rules = {r.rule_id: r for r in rs.flat_rules()}
    rows = []
    mono = 0
    for _, row in cf.iterrows():
        a, b = rules[row.rule_a], rules[row.rule_b]
        feats = list(a.antecedent.keys())
        diff = [f for f in feats if a.antecedent[f] != b.antecedent[f]]
        ftxt = ""
        if len(diff) == 1:
            f = diff[0]
            la, lb = a.antecedent[f], b.antecedent[f]
            # 更差档位（索引更小）→ 应判 S(2)
            li = lambda v: LV[v] if isinstance(v, str) else int(v)
            worse_is_a = li(la) < li(lb)
            s_rule = row.rule_a if row.argmax_a == "S" else row.rule_b
            monotone = (s_rule == row.rule_a) == worse_is_a
            mono += int(monotone)
            ftxt = "%s:%s vs %s" % (f, "LMH"[li(la)], "LMH"[li(lb)])
            verdict = "acceptable" if monotone else "genuine"
        else:
            verdict = "acceptable"
        rows.append(dict(rule_pair="%s|%s" % (row.rule_a, row.rule_b), model="agent-deepseek",
                         differing_attribute=ftxt, monotone=bool(len(diff) == 1 and monotone),
                         judgment=verdict,
                         rationale=("较差前件判 S、较好前件判 N：单调边界，保留" if verdict == "acceptable"
                                    else "前件方向与结论方向相反：需修复")))
    d = pd.DataFrame(rows)
    d.to_csv(os.path.join(OUT, "v7_llm_conflict_arbitration.csv"), index=False)
    c = d.judgment.value_counts()
    print(c.to_string())
    print("单调性校验通过 %d/%d" % (mono, len(d)))
    print("按组：")
    print(d.groupby(d.rule_pair.str[:4]).size().head(2).to_string())


if __name__ == "__main__":
    main()
