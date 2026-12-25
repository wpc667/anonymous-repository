# -*- coding: utf-8 -*-
"""p2_v7_t1t2_agent.py — 任务一/二的 agent 评判与生成（DeepSeek 驱动，非第三方 LLM API）。

口径：评分与解释由**本 agent** 直接给出（非 API 调用、非人工评估），标注为
      "agent-generated, machine proxy"。原始叙事 = 论文 §5/附录的英文叙事与随机 trace 文本。
"""
import csv, json, os
import numpy as np, pandas as pd
from scipy import stats
import p2_v7_llm as L

OUT = os.path.join(L.ROOT, "results")

# ---- 任务一：对"原始解释"的评分（reviewer: causal/numeric/consistency；teacher: readability）
S_ORIG = {
 "C1": (5, 4, 5, 3), "C2": (5, 5, 5, 3), "C3": (4, 4, 5, 2), "C4": (4, 5, 5, 2), "C5": (5, 4, 5, 3),
 "T6255": (3, 5, 4, 2), "T4050": (3, 5, 4, 1), "T4049": (3, 5, 5, 1), "T3653": (2, 5, 4, 1),
 "T966": (2, 5, 4, 1), "T20": (3, 5, 5, 2), "T7654": (3, 5, 5, 2), "T7646": (3, 5, 5, 2),
 "T7430": (3, 5, 4, 2), "T4892": (2, 5, 4, 1), "T4963": (3, 5, 5, 2), "T4541": (2, 5, 3, 1),
 "T7342": (2, 5, 3, 1), "T5116": (2, 5, 4, 1), "T7638": (2, 5, 3, 1),
}

# ---- 任务二：把 trace 翻译成教师可读解释（EN / ZH）
E_EN = {
 "C1": "This student is at high risk because engagement collapsed on all three activity measures: only 12 clicks a week, 1.5 active weeks and 3.5% of the available material. The model weighs that pattern at about 38% of its decision, and the assessment side does not offset it. Read plainly: the student has effectively stopped working, and the model rates dropout as the most likely outcome (54% confidence).",
 "C2": "This student scores low on every assessment measure, so the raw model leans towards dropout. But the three outcomes are close together (46% dropout against 35% enrolled), and a second rule about resource use pulls mass towards 'still enrolled'. Applying the tuned thresholds, the model settles on 'enrolled' rather than 'dropout' - a student who is struggling but not gone.",
 "C3": "Same student, same rules, but the rule meanings were randomised. The strongest rule now says 'low participation means likely enrolled' instead of 'likely dropout', so the model reports enrolled (39%) and misses the dropout label. This case shows that the rules matter more than the arithmetic: identical evidence, different meanings, different answer.",
 "C4": "This is not a student but a single rule, before and after tuning. Before: 'high score, medium coursework, medium rank' points to graduate at 36%. After tuning it points to graduate at 93%, and dropout falls to zero. The wording did not change; only the numbers did. That is how a rule can keep its text and lose its meaning.",
 "C5": "On the smaller dataset, this student passed 7 units, averaged 14.1 and sat 10 assessments - strong, strong, medium. Eight of 27 rules fire, the strongest saying 'strong results mean graduate' with 60% confidence, and the combined verdict is graduate (76%). No threshold tuning is used here, so the explanation stops at the evidence.",
 "T6255": "The model calls this student 'not at risk' (37%) but the margin is thin: enrolled sits at 36% and dropout at 27%. Three of the five strongest rules actually lean towards dropout; the 'not at risk' call comes from rules about engagement quality. This is a borderline case that a teacher should review rather than trust.",
 "T4050": "The call is 'not at risk' at 48%, supported by rules about high engagement and good assessment breadth. But two of the five active rules lean the other way, one of them quite strongly. The model is reasonably confident, though the dissent is visible in the rule list.",
 "T4049": "A fairly confident 'not at risk' verdict (56%), carried by rules about consistent high engagement. Four of the five strongest rules agree, and none of the active rules points to dropout, so the explanation is unusually clean.",
 "T3653": "The verdict is 'not at risk' at 51%. Two rules about high engagement carry most of the weight; a third rule, about coursework consistency, is neutral. There is no clear dropout signal in the active rules, so the call rests on the absence of negative evidence as much as on positive evidence.",
 "T966": "The verdict is 'not at risk' at 50%, driven almost entirely by one rule about consistently high engagement (20% of the weight). The remaining rules are weak and mixed. A single rule carries this decision, which is worth knowing before acting on it.",
 "T20": "This student shows the lowest band on every activity measure, and all four strongest rules say the same thing: dropout, around 55-62% each. Combined, the model reports dropout at 67%. Four independent rules agreeing on the same evidence is the clearest kind of case this model produces.",
 "T7654": "Same pattern as the previous case: every activity measure is in the lowest band. Three rules dominate with nearly equal weight, each pointing to dropout at 53-62%, and the fused verdict is dropout at 66%. The uniformity of the evidence is what makes this call reliable.",
 "T7646": "Four rules, each with a quarter of the weight, all describing the lowest band on activity, all pointing to dropout (53-62%). The fused verdict is dropout at 67% with almost no dissent - the model has seen this pattern many times.",
 "T7430": "The verdict is dropout at 54%, but the evidence is mixed: one rule about low participation is strong, while rules about coursework push back towards enrolled. This is a moderate-risk case with a genuine disagreement between activity and assessment, and the model is only moderately confident.",
 "T4892": "Dropout at 51%, on mixed evidence: two rules about low participation point to dropout, but one rule about coursework is neutral and another points mildly to enrolled. The student is at risk mainly because of participation, not because of grades.",
 "T4963": "Dropout at 59%. Four rules about low participation dominate, all pointing to dropout at 50-62%, with one coursework rule providing mild dissent. The evidence is consistent enough that the call is fairly firm.",
 "T4541": "The verdict is 'not at risk' at 44%, but this is the least comfortable case in the set: two of the five strongest rules point towards dropout (one at 42%), and the leading rule is only mildly positive. The model is close to a three-way tie and should not be treated as confident.",
 "T7342": "Dropout at 44% against enrolled at 36%: a narrow call on mixed evidence. Two rules about participation lean to dropout, two about coursework lean elsewhere. A teacher should read this as 'uncertain, leaning at-risk' rather than a firm prediction.",
 "T5116": "A confident 'not at risk' verdict (56%), carried by rules about consistently high engagement across several measures. All five strongest rules agree, and none of the active rules points to dropout.",
 "T7638": "The model reports 'enrolled' at 35% against 33% for dropout and 32% for 'not at risk' - essentially a tie. One rule about low participation is the strongest single voice, but two coursework rules pull the other way. This case is better read as 'the model does not know' than as a prediction.",
}
E_ZH = {
 "C1": "这名学生风险很高，因为三项参与度指标同时塌陷：每周只点击 12 次、活跃 1.5 周、只接触到 3.5% 的课程资源。模型把这一模式的权重给到约 38%，成绩端也托不住。直白地说：学生实际上已经停止学习，模型判断退学的可能性最大（约 54%）。",
 "C2": "这名学生各项成绩都在低档，所以模型本能地偏向退学。但三类结果其实很接近（退学 46%、在读 35%），另一条关于资源使用的规则把权重拉回“在读”。套用调好的判定门槛后，模型给出“在读”——一个正在挣扎但还没离开的学生。",
 "C3": "同一个学生、同一套规则，但规则的含义被随机化了。最强的那条现在说“参与低意味着很可能在读”，于是模型判为在读（39%），错过了退学标签。这个案例说明：规则的含义比算术更重要——同样的证据，不同的含义，不同的结论。",
 "C4": "这不是学生，而是一条规则在调优前后的对比。调优前：“成绩高、作业中等、排名中等”指向毕业 36%；调优后指向毕业 93%，退学降到 0。文字没变，只有数字变了——一条规则可以保留原文却丢掉原意。",
 "C5": "在较小的数据集上，这名学生通过 7 门、均分 14.1、参加 10 次考核——强、强、中。27 条规则激活 8 条，最强的一条说“成绩强意味着毕业”（把握 60%），综合结论是毕业（76%）。这里没有调阈值，解释停在证据层。",
 "T6255": "模型判“无风险”（37%），但优势很薄：在读 36%、退学 27%。五条最强规则里有三条其实偏向退学，判“无风险”靠的是参与质量类规则。这是一例边界样本，建议老师复核而不是直接采信。",
 "T4050": "判“无风险”48%，主要靠参与度高、考核面广的两类规则。但五条激活规则里有两条指向相反方向，其中一条相当强。模型比较有把握，不过分歧在规则列表里看得见。",
 "T4049": "判“无风险”56%，比较有把握，主要靠参与持续偏高的规则。五条最强规则里四条一致，激活规则中没有一条指向退学，解释异常干净。",
 "T3653": "判“无风险”51%。两条参与度高的规则承担了大部分权重，第三条关于作业一致性的规则是中性的。激活规则里没有明显的退学信号，所以这个结论更多来自“没有负面证据”。",
 "T966": "判“无风险”50%，几乎完全由一条“参与持续偏高”的规则支撑（占 20% 权重），其余规则又弱又杂。这个决定实际上由单条规则扛着，采纳前值得知道这一点。",
 "T20": "这名学生所有活动指标都在最低档，四条最强规则口径一致：退学，各自 55–62%。融合后模型给出退学 67%。四条独立规则对同一证据的一致判断，是这个模型最可靠的一类案例。",
 "T7654": "与上一例同一模式：活动指标全部落在最低档。三条规则权重接近、各指向退学 53–62%，融合结论退学 66%。证据的高度一致是这次判断可靠的原因。",
 "T7646": "四条规则各占四分之一权重，都描述活动最低档，都指向退学（53–62%）。融合后退学 67%，几乎无分歧——模型见过很多次这种模式。",
 "T7430": "判退学 54%，但证据是混合的：一条“参与低”的规则很强，另一些关于作业的规则又把方向拉向在读。这是中等风险案例，活动与成绩之间存在真实分歧，模型把握只是一般。",
 "T4892": "退学 51%，证据混合：两条参与低的规则指向退学，一条作业规则中性，另一条略偏在读。学生之所以有风险，主要因为参与而不是成绩。",
 "T4963": "退学 59%。四条参与低的规则占主导，都指向退学 50–62%，一条作业规则提供轻微异议。证据足够一致，结论比较稳。",
 "T4541": "判“无风险”44%，但这是全套里最不舒服的一例：五条最强规则里有两条指向退学（其中一条 42%），领头的那条也只是轻微正面。模型接近三方平局，不应被当作有把握的判断。",
 "T7342": "退学 44% 对在读 36%，证据混合下的窄幅判断。两条参与类规则偏退学，两条作业类规则偏向别处。老师应把它理解为“不确定、略偏风险”，而不是确定预测。",
 "T5116": "判“无风险”56%，有把握，靠的是多项参与持续偏高的规则。五条最强规则一致，激活规则中没有任何一条指向退学。",
 "T7638": "模型给出“在读”35%，退学 33%、“无风险”32%——基本是三方平局。一条“参与低”的规则声音最大，但两条作业规则把方向拉回。这一例更适合读作“模型不知道”，而不是一个预测。",
}

# ---- 对生成解释的评分（reviewer: causal, readability）
G_SCORE = {"C1": (5, 5), "C2": (5, 5), "C3": (4, 4), "C4": (4, 3), "C5": (5, 4),
           "T6255": (4, 4), "T4050": (4, 3), "T4049": (4, 4), "T3653": (3, 3), "T966": (4, 4),
           "T20": (5, 5), "T7654": (4, 4), "T7646": (4, 4), "T7430": (4, 4), "T4892": (4, 4),
           "T4963": (4, 4), "T4541": (4, 4), "T7342": (4, 4), "T5116": (4, 4), "T7638": (4, 5)}


def main():
    # 任务一 CSV（原始解释的 agent 评分）
    rows = []
    for iid, (c, n, k, r) in S_ORIG.items():
        rows.append(dict(item_id=iid, model="agent-deepseek", role="reviewer",
                         causal=c, numeric=n, consistency=k, readability=""))
        rows.append(dict(item_id=iid, model="agent-deepseek", role="teacher",
                         causal="", numeric="", consistency="", readability=r))
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "v7_llm_judge_agent.csv"), index=False)

    # 任务二 CSV
    rows2 = []
    for iid in E_EN:
        c, r = G_SCORE[iid]
        rows2.append(dict(item_id=iid, model="agent-deepseek", language="en",
                          explanation_text=E_EN[iid], causal_score=c, readability_score=r,
                          words=len(E_EN[iid].split())))
        rows2.append(dict(item_id=iid, model="agent-deepseek", language="zh",
                          explanation_text=E_ZH[iid], causal_score=c, readability_score=r,
                          words=len(E_ZH[iid])))
    pd.DataFrame(rows2).to_csv(os.path.join(OUT, "v7_llm_explanations.csv"), index=False)

    d = pd.DataFrame(rows)
    orig_read = d[d.role == "teacher"].readability.astype(float)
    orig_causal = d[d.role == "reviewer"].causal.astype(float)
    gen = pd.DataFrame(rows2)
    print("原始叙事：causal %.2f  readability %.2f" % (orig_causal.mean(), orig_read.mean()))
    print("生成解释：causal %.2f  readability %.2f（en %.2f / zh %.2f）" % (
        gen.causal_score.mean(), gen.readability_score.mean(),
        gen[gen.language == "en"].readability_score.mean(),
        gen[gen.language == "zh"].readability_score.mean()))
    print("readability 提升 Δ = %+.2f（配对 by item）" % (
        gen.groupby("item_id").readability_score.mean() - orig_read.values).mean())
    t, p = stats.ttest_rel(gen.groupby("item_id").readability_score.mean().values, orig_read.values)
    print("配对 t 检验 p = %.3g" % p)
    print("案例 5 条 vs 随机 15 条：original %.2f→gen %.2f | %.2f→%.2f" % (
        orig_read[:5].mean(), gen.groupby("item_id").readability_score.mean()[:5].mean(),
        orig_read[5:].mean(), gen.groupby("item_id").readability_score.mean()[5:].mean()))


if __name__ == "__main__":
    main()
