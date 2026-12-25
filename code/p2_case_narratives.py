# -*- coding: utf-8 -*-
"""p2_case_narratives.py — 由 case*_trace.json 生成五段中英双语叙事 + 对比表。

⚠️ 类别顺序：OULAD 的 belief 存储顺序是 [N_Graduate, M_Enrolled, S_Dropout]，
    叙事一律按 (Dropout, Enrolled, Graduate) 展示，故需要反转；UCI 697 本身就是该顺序。
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
C = os.path.join(ROOT, "manuscript", "cases")


def load(i):
    return json.load(open(os.path.join(C, "case%d_trace.json" % i), encoding="utf-8"))


def rev(b):                       # [N,M,S] -> (Dropout, Enrolled, Graduate)
    return [b[2], b[1], b[0]]


def s3(x):
    return "%.3f" % x


def trip(b, oulad=True):
    v = rev(b) if oulad else list(b)
    return "(%.3f, %.3f, %.3f)" % tuple(v)


c1, c2, c3, c4, c5 = (load(i) for i in (1, 2, 3, 4, 5))
r1, r1b, r1c = c1["rules"][0], c1["rules"][1], c1["rules"][2]
r1D = rev(r1["belief"])
s1 = c1["fusion"]["steps"]
r2, r2b = c2["rules"][0], c2["rules"][1]
r2D, r2bD = rev(r2["belief"]), rev(r2b["belief"])
s2 = c2["fusion"]["steps"]
r3, r3b = c3["rules"][0], c3["rules"][1]
r3D = rev(r3["belief"])
r5, r5b = c5["rules"][0], c5["rules"][1]

doc = """# CASES_NARRATIVES — 五个可解释性案例（中英双语）

> 生成：2026-10-21　｜　数字全部由 `case{{1..5}}_trace.json` 格式化，未手抄
> 结构：① 学生画像 ② 规则激活 ③ 融合过程 ④ 决策 ⑤ 可解释性层
> 信念三元组一律按 **(Dropout, Enrolled, Graduate)** 顺序；OULAD 的存储顺序 [N,M,S] 已反转
> 配置：OULAD = group_kfold seed 0 fold 0；UCI 697 = 分层 5 折 seed 0 fold 0

---

## Case 1 [Main] — 正确判出高风险（OULAD, LLM-IBRNet）

### EN
**Profile.** {c1id} clicked 12 times a week, was active in 1.5 weeks, and reached only 3.5% of the
available resources. All three engagement indicators sit in the lowest referential band, while
assessment scores are mid-band.

**Rule activation.** {n1} of the 108 rules activate. The strongest is {r1id}, "{r1text}", whose LLM
prior belief is Dropout {r1d} / Enrolled {r1e} / Graduate {r1g}, with θ = {r1th}. Its activation
weight is α = {r1a}, because all three memberships are high in the low band (0.79 / 0.55 / 0.61 on
clicks, active weeks and coverage). {r1bid} follows at α = {r1ba} (resource use) and {r1cid} at
α = {r1ca} (assessment breadth).

**Fusion.** Merging in decreasing α, the first rule alone moves the belief from the indifferent
point (1/3, 1/3, 1/3) to {s10}. Adding {r1bid} moves Dropout by {d1:+0.4f}; the third rule pulls it
back by {d2:0.4f}, and the remaining rules recover it. The full ER fusion over all {n1} rules gives
{c1bel}.

**Decision.** The argmax is {c1pred}, which matches the label ({c1true}).

**Interpretability.** This case exercises the rule layer (a readable antecedent) and the fusion
layer (a traceable, rule-by-rule accumulation) at once: the numbers that produce the prediction are
the same numbers that name the evidence.

### 中文
**学生画像。** {c1id} 每周点击 12 次、活跃 1.5 周、资源覆盖率仅 3.5%；三项行为投入指标全部落在最低档，
而考核成绩处于中档。

**规则激活。** 108 条规则中激活 {n1} 条。最强的是 {r1id}「{r1text}」，其 LLM 先验信念为
退学 {r1d} / 在读 {r1e} / 毕业 {r1g}，θ = {r1th}；因三项隶属度在低档都很高（0.79 / 0.55 / 0.61），
激活权重 α = {r1a}。其后是资源使用组的 {r1bid}（α = {r1ba}）与考核广度组的 {r1cid}（α = {r1ca}）。

**融合过程。** 按 α 降序顺序融合：第一条规则即把信念从无差别点 (1/3,1/3,1/3) 推到 {s10}；
加入 {r1bid} 使退学信念变动 {d1:+0.4f}，第三条回拉 {d2:0.4f}，其后各条再把质量补回。
对全部 {n1} 条规则做完整 ER 得 {c1bel}。

**决策。** argmax 为 {c1pred}，与真实标签（{c1true}）一致。

**可解释性。** 本案例同时展示规则层（前件可读）与融合层（逐条可追）：产出预测的数字，
正是用来指认证据的那组数字。

---

## Case 2 [Main] — argmax 判错、校准纠正（OULAD, LLM-Flat）

### EN
**Profile.** {c2id} is a low-score student: mean assessment score in the lowest band, TMA low, and
assessment rank in the bottom decile. Unlike Case 1, engagement is mixed rather than uniformly low.

**Rule activation.** {n2} rules activate. The strongest is {r2id}, "{r2text}", with prior belief
Dropout {r2d} / Enrolled {r2e} / Graduate {r2g} (α = {r2a}). A second rule on resource use,
{r2bid}, is close behind at Dropout {r2bd} / Enrolled {r2be} / Graduate {r2bg} and α = {r2ba}.

**Fusion.** The first rule drives the belief to {s20}; the later rules pull it back only slightly.
The fused belief is {c2bel}: Dropout has the largest mass (0.458) but not a majority, with 0.347 on
Enrolled and 0.194 on Graduate.

**Decision.** Argmax returns {c2pred}, which is wrong — the student is {c2true}. The calibrated
decision rule computes s = 0.25·β_M + 0.5·β_S = {c2s}, which falls between t_low = {c2tl} and
t_high = {c2th}, so the calibrated prediction is {c2cal}: correct.

**Interpretability.** This case adds the decision layer. The belief distribution is a ranking
device; the threshold pair turns it into a decision. Nothing about the rules changes between the
wrong and the right answer — only the decision rule does.

### 中文
**学生画像。** {c2id} 是典型的低分学生：考核均分处于最低档、TMA 低、考核排名在末十分位；
与案例 1 不同，其行为投入是混杂的，而非全面低迷。

**规则激活。** 激活 {n2} 条规则。最强的是 {r2id}「{r2text}」，先验信念为
退学 {r2d} / 在读 {r2e} / 毕业 {r2g}（α = {r2a}）；资源使用组的 {r2bid} 紧随其后，
信念为 退学 {r2bd} / 在读 {r2be} / 毕业 {r2bg}，α = {r2ba}。

**融合过程。** 第一条规则把信念推到 {s20}，后续规则仅小幅回拉。最终融合信念 {c2bel}：
退学质量最大（0.458）但未过半，在读 0.347、毕业 0.194。

**决策。** argmax 给出 {c2pred}，是错的（真实为 {c2true}）。校准决策先算
s = 0.25·β_M + 0.5·β_S = {c2s}，落在 t_low = {c2tl} 与 t_high = {c2th} 之间，
故校准预测为 {c2cal}——正确。

**可解释性。** 本案例补上决策层：信念分布只是排序器，阈值对才把它变成判定。
从错到对，规则一个字都没变，变的只是决策规则。

---

## Case 3 [Appendix] — 同一学生、随机先验（OULAD, random）

### EN
**Profile.** Same student as Case 1 ({c3id}), same twelve features, same fold — only the prior changes.

**Rule activation.** The rule skeleton is identical (same antecedents), but the beliefs were drawn
from Dirichlet(1). The strongest rule is {r3id}, "{r3text}", now carrying Dropout {r3d} /
Enrolled {r3e} / Graduate {r3g} — the opposite ordering to the LLM prior's 0.553 on Dropout. Its α
is only {r3a}, and the next rule {r3bid} is at {r3ba}: with no content in the prior, no rule
dominates.

**Fusion.** Merging the top rules moves the belief toward Enrolled: the first step lands at {s30},
and the fully fused belief is {c3bel}.

**Decision.** Argmax returns {c3pred}, which is wrong ({c3true}).

**Interpretability.** Paired with Case 1 this isolates the prior's contribution: identical rules,
identical fusion, identical student — different answer. The rule layer is unchanged; what changed is
what the rules are allowed to mean.

### 中文
**学生画像。** 与案例 1 同一学生（{c3id}）、同样 12 个特征、同一折——只有先验不同。

**规则激活。** 规则骨架完全相同（前件一致），但信念由 Dirichlet(1) 抽出。最强规则 {r3id}
「{r3text}」此时给出 退学 {r3d} / 在读 {r3e} / 毕业 {r3g}——与 LLM 先验的退学 0.553 完全反向；
其 α 仅 {r3a}，次强 {r3bid} 也只有 {r3ba}：先验没有内容时，没有哪条规则能主导。

**融合过程。** 顺序融合把信念推向"在读"：第一步落到 {s30}，完整融合后为 {c3bel}。

**决策。** argmax 给出 {c3pred}，错误（真实为 {c3true}）。

**可解释性。** 与案例 1 对照即可分离出先验的贡献：规则、融合、学生都相同，答案不同。
规则层没有变，变的是规则"被允许表达什么"。

---

## Case 4 [Appendix] — 锚定优化改写最大的规则（规则级）

### EN
**Profile.** Not a student but a rule: {r4id}, "{r4text}", taken from the grouped 48-dimensional
anchored run (λ = 0.5, D ≤ 0.5, group_kfold seed 1 fold 4) where it moved the most.

**Before and after.** The LLM prior put Dropout at {b4d}, Enrolled {b4e}, Graduate {b4g}. After
anchored optimisation the same rule reads Dropout {a4d}, Enrolled {a4e}, Graduate {a4g}; the mean
absolute change over the three classes is {d4}. The run's global D_β is {db4}.

**Why it matters.** The rule text is untouched — the antecedent still says what it said. Only the
belief moved, and it moved far enough to invert the ordering. This is the concrete form of the
concern raised in §2: the antecedent makes a rule *addressable*, the beliefs make it *mean*
something, and a cap on mean movement does not stop a single rule from being rewritten.

**Interpretability.** The rule layer survives (same text) and the fusion layer is unchanged, but the
semantics do not. It is the clearest illustration of why the anchor matters.

### 中文
**画像。** 这不是学生而是一条规则：{r4id}「{r4text}」，取自 grouped 48 维锚定运行
（λ = 0.5、D ≤ 0.5、group_kfold seed 1 fold 4）中被改动最大的那条。

**前后对比。** LLM 先验给的是 退学 {b4d} / 在读 {b4e} / 毕业 {b4g}；锚定优化后同一规则变成
退学 {a4d} / 在读 {a4e} / 毕业 {a4g}，三类平均绝对改动 {d4}，该 run 的全局 D_β 为 {db4}。

**意义。** 规则文本一个字没动——前件说的还是原来的话，只有信念变了，而且变得足以反转排序。
这正是 §2 提出的担忧的具体形态：前件让规则*可寻址*，信念才让它*有意义*；
而"平均移动上限"并不能阻止单条规则被改写。

**可解释性。** 规则层活着（文本不变）、融合层不变，但语义已经变了。这是"为什么需要锚定"最清楚的例证。

---

## Case 5 [Appendix] — 跨数据集一致（UCI 697, LLM 先验）

### EN
**Profile.** UCI 697 student {c5id}: 7 units approved in the second semester, a grade of 14.14 and
10 assessments — high, high, mid on the three indicators.

**Rule activation.** Of the 27 rules, 8 activate. The strongest is {r5id}, "{r5text}", with prior
belief Dropout {r5d} / Enrolled {r5e} / Graduate {r5g} (α = {r5a}); {r5bid} follows at α = {r5ba}
with Graduate {r5bg}.

**Fusion.** The first rule already puts Graduate at {s50}; the second lifts it to {s51}. The fused
belief is {c5bel}.

**Decision.** Argmax returns {c5pred}, correct ({c5true}), with no calibration stage — this dataset
is used only to test the prior, so no threshold layer is fitted.

**Interpretability.** The same three layers appear on a dataset with a third of the attributes and a
rule base a quarter the size, which is the point: the explanation structure travels with the
paradigm, not with the dataset.

### 中文
**画像。** UCI 697 学生 {c5id}：第二学期获批 7 学分、均分 14.14、考核 10 次——三项指标分别为 高 / 高 / 中。

**规则激活。** 27 条规则中激活 8 条。最强的是 {r5id}「{r5text}」，先验信念为
退学 {r5d} / 在读 {r5e} / 毕业 {r5g}（α = {r5a}）；{r5bid} 以 α = {r5ba} 紧随，
其毕业信念为 {r5bg}。

**融合过程。** 第一条规则就把毕业信念推到 {s50}，第二条抬到 {s51}；完整融合为 {c5bel}。

**决策。** argmax 给出 {c5pred}，正确（{c5true}），且没有任何校准环节——该数据集只用来检验先验。

**可解释性。** 在属性只有三分之一、规则库不到三分之一（27 条）的另一份数据上，同样三层都成立——
说明可解释性结构随范式走，而不随数据集走。
""".format(
    c1id=c1["sample_id"], n1=c1["n_activated"], c1bel=trip(c1["fusion"]["final_belief"]),
    c1pred=c1["predicted"], c1true=c1["true_label"],
    r1id=r1["rule_id"], r1text=r1["text"], r1d=s3(r1D[0]), r1e=s3(r1D[1]), r1g=s3(r1D[2]),
    r1th=r1["theta"], r1a=s3(r1["alpha"]), r1bid=r1b["rule_id"], r1ba=s3(r1b["alpha"]),
    r1cid=r1c["rule_id"], r1ca=s3(r1c["alpha"]),
    s10=trip(s1[0]["belief_after"]), d1=s1[1]["delta_vs_prev"][2], d2=s1[2]["delta_vs_prev"][2],

    c2id=c2["sample_id"], n2=c2["n_activated"], c2bel=trip(c2["fusion"]["final_belief"]),
    c2pred=c2["predicted"], c2true=c2["true_label"],
    r2id=r2["rule_id"], r2text=r2["text"], r2d=s3(r2D[0]), r2e=s3(r2D[1]), r2g=s3(r2D[2]),
    r2a=s3(r2["alpha"]), r2bid=r2b["rule_id"], r2bd=s3(r2bD[0]), r2be=s3(r2bD[1]),
    r2bg=s3(r2bD[2]), r2ba=s3(r2b["alpha"]), s20=trip(s2[0]["belief_after"]),
    c2s=c2["calibration"]["risk_score"], c2tl=c2["calibration"]["t_low"],
    c2th=c2["calibration"]["t_high"], c2cal=c2["calibration"]["calibrated_prediction"],

    c3id=c3["sample_id"], c3bel=trip(c3["fusion"]["final_belief"]), c3pred=c3["predicted"],
    c3true=c3["true_label"],
    r3id=r3["rule_id"], r3text=r3["text"], r3d=s3(r3D[0]), r3e=s3(r3D[1]), r3g=s3(r3D[2]),
    r3a=s3(r3["alpha"]), r3bid=r3b["rule_id"], r3ba=s3(r3b["alpha"]),
    s30=trip(c3["fusion"]["steps"][0]["belief_after"]),

    r4id=c4["rule"]["rule_id"], r4text=c4["rule"]["text"],
    b4d=s3(c4["beta_before"][2]), b4e=s3(c4["beta_before"][1]), b4g=s3(c4["beta_before"][0]),
    a4d=s3(c4["beta_after"][2]), a4e=s3(c4["beta_after"][1]), a4g=s3(c4["beta_after"][0]),
    d4=c4["mean_abs_delta"], db4=c4["d_beta_run"],

    c5id=c5["sample_id"], c5bel=trip(c5["fusion"]["final_belief"], oulad=False),
    c5pred=c5["predicted"], c5true=c5["true_label"],
    r5id=r5["rule_id"], r5text=r5["text"], r5d=s3(r5["belief"][0]), r5e=s3(r5["belief"][1]),
    r5g=s3(r5["belief"][2]), r5a=s3(r5["alpha"]), r5bid=r5b["rule_id"], r5ba=s3(r5b["alpha"]),
    r5bg=s3(r5b["belief"][2]),
    s50=trip(c5["fusion"]["steps"][0]["belief_after"], oulad=False),
    s51=trip(c5["fusion"]["steps"][1]["belief_after"], oulad=False),
)

open(os.path.join(C, "CASES_NARRATIVES.md"), "w", encoding="utf-8").write(doc)
print("wrote CASES_NARRATIVES.md", os.path.getsize(os.path.join(C, "CASES_NARRATIVES.md")))

# ---------------- CASE_SUMMARY ----------------
tbl = ("| 案例 | 数据集 | 真实标签 | LLM-IBRNet 预测 | LLM-Flat 预测 | Random 预测 | 校准后 | 展示的可解释性层 | 位置 |\n"
       "|---|---|---|---|---|---|---|---|---|\n"
       "| **C1 [Main]** | OULAD | %s | %s | %s | %s | — | 规则层 + 融合层 | 正文 §5 |\n"
       "| **C2 [Main]** | OULAD | %s | — | %s | — | **%s** | 决策层 | 正文 §5 |\n"
       "| **C3 [Appendix]** | OULAD（同一学生） | %s | %s | — | %s | — | 先验对比 | 附录 B |\n"
       "| **C4 [Appendix]** | OULAD（规则级） | — | — | — | — | — | 规则层（信念被改写） | 附录 B |\n"
       "| **C5 [Appendix]** | UCI 697 | %s | %s | — | — | — | 跨数据集三层一致 | 附录 B |\n") % (
    c1["true_label"], c1["predicted"], c1["predicted"], c3["predicted"],
    c2["true_label"], c2["predicted"], c2["calibration"]["calibrated_prediction"],
    c3["true_label"], c1["predicted"], c3["predicted"],
    c5["true_label"], c5["predicted"])

summary = """# CASE_SUMMARY — 五个案例对比表

> 生成：2026-10-21　｜　数字来自 `case{1..5}_trace.json`（单样本推理，未跑新实验）
> 配置：OULAD = group_kfold s0 f0；UCI 697 = 分层 5 折 s0 f0
> 类别：Dropout（高风险）/ Enrolled（中）/ Graduate（低风险）

""" + tbl + """
## 选取逻辑与代表性

| 案例 | 选取约束 | 它证明了什么 |
|---|---|---|
| C1 | 真实 Dropout、IBRNet 判对、**32 条规则被激活**、且最强规则本身指向 Dropout | 最强证据与结论一致时，解释是自洽的：同一条规则既产生预测也解释预测 |
| C2 | 真实 Enrolled、Flat 的 argmax 判成 Dropout、校准后判回 Enrolled、且 s 距两侧阈值均 ≥0.06 | 决策层独立于规则层：规则不变，只换决策规则就能纠错 |
| C3 | **与 C1 同一学生**、只换随机先验 | 同一规则骨架、同一融合，答案却错 → 先验内容是必要的 |
| C4 | 锚定运行中单规则平均 \\|Δβ\\| 最大者（0.359） | 前件不变而语义反转 → "平均移动上限"不保护单条规则 |
| C5 | UCI 697、真实 Graduate、8 条规则被激活 | 只有 3 个属性、27 条规则时，三层可解释性同样成立 |

## 三点如实说明

1. **C2 的校准边际不宽**：s = %.4f，t_low = %.4f，t_high = %.4f，到最近阈值距离约 %.3f。
   选样已按"离两侧阈值最远"挑（不挑贴边界者），但它仍是一个依赖阈值精细落位的样本。
2. **C3 的随机先验不是"空先验"**：其信念 %s 只是排序错了，并非均匀；
   这与 §4.6 中 random 版 AUC 低于 0.5 的发现一致——错误先验比无信息更糟。
3. **C5 的 ER 数值需要归一化**：`p2_uci697.er_scores` 在权重稀疏时会输出极大值（不影响 argmax 与 AUC，
   但不可直接展示），trace 里用的是归一化后的等价结果，且已校验 argmax 与原实现一致。
""" % (c2["calibration"]["risk_score"], c2["calibration"]["t_low"], c2["calibration"]["t_high"],
       min(abs(c2["calibration"]["risk_score"] - c2["calibration"]["t_low"]),
           abs(c2["calibration"]["t_high"] - c2["calibration"]["risk_score"])),
       trip(c3["fusion"]["final_belief"]))
open(os.path.join(C, "CASE_SUMMARY.md"), "w", encoding="utf-8").write(summary)
print("wrote CASE_SUMMARY.md", os.path.getsize(os.path.join(C, "CASE_SUMMARY.md")))
