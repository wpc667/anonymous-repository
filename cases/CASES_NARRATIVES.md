# CASES_NARRATIVES — 五个可解释性案例（中英双语）

> 生成：2026-10-21　｜　数字全部由 `case{1..5}_trace.json` 格式化，未手抄
> 结构：① 学生画像 ② 规则激活 ③ 融合过程 ④ 决策 ⑤ 可解释性层
> 信念三元组一律按 **(Dropout, Enrolled, Graduate)** 顺序；OULAD 的存储顺序 [N,M,S] 已反转
> 配置：OULAD = group_kfold seed 0 fold 0；UCI 697 = 分层 5 折 seed 0 fold 0

---

## Case 1 [Main] — 正确判出高风险（OULAD, LLM-IBRNet）

### EN
**Profile.** OULAD#5334 clicked 12 times a week, was active in 1.5 weeks, and reached only 3.5% of the
available resources. All three engagement indicators sit in the lowest referential band, while
assessment scores are mid-band.

**Rule activation.** 32 of the 108 rules activate. The strongest is R001, "IF x1_clicks_wk is 低 AND x1_active_wk is 低 AND x1_coverage is 低", whose LLM
prior belief is Dropout 0.553 / Enrolled 0.282 / Graduate 0.081, with θ = 1.0. Its activation
weight is α = 0.375, because all three memberships are high in the low band (0.79 / 0.55 / 0.61 on
clicks, active weeks and coverage). R058 follows at α = 0.323 (resource use) and R040 at
α = 0.296 (assessment breadth).

**Fusion.** Merging in decreasing α, the first rule alone moves the belief from the indifferent
point (1/3, 1/3, 1/3) to (0.604, 0.308, 0.088). Adding R058 moves Dropout by +0.0070; the third rule pulls it
back by -0.0076, and the remaining rules recover it. The full ER fusion over all 32 rules gives
(0.536, 0.328, 0.136).

**Decision.** The argmax is S_Dropout, which matches the label (S_Dropout).

**Interpretability.** This case exercises the rule layer (a readable antecedent) and the fusion
layer (a traceable, rule-by-rule accumulation) at once: the numbers that produce the prediction are
the same numbers that name the evidence.

### 中文
**学生画像。** OULAD#5334 每周点击 12 次、活跃 1.5 周、资源覆盖率仅 3.5%；三项行为投入指标全部落在最低档，
而考核成绩处于中档。

**规则激活。** 108 条规则中激活 32 条。最强的是 R001「IF x1_clicks_wk is 低 AND x1_active_wk is 低 AND x1_coverage is 低」，其 LLM 先验信念为
退学 0.553 / 在读 0.282 / 毕业 0.081，θ = 1.0；因三项隶属度在低档都很高（0.79 / 0.55 / 0.61），
激活权重 α = 0.375。其后是资源使用组的 R058（α = 0.323）与考核广度组的 R040（α = 0.296）。

**融合过程。** 按 α 降序顺序融合：第一条规则即把信念从无差别点 (1/3,1/3,1/3) 推到 (0.604, 0.308, 0.088)；
加入 R058 使退学信念变动 +0.0070，第三条回拉 -0.0076，其后各条再把质量补回。
对全部 32 条规则做完整 ER 得 (0.536, 0.328, 0.136)。

**决策。** argmax 为 S_Dropout，与真实标签（S_Dropout）一致。

**可解释性。** 本案例同时展示规则层（前件可读）与融合层（逐条可追）：产出预测的数字，
正是用来指认证据的那组数字。

---

## Case 2 [Main] — argmax 判错、校准纠正（OULAD, LLM-Flat）

### EN
**Profile.** OULAD#1611 is a low-score student: mean assessment score in the lowest band, TMA low, and
assessment rank in the bottom decile. Unlike Case 1, engagement is mixed rather than uniformly low.

**Rule activation.** 25 rules activate. The strongest is R028, "IF x2_score is 低 AND x2_tma is 低 AND x2_rank is 低", with prior belief
Dropout 0.612 / Enrolled 0.252 / Graduate 0.058 (α = 0.199). A second rule on resource use,
R067, is close behind at Dropout 0.360 / Enrolled 0.360 / Graduate 0.180 and α = 0.068.

**Fusion.** The first rule drives the belief to (0.663, 0.273, 0.063); the later rules pull it back only slightly.
The fused belief is (0.458, 0.347, 0.194): Dropout has the largest mass (0.458) but not a majority, with 0.347 on
Enrolled and 0.194 on Graduate.

**Decision.** Argmax returns S_Dropout, which is wrong — the student is M_Enrolled. The calibrated
decision rule computes s = 0.25·β_M + 0.5·β_S = 0.316012, which falls between t_low = 0.25294 and
t_high = 0.378988, so the calibrated prediction is M_Enrolled: correct.

**Interpretability.** This case adds the decision layer. The belief distribution is a ranking
device; the threshold pair turns it into a decision. Nothing about the rules changes between the
wrong and the right answer — only the decision rule does.

### 中文
**学生画像。** OULAD#1611 是典型的低分学生：考核均分处于最低档、TMA 低、考核排名在末十分位；
与案例 1 不同，其行为投入是混杂的，而非全面低迷。

**规则激活。** 激活 25 条规则。最强的是 R028「IF x2_score is 低 AND x2_tma is 低 AND x2_rank is 低」，先验信念为
退学 0.612 / 在读 0.252 / 毕业 0.058（α = 0.199）；资源使用组的 R067 紧随其后，
信念为 退学 0.360 / 在读 0.360 / 毕业 0.180，α = 0.068。

**融合过程。** 第一条规则把信念推到 (0.663, 0.273, 0.063)，后续规则仅小幅回拉。最终融合信念 (0.458, 0.347, 0.194)：
退学质量最大（0.458）但未过半，在读 0.347、毕业 0.194。

**决策。** argmax 给出 S_Dropout，是错的（真实为 M_Enrolled）。校准决策先算
s = 0.25·β_M + 0.5·β_S = 0.316012，落在 t_low = 0.25294 与 t_high = 0.378988 之间，
故校准预测为 M_Enrolled——正确。

**可解释性。** 本案例补上决策层：信念分布只是排序器，阈值对才把它变成判定。
从错到对，规则一个字都没变，变的只是决策规则。

---

## Case 3 [Appendix] — 同一学生、随机先验（OULAD, random）

### EN
**Profile.** Same student as Case 1 (OULAD#5334), same twelve features, same fold — only the prior changes.

**Rule activation.** The rule skeleton is identical (same antecedents), but the beliefs were drawn
from Dirichlet(1). The strongest rule is R058, "IF x3_content is 低 AND x3_resource is 中 AND x3_revisit is 低", now carrying Dropout 0.058 /
Enrolled 0.697 / Graduate 0.175 — the opposite ordering to the LLM prior's 0.553 on Dropout. Its α
is only 0.097, and the next rule R001 is at 0.095: with no content in the prior, no rule
dominates.

**Fusion.** Merging the top rules moves the belief toward Enrolled: the first step lands at (0.063, 0.750, 0.188),
and the fully fused belief is (0.330, 0.387, 0.282).

**Decision.** Argmax returns M_Enrolled, which is wrong (S_Dropout).

**Interpretability.** Paired with Case 1 this isolates the prior's contribution: identical rules,
identical fusion, identical student — different answer. The rule layer is unchanged; what changed is
what the rules are allowed to mean.

### 中文
**学生画像。** 与案例 1 同一学生（OULAD#5334）、同样 12 个特征、同一折——只有先验不同。

**规则激活。** 规则骨架完全相同（前件一致），但信念由 Dirichlet(1) 抽出。最强规则 R058
「IF x3_content is 低 AND x3_resource is 中 AND x3_revisit is 低」此时给出 退学 0.058 / 在读 0.697 / 毕业 0.175——与 LLM 先验的退学 0.553 完全反向；
其 α 仅 0.097，次强 R001 也只有 0.095：先验没有内容时，没有哪条规则能主导。

**融合过程。** 顺序融合把信念推向"在读"：第一步落到 (0.063, 0.750, 0.188)，完整融合后为 (0.330, 0.387, 0.282)。

**决策。** argmax 给出 M_Enrolled，错误（真实为 S_Dropout）。

**可解释性。** 与案例 1 对照即可分离出先验的贡献：规则、融合、学生都相同，答案不同。
规则层没有变，变的是规则"被允许表达什么"。

---

## Case 4 [Appendix] — 锚定优化改写最大的规则（规则级）

### EN
**Profile.** Not a student but a rule: R050, "IF x2_score is 高 AND x2_tma is 中 AND x2_rank is 中", taken from the grouped 48-dimensional
anchored run (λ = 0.5, D ≤ 0.5, group_kfold seed 1 fold 4) where it moved the most.

**Before and after.** The LLM prior put Dropout at 0.283, Enrolled 0.262, Graduate 0.364. After
anchored optimisation the same rule reads Dropout 0.000, Enrolled 0.040, Graduate 0.935; the mean
absolute change over the three classes is 0.358676. The run's global D_β is 0.090511.

**Why it matters.** The rule text is untouched — the antecedent still says what it said. Only the
belief moved, and it moved far enough to invert the ordering. This is the concrete form of the
concern raised in §2: the antecedent makes a rule *addressable*, the beliefs make it *mean*
something, and a cap on mean movement does not stop a single rule from being rewritten.

**Interpretability.** The rule layer survives (same text) and the fusion layer is unchanged, but the
semantics do not. It is the clearest illustration of why the anchor matters.

### 中文
**画像。** 这不是学生而是一条规则：R050「IF x2_score is 高 AND x2_tma is 中 AND x2_rank is 中」，取自 grouped 48 维锚定运行
（λ = 0.5、D ≤ 0.5、group_kfold seed 1 fold 4）中被改动最大的那条。

**前后对比。** LLM 先验给的是 退学 0.283 / 在读 0.262 / 毕业 0.364；锚定优化后同一规则变成
退学 0.000 / 在读 0.040 / 毕业 0.935，三类平均绝对改动 0.358676，该 run 的全局 D_β 为 0.090511。

**意义。** 规则文本一个字没动——前件说的还是原来的话，只有信念变了，而且变得足以反转排序。
这正是 §2 提出的担忧的具体形态：前件让规则*可寻址*，信念才让它*有意义*；
而"平均移动上限"并不能阻止单条规则被改写。

**可解释性。** 规则层活着（文本不变）、融合层不变，但语义已经变了。这是"为什么需要锚定"最清楚的例证。

---

## Case 5 [Appendix] — 跨数据集一致（UCI 697, LLM 先验）

### EN
**Profile.** UCI 697 student UCI697#1660: 7 units approved in the second semester, a grade of 14.14 and
10 assessments — high, high, mid on the three indicators.

**Rule activation.** Of the 27 rules, 8 activate. The strongest is R026, "IF u2_approved is H AND u2_grade is H AND u2_evals is M", with prior
belief Dropout 0.070 / Enrolled 0.110 / Graduate 0.600 (α = 0.355); R027 follows at α = 0.237
with Graduate 0.720.

**Fusion.** The first rule already puts Graduate at (0.090, 0.141, 0.769); the second lifts it to (0.059, 0.099, 0.841). The fused
belief is (0.103, 0.139, 0.758).

**Decision.** Argmax returns Graduate, correct (Graduate), with no calibration stage — this dataset
is used only to test the prior, so no threshold layer is fitted.

**Interpretability.** The same three layers appear on a dataset with a third of the attributes and a
rule base a quarter the size, which is the point: the explanation structure travels with the
paradigm, not with the dataset.

### 中文
**画像。** UCI 697 学生 UCI697#1660：第二学期获批 7 学分、均分 14.14、考核 10 次——三项指标分别为 高 / 高 / 中。

**规则激活。** 27 条规则中激活 8 条。最强的是 R026「IF u2_approved is H AND u2_grade is H AND u2_evals is M」，先验信念为
退学 0.070 / 在读 0.110 / 毕业 0.600（α = 0.355）；R027 以 α = 0.237 紧随，
其毕业信念为 0.720。

**融合过程。** 第一条规则就把毕业信念推到 (0.090, 0.141, 0.769)，第二条抬到 (0.059, 0.099, 0.841)；完整融合为 (0.103, 0.139, 0.758)。

**决策。** argmax 给出 Graduate，正确（Graduate），且没有任何校准环节——该数据集只用来检验先验。

**可解释性。** 在属性只有三分之一、规则库不到三分之一（27 条）的另一份数据上，同样三层都成立——
说明可解释性结构随范式走，而不随数据集走。
