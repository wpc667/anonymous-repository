# 换模型对照：DeepSeek-V4-Pro 零微调重生成 108 条规则（2026-12-25）

- 调用：`code/p2_llm_alt.py --provider deepseek --model deepseek-v4-pro --slug v4pro --max-tokens 32000`
  （官方端点 `https://api.deepseek.com/chat/completions`，temperature 1.0，JSON 输出；每模型名/响应/usage/时间落盘 `results/llm_alt_raw/v4pro__*__try1.json`；密钥只走环境变量，未落盘）
- 结果：4 组各 1 次调用即返回 27 条（共 108 条），`pass=True`，confidences 直接落在单纯形上（0 次投影、0 次无知度调整）
- 生成规则：`data/llm_rules_alt_v4pro.json` / `data/p2_rules_alt_v4pro.json`，校验 `data/p2_rules_alt_v4pro_validation.md`
- 评估：`code/p2_alt_eval.py --rules-file ../data/p2_rules_alt_v4pro.json --tag v4pro --archs flat ibrnet --folds 5`
  输出 `results_alt/E1/*_v4pro_*`、`results_alt/alt_rows_v4pro*.csv`、`results_alt/alt_vs_baselines_v4pro*.csv`

## 两套 LLM 先验特征对比

| 指标 | 原 V4.1-Flash(1017) | V4-Pro |
|---|---|---|
| 规则数 / 结构校验 | 108 / PASS | 108 / PASS（无修复） |
| mean / max 无知度 β_D | 0.113 / 0.170 | 0.125 / 0.250 |
| 全低前件 P(S) | 0.58 | 0.74 |
| 全高前件 P(N) | 0.50 | 0.89 |

## 单库（flat）5 折：V4-Pro vs 原 V4.1-Flash / Dirichlet / uniform

| 对比 | 指标 | 均值 | 差值 | 胜折 | t p | Wilcoxon |
|---|---|---|---|---|---|---|
| V4-Pro 先验 | acc / F1 / AUC / 高风险召回 | 0.5632 / 0.4480 / 0.7186 / 0.5908 | — | — | — | — |
| 原 V4.1-Flash | acc / F1 / AUC / 召回 | 0.5400 / 0.4313 / 0.7145 / 0.7040 | — | — | — | — |
| V4-Pro − 原 | AUC | | +0.0041 | 5/5 | 0.0198 | 0.0625 |
| V4-Pro − 原 | macro-F1 | | +0.0167 | 3/5 | 0.4583 | 0.6250 |
| V4-Pro − 原 | acc | | +0.0232 | 2/5 | 0.2901 | 0.8125 |
| V4-Pro − 原 | 高风险召回 | | −0.1133 | 0/5 | 0.0074 | 0.0625 |
| V4-Pro − Dirichlet(s0) | AUC / F1 | | +0.1356 / +0.0997 | 5/5 | 0.0160 / 0.0164 | 0.0625 |
| V4-Pro − uniform | AUC / F1 | | +0.2157 / +0.2346 | 5/5 | 0.0005 / 0.0022 | 0.0625 |

层次（ibrnet）：V4-Pro AUC 0.7253 vs 原 0.7215（+0.0038，4/5 折，p=0.080）；对 Dirichlet / uniform +0.1695 / +0.2270（5/5，p=0.0075 / 0.0002）。

## 阈值校准（flat，5 折）

macro-F1 0.4480 → 0.4832（+0.0351，4/5 折更高，t p=0.113，W p=0.1875）；entropy 0.3182、max-beta 0.3544（同 5.3 节的排序）。
