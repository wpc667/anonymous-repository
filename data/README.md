# data/ — 数据层说明

## 目录

| 路径 | 内容 |
|---|---|
| `oulad/p2_data_splits_cv5x2.json.gz` | 5×2 交叉验证划分（论文主实验 E4）；原文件 10.4 MB，超过匿名仓库 8 MB 单文件展示上限，故以 gzip 存放（`p2_data.get_splits` 自动识别 `.gz`，无需手工解压） |
| `oulad/p2_data_splits_group_kfold.json` | 按课程呈现分组的 5 折划分（防泄漏，论文默认） |
| `oulad/p2_data_splits_random.json` | 随机划分（对照） |
| `oulad/p2_data_splits_stratified.json` | 分层划分（对照） |
| `oulad/p2_data_splits_wang.json` | Wang 复现划分（E0） |
| `oulad/download_oulad.sh` | OULAD 原始数据下载脚本 |
| `rules/llm_rules.json` | **OULAD：LLM 生成的 108 条规则**（4 属性组 × 27，DeepSeek-V4.1-Flash，2026-10-20）+ 9 条专家基线 |
| `rules/p2_rules_parsed.json` | 解析后的规则库（实验实际读取的文件） |
| `rules/llm_rules_alt_v4pro.json` | **OULAD：第二模型零微调生成的 108 条规则**（DeepSeek-V4-Pro，2026-12-25，四组各一次调用） |
| `rules/p2_rules_alt_v4pro.json` / `p2_rules_alt_v4pro_validation.md` | 上述第二套先验的 canonical 规则库与三道校验报告（§S8 模型替换对照） |
| `rules/p2_rules_expert.json` | 专家先验（对照） |
| `rules/p2_rules_uniform.json` | 均匀先验（对照） |
| `rules/p2_rules_random_{0,1,2,3,4,42}.json` | 6 个随机种子先验（对照） |
| `rules/uci697_rules_llm.json` | **UCI 697：LLM 生成的 27 条规则**（3 属性全因子 3³） |
| `rules/uci697_rules_random.json` / `uci697_rules_uniform.json` | UCI 697 对照先验 |
| `uci697/uci697.csv` | UCI 697 原始数据（4,424 × 36，与官方 data.csv 一致） |

## 划分文件格式

每个 `p2_data_splits_*.json`（或 `.json.gz`）为 `{fold_key: {"train": [行号], "val": [...], "test": [...]}}`，
行号指向从原始 OULAD 派生的 32,593 × 37 特征表（派生口径见 `code/p2_data.py` 文件头）。
`group_kfold` 另含 `groups` 字段（课程呈现分组变量）。

## 规则文件格式

```json
{
  "rules": [
    {
      "rule_id": "R001",
      "group": "X₁ 行为投入组",
      "antecedent": {"x1_clicks_wk": 0, "x1_active_wk": 0, "x1_coverage": 0},
      "levels": [0, 0, 0],
      "text": "IF x1_clicks_wk is 低 AND ...",
      "belief": {"N": 0.08, "M": ..., "S": ..., "D": ...}
    }
  ],
  "baseline_brb": [...],   // 仅 llm_rules.json：9 条专家基线
  "validation": {...},     // 三道校验结果
  "states": {...}, "levels": {...}, "patterns": {...}
}
```

- 每条规则的 `antecedent` 覆盖 **3 个属性**（共 12 个可用特征）——这一"规则宽度"是论文
  §6.6「特征丰富度调节分布式证据」论证的关键量：OULAD 12 特征下每条规则覆盖 3/12，
  UCI 697 3 特征下每条规则覆盖 3/3。
- `belief` 中 `D` 为 ignorance（完全未知），满足 Σβ + β_D = 1。

## 重新生成

```bash
cd ../../code
python p2_data.py     # 重新派生特征与 5 种划分
python p2_rules.py    # 重新解析规则并生成随机/均匀先验
```
