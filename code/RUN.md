# RUN.md — 从数据到结果的完整命令链

> 对应论文：*LLM-Generated Belief Rule Base for Academic Early Warning: Prior, Structure and Anchoring Tests*
> 环境：Linux x86_64，Python 3.13，**全程 CPU，不需要 GPU**。
> 实测参考：40 核 / 32 GB 容器；单进程峰值内存约 1.0 GB。

## 0. 环境

```bash
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

锁定版本：numpy 2.5.4 / pandas 3.0.6 / scikit-learn 1.9.1 / scipy 1.18.1 / torch 2.6.0。

> **重要**：必须使用带 torch 的 Python 环境（不是系统裸 `python3`）。
> 本实现的 ER 推理与 CMA-ES 特征分解全部走 `torch.linalg`——在部分机器上
> numpy/scipy 的 `linalg`/BLAS 在维度 ≳300 时严重退化（实测 d=753 时同运算慢 520 倍），
> **不要**把这些算子替换成 numpy 实现。

## 1. 原始数据（可选）

`../data/oulad/` 已包含派生好的 5 种划分；若要从原始数据重新派生：

```bash
bash ../data/oulad/download_oulad.sh        # 下载 OULAD 官方 zip 到 brb_repro/data/oulad/
# 需要 5 个文件：studentInfo.csv studentVle.csv vle.csv assessments.csv studentAssessment.csv
```

UCI 697 的原始 CSV 已在本仓库 `../data/uci697/uci697.csv`，无需下载。

## 2. 分层命令链

```bash
cd code

# (1) 推理引擎单元测试：ER vs 朴素参考实现、0^0 约定、CCR
python p2_infer.py
# 期望输出：全部通过

# (2) 数据层：从原始 OULAD 派生 12 特征 + 5 种划分 + 分组变量 + 泄漏自检
#     首次约 90 s（读 10.6M 行 studentVle）
python p2_data.py
# 产物：data/p2_data_processed.csv (32593×37)、p2_data_groups.csv、
#       data/p2_data_splits_{random,stratified,group_kfold,wang,cv5x2}.json

# (3) 规则层：解析 + 三道校验 + 随机/均匀/专家对照先验
python p2_rules.py
# 产物：data/p2_rules_parsed.json、p2_rules_random_{0..4,42}.json、
#       p2_rules_uniform.json、p2_rules_expert.json、p2_rules_validation.md
# 注意：LLM 规则先验不重跑 LLM，直接读 data/llm_rules.json

# (4) 验证层：冒烟（500 样本）+ 规格覆盖 + 泄漏检查
python p2_validate.py
# 期望：flat acc≈0.524 / flat AUC≈0.666 / ibrnet AUC≈0.669 / expert acc≈0.480

# (5) 实验矩阵（分片并行；每片一个进程）
python p2_exp.py --stage E0 --shard 0 --n-shards 1          # Wang 复现 + 黑箱基线
python p2_exp.py --stage E1 --shard 0 --n-shards 2          # 结构级 × 组件级消融
python p2_exp.py --stage E1 --shard 1 --n-shards 2
python p2_exp.py --stage E2 --shard 0 --n-shards 5          # λ 扫描（最耗时）
python p2_exp.py --stage E2 --shard 1 --n-shards 5
python p2_exp.py --stage E2 --shard 2 --n-shards 5
python p2_exp.py --stage E2 --shard 3 --n-shards 5
python p2_exp.py --stage E2 --shard 4 --n-shards 5
python p2_exp.py --stage E3 --shard 0 --n-shards 3          # 决策层校准
python p2_exp.py --stage E4 --shard 0 --n-shards 4          # 5×2 CV 主实验

# (6) 聚合 + 配对检验
python p2_report.py
# 产物：results/v2/aggregated/*.csv + stats.json
```

单次运行（CLI 全参数示例）：

```bash
python p2_exp.py --arch flat --rules llm --optim l1 --lam 0.1 \
    --split group_kfold --seed 0 --fold 0 --calibrate threshold \
    --max-gen 80 --fit-samples 6000 --output ../results
```

## 3. 各阶段耗时（实测）

| 阶段 | 运行数 | 单次耗时 | 串行总耗时 |
|---|---|---|---|
| 冒烟 | 3 模型 | <2 s | — |
| E0 | 7 + 3 基线 | 1–90 s | ~4 min |
| E1 | 175 | 5–15 s | ~30 min |
| E2 | 175 | ~90 s | ~4.4 h |
| E3 | 75 | ~90 s | ~1.9 h |
| E4 | 50–100 | ~90 s | ~1.3–2.5 h |

分片并行（6–8 片）可把总墙钟压到 1.5–2 h。内存：8 片并行约 8 GB。

## 4. 每个运行落盘什么

```
results/{stage}/{tag}/
  predictions.npz   probs(N,3) labels(N) activations(N,108) beta(108,3) theta(108)
                    delta(12) contrib(4) train_idx/val_idx/test_idx seed fold config
  metrics.json      test 指标 + bootstrap 95% CI + val 指标 + D_θ/D_β/CiR
  optim_log.json    逐代 loss / val_auc / D_beta / CiR（有优化时）
  calib_params_{kind}.json   校准参数（有校准时）
```

## 5. 不重跑实验时如何核对论文数字

本仓库的 `../predictions/` 已含全部 471 个 `predictions.npz`。论文中每个聚合数字都由
对应阶段的 `summary_{shard}.csv` 汇总而来；用 `p2_report.py` 的聚合逻辑即可从 npz 重建，
无需重跑 E0–E4。

## 6. 常见问题

1. **`import brb.pcmaes` 报错**：必须用带 torch 的 Python 环境。
2. **OOM**：单进程约 1 GB；若容器内存 < 8 GB，请把分片数降到 4–5。
3. **`p2_data_splits_*.json` 缺失**：先跑 `python p2_data.py --modes group_kfold`。
4. **结果对不上**：确认 `--refs-mode`（默认 train；E0 用 full）与 `--max-gen`（默认 80）
   一致——两者都会改变数值。
5. **UCI 697 实验**：对应论文 §4.6，走 `p2_*` 系列中 `v3_*` / `v7_*` 脚本
   （规则在 `../data/rules/uci697_rules_*.json`），不做任何优化。
