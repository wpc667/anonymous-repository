# predictions/ — 逐折预测归档

包含论文全部 **487 次运行**的 `predictions.npz`，按 `阶段/配置标签/` 组织：

```
predictions/
├── E0/        6 个文件   Wang 复现 + 黑箱基线
├── E1/        175       结构级 × 组件级消融（flat/ibrnet × llm/random/uniform/expert）
├── E2/        30        λ 粗筛
├── E2G/       200       λ 扫描（grouped 低秩参数化，论文 §4.4 主表）
├── E3/        10        决策层校准
├── E4/        50        5×2 CV 主实验
├── alt_v4pro/ 15        第二模型（DeepSeek-V4-Pro）规则先验的五折评估（flat ×5 + ibrnet ×5 + 校准等）
└── smoke/     1         冒烟测试
```

配置标签形如 `flat_llm_none_threshold_group_kfold_s0_f0`，编码了
架构 / 规则先验 / 优化器 / 校准方式 / 划分 / 种子 / 折。

## npz 字段

| 字段 | 形状 | 含义 |
|---|---|---|
| `probs` | (N, 3) float32 | 测试集逐样本三类概率（ER 输出后验） |
| `labels` | (N,) int64 | 测试集真实标签（0=Graduate / 1=Enrolled / 2=Dropout） |
| `activations` | (N, 108) float32 | 逐样本的规则激活权重 θ（OULAD 108 条规则） |
| `beta` | (108, 3) float32 | 规则信念度（拟合后） |
| `theta` | (108,) float32 | 规则权重 |
| `delta` | (12,) float32 | 属性权重 |
| `contrib` | (4,) float32 | 分组贡献（分层架构；平铺为 0 维） |
| `train_idx` / `val_idx` / `test_idx` | 一维 int64 | 三个划分的行号（对应特征表） |
| `seed` / `fold` | 标量 | 随机种子与折号 |
| `config` | 字符串 | 完整配置串（与目录名一致） |

## 读取示例

```python
import numpy as np
z = np.load("E3/flat_llm_none_threshold_group_kfold_s0_f0/predictions.npz")
probs, labels, act = z["probs"], z["labels"], z["activations"]
pred = probs.argmax(1)
acc = (pred == labels).mean()
print(f"test acc = {acc:.4f}, n = {len(labels)}, active rules/student = {(act > 0).sum(1).mean():.2f}")
```

## 与论文表格的对应

- 每个阶段目录下的 `summary_{shard}.csv` 汇总这些 npz，已按阶段合并为 `../results/E0_summary.csv` …
  `../results/E4_summary.csv`（`alt_v4pro` 的汇总在 `../results/model_substitution/`）
  论文表格数字即对这些汇总做聚合与配对检验（`p2_report.py`）。
- UCI 697 的运行（论文 §4.6、§6.5 跨数据集段）使用 27 条规则，其 `activations` 为 (N, 27)，
  字段含义相同。
