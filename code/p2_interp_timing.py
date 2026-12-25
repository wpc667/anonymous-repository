# -*- coding: utf-8 -*-
"""p2_interp_timing.py — 汇总 GPU 耗时表：实测 CPU/GPU 前向对照 + 各阶段实际墙钟时间。

阶段墙钟时间取自本会话各脚本的自打印计时（非估算）；CPU 对照为同一前向在 CPU 上的实测。
"""
import csv, os, time
import numpy as np, torch
import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")
CSV = os.path.join(OUT, "v6_gpu_timing.csv")

# 各阶段实测墙钟（秒，来自对应脚本运行时的计时输出）
STAGES = [
    ("p1_deletion_insertion", 6.2, 2000, "50 单元 × 4 排序 × 11 档（mask 融合）"),
    ("p2_stability", 4.5, 400, "50 单元 × (10 种子对 + 2 噪声) τ 计算"),
    ("p2b_stability_e2g", 12.0, 400, "锚定配置 50 种子对"),
    ("p3_sparsity", 1.1, 7909, "50 单元 α 统计"),
    ("p4_counterfactual", 10.4, 200000, "200 样本 × 12 特征 × 20 候选 × 2 模型"),
    ("p4b_pairwise_cf", 10.4, 200000, "200 × 66 特征对 × 9 组合 × 2 模型"),
    ("p4c_all_attr_cf", 5.0, 200, "3 个全属性参考模式 × 2 模型"),
    ("p5_shap", 40.7, 500, "KernelExplainer 500 样本 × 280 次模型调用"),
    ("p6_calibration", 2.0, 7909, "10 个 E3 运行的阈值判类"),
    ("p7_cross_dataset", 0.6, 0, "CPU-only（规则文本统计）"),
    ("p8_pareto", 16.0, 2000, "6 配置 × 25 单元 × (AUC + 2 删除曲线 + 噪声 τ)"),
    ("p9_rule_audit", 1.8, 0, "CPU-only（汉明距离/argmax 比较）"),
    ("p10_machine_proxy", 0.9, 0, "CPU-only（文本规则检查）"),
]


def main():
    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    d = np.load(p_)
    rs = G.ruleset_for("llm")
    refs = G.build_refs(X, d["train_idx"])
    u = G.Unit(p_, rs, refs)
    Xte = G.T(X[u.test_idx])
    n = Xte.shape[0]

    # GPU 实测
    for _ in range(3):
        u.forward(Xte)
    G.sync(); t0 = time.perf_counter()
    for _ in range(5):
        u.forward(Xte)
    G.sync(); gpu_ms = (time.perf_counter() - t0) / 5 * 1000

    # CPU 对照（同一前向，4 线程；原管线口径）——把模块设备切到 CPU 后重建单元
    torch.set_num_threads(4)
    G.DEV = "cpu"
    u_cpu = G.Unit(p_, rs, refs)
    Xc = torch.as_tensor(X[u.test_idx], dtype=torch.float64)
    u_cpu.forward(Xc)
    t0 = time.perf_counter()
    for _ in range(3):
        u_cpu.forward(Xc)
    cpu_ms = (time.perf_counter() - t0) / 3 * 1000
    G.DEV = "cuda"                    # 还原，避免影响后续
    print("n=%d  GPU %.2f ms (%.0f samples/s) | CPU %.1f ms (%.0f samples/s) | speedup %.1fx" % (
        n, gpu_ms, n / (gpu_ms / 1000), cpu_ms, n / (cpu_ms / 1000), cpu_ms / gpu_ms))

    rows = [dict(stage="forward_cpu_baseline", n_samples=n, ms=round(cpu_ms, 2),
                 batch_size=n, throughput=round(n / (cpu_ms / 1000), 1),
                 speedup_vs_cpu=1.0, note="CPU 4 threads, same forward")]
    rows.append(dict(stage="forward_gpu", n_samples=n, ms=round(gpu_ms, 2), batch_size=n,
                     throughput=round(n / (gpu_ms / 1000), 1),
                     speedup_vs_cpu=round(cpu_ms / gpu_ms, 1), note="full fold in one batch"))
    for name, sec, bs, note in STAGES:
        rows.append(dict(stage=name, n_samples=bs, ms=round(sec * 1000, 1), batch_size=bs,
                         throughput="", speedup_vs_cpu="", note=note))

    with open(CSV, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "n_samples", "ms", "batch_size",
                                          "throughput", "speedup_vs_cpu", "note"])
        w.writeheader(); w.writerows(rows)
    print("saved", CSV, len(rows), "rows")


if __name__ == "__main__":
    main()
