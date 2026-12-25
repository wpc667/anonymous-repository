# -*- coding: utf-8 -*-
"""p2_interp_p0.py — 第零步：GPU 环境确认 + 100 样本吞吐基准（写 v6_gpu_timing.csv）。"""
import os
import time

import numpy as np
import torch

import p2_interp_gpu as G

OUT = os.path.join(G.ROOT, "results")


def main():
    print("torch", torch.__version__, "| cuda", torch.version.cuda, "| avail", torch.cuda.is_available())
    p = torch.cuda.get_device_properties(0)
    print("device", p.name, "| %.1f GB" % (p.total_memory / 1024 ** 3), "| SMs", p.multi_processor_count)

    df, X, y = G.load_data()
    p_ = os.path.join(G.ROOT, "results/E1/flat_llm_none_group_kfold_s0_f0/predictions.npz")
    rs = G.ruleset_for("llm")
    refs = G.build_refs(X, np.load(p_)["train_idx"])
    u = G.Unit(p_, rs, refs)

    rows = []
    for n in (100, 1000, len(u.test_idx)):
        Xb = G.T(X[u.test_idx][:n])
        for _ in range(3):
            u.forward(Xb)
        G.sync()
        t0 = time.perf_counter()
        reps = 10 if n <= 1000 else 5
        for _ in range(reps):
            u.forward(Xb)
        G.sync()
        dt = (time.perf_counter() - t0) / reps
        rows.append(dict(stage="p0_bench", n_samples=n, ms=round(dt * 1000, 2),
                         batch_size=n, throughput=round(n / dt, 1)))
        print("n=%5d  %.2f ms  %.0f samples/s" % (n, dt * 1000, n / dt))

    import csv
    path = os.path.join(OUT, "v6_gpu_timing.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["stage", "n_samples", "ms", "batch_size", "throughput"])
        if new:
            w.writeheader()
        w.writerows(rows)
    print("saved", path)
    print("peak GPU mem %.1f MB" % (torch.cuda.max_memory_allocated() / 1024 ** 2))


if __name__ == "__main__":
    main()
