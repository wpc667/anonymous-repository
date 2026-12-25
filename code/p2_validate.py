"""p2_validate.py — paper2 验证层：冒烟测试、规格自检、数据泄漏检查。

三个检查（对应指令阶段九第 1 步与执行约束）：
  1. smoke：500 样本、1 个种子、flat 架构、无优化、无校准（refs 用这 500 个样本
     自身计算，与诊断报告冒烟口径一致）。同时跑 ibrnet 与 expert 作参照。
     预期（诊断报告实测）：flat ≈ 0.524、ibrnet ≈ 0.669、expert ≈ 0.480（AUC）。
     通过条件：flat AUC ∈ [0.45, 0.60] 且三模型均能跑通。
  2. spec：扫描 code/ 下所有 [ASSUMPTION A-XXX-n] 标记，核对每个 ID 都出现在
     reproducibility/SPEC.md 中（不允许假设只藏在代码注释里——指令执行约束）。
  3. leakage：对全部划分文件跑 p2_data.leakage_report（模块级/学生级不相交）。

用法：python p2_validate.py [--output ../results]
"""
import argparse
import glob
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import p2_exp
from p2_data import FEATURES, get_data, leakage_report, make_splits
from p2_infer import STATES


def smoke(outroot, verbose=True):
    """500 样本冒烟：flat / ibrnet / expert 三个模型，先验前向，无优化无校准。

    判据说明（重要）：诊断报告的冒烟数字是 **flat 的 accuracy 0.524**、ibrnet 的
    AUC 0.669、9 条专家表的 accuracy 0.480；该报告正文把 0.524 记成了 AUC，指令
    沿用为"预期 AUC≈0.52"。本实现按实际口径核对：flat acc≈0.524 且 flat AUC≈0.666
    （AUC 与 acc 在类别不均衡下差别很大，不能混用）。三条数字同时复现才算通过。
    """
    from p2_exp import get_ruleset, run_one
    from p2_flat import FlatBRB
    from p2_ibrnet import IBRNet
    from p2_metrics import classification_metrics

    df, X, y = get_data()
    rng = np.random.RandomState(0)
    idx = rng.permutation(len(y))[:500]
    Xs, ys = X[idx], y[idx]
    refs = {f: np.percentile(Xs[:, i], [10, 50, 90]) for i, f in enumerate(FEATURES)}
    results = {}

    # flat × llm（指令冒烟口径）
    rs = get_ruleset("llm", 42)
    flat = FlatBRB(rs.flat_rules(), refs, np.repeat(np.arange(4), 27),
                   delta0=rs.delta_vector())
    b, _, w = flat.forward(Xs)
    m = classification_metrics(ys, b.numpy())
    results["flat_llm"] = m
    if verbose:
        print(f"[smoke] flat  × llm    : acc={m['acc']:.4f} macroF1={m['macroF1']:.4f} "
              f"AUC={m['auc']:.4f} (诊断: acc 0.524 / AUC 0.666)", flush=True)

    # ibrnet × llm（参照）
    ibr = IBRNet(rs, refs, gamma=0.0)
    membs = ibr.memberships(Xs)
    bel, ign, gb, acts = ibr.forward(membs)
    m = classification_metrics(ys, bel.numpy())
    results["ibrnet_llm"] = m
    if verbose:
        print(f"[smoke] ibrnet× llm    : acc={m['acc']:.4f} macroF1={m['macroF1']:.4f} "
              f"AUC={m['auc']:.4f} (诊断: AUC 0.669)", flush=True)

    # expert 9 条（参照）
    rs_e = get_ruleset("expert", 42)
    flat9 = FlatBRB(rs_e.baseline, refs, None)
    b9, _, _ = flat9.forward(Xs)
    m = classification_metrics(ys, b9.numpy())
    results["expert"] = m
    if verbose:
        print(f"[smoke] expert(9条)    : acc={m['acc']:.4f} macroF1={m['macroF1']:.4f} "
              f"AUC={m['auc']:.4f} (诊断: acc 0.480)", flush=True)

    # 一次完整 run_one 管线（含落盘）验证 CLI 路径（把子集注入缓存，保证同口径）
    import p2_exp
    p2_exp._DF_CACHE.clear()
    p2_exp._DF_CACHE.update(df=df.iloc[idx].reset_index(drop=True), X=Xs, y=ys)
    row = run_one({"stage": "smoke", "tag": "smoke_flat_llm_inline_s0_f0",
                   "arch": "flat", "rules": "llm", "optim": "none", "calibrate": "none",
                   "split": "inline", "seed": 0, "fold": 0, "lam": None,
                   "refs_mode": "train", "bootstrap": 100}, outroot, verbose=False)
    if verbose:
        print(f"[smoke] run_one 管线落盘: acc={row['acc']:.4f} AUC={row['auc']:.4f} "
              f"-> {os.path.join(outroot, 'smoke', 'smoke_flat_llm_inline_s0_f0')}",
              flush=True)

    checks = {
        "flat_acc≈0.524": abs(results["flat_llm"]["acc"] - 0.524) <= 0.02,
        "flat_auc≈0.666": abs(results["flat_llm"]["auc"] - 0.666) <= 0.02,
        "ibrnet_auc≈0.669": abs(results["ibrnet_llm"]["auc"] - 0.669) <= 0.02,
        "expert_acc≈0.480": abs(results["expert"]["acc"] - 0.480) <= 0.02,
        "run_one≡flat": abs(row["acc"] - results["flat_llm"]["acc"]) < 1e-6,
    }
    ok = all(checks.values())
    if verbose:
        print(f"[smoke] 判据: {checks}")
        print(f"[smoke] 通过条件（复现诊断报告三个数字 + 管线一致）: "
              f"{'PASS' if ok else 'FAIL'}", flush=True)
    return ok, results


def spec_check(verbose=True):
    """扫描 [ASSUMPTION A-XXX-n] 标记并核对 SPEC.md 覆盖。"""
    ids = set()
    for path in glob.glob(os.path.join(HERE, "p2_*.py")):
        for m in re.finditer(r"\[ASSUMPTION (A-[A-Z]+-\d+)\]", open(path, encoding="utf-8").read()):
            ids.add(m.group(1))
    spec_path = os.path.join(HERE, "..", "reproducibility", "SPEC.md")
    covered = set()
    if os.path.exists(spec_path):
        txt = open(spec_path, encoding="utf-8").read()
        covered = {i for i in ids if i in txt}
    missing = sorted(ids - covered)
    if verbose:
        print(f"[spec] 代码中 [ASSUMPTION] 标记 {len(ids)} 个: {sorted(ids)}")
        if os.path.exists(spec_path):
            print(f"[spec] SPEC.md 覆盖 {len(covered)}/{len(ids)}"
                  + (f"；缺失: {missing}" if missing else "；全覆盖 PASS"))
        else:
            print("[spec] reproducibility/SPEC.md 不存在（阶段十生成后复查）")
    return (not missing) if os.path.exists(spec_path) else False, sorted(ids)


def leakage_check(verbose=True):
    """对 data/ 下所有划分文件跑泄漏自检。"""
    all_ok = True
    import gzip
    paths = glob.glob(os.path.join(HERE, "..", "data", "p2_data_splits_*.json"))
    paths += [g[:-3] for g in glob.glob(os.path.join(HERE, "..", "data", "p2_data_splits_*.json.gz"))]
    for path in sorted(paths):
        import json
        if path.endswith(".gz"):
            payload = json.load(gzip.open(path, "rt", encoding="utf-8"))
        else:
            payload = json.load(open(path, encoding="utf-8"))
        df, _, _ = get_data()
        ok, lines = leakage_report(df, payload["splits"], payload.get("mode"))
        if verbose:
            print(f"[leak] {os.path.basename(path)}: {'PASS' if ok else 'FAIL'}")
            for l in lines:
                print(l)
        all_ok = all_ok and ok
    return all_ok


def main():
    ap = argparse.ArgumentParser(description="paper2 验证层")
    ap.add_argument("--output", default=os.path.join(HERE, "..", "results"))
    ap.add_argument("--skip-smoke", action="store_true")
    args = ap.parse_args()
    ok_all = True
    if not args.skip_smoke:
        ok, _ = smoke(args.output)
        ok_all = ok_all and ok
    ok, _ = spec_check()
    ok_all = ok_all and ok
    ok = leakage_check()
    ok_all = ok_all and ok
    print(f"[validate] 总结: {'ALL PASS' if ok_all else '存在未通过项（见上）'}", flush=True)
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
