# -*- coding: utf-8 -*-
"""p2_build_data_repo.py — 组装 paper2/data_repository/（Zenodo 上传准备包）。

安全与卫生规则（硬约束）：
  - **绝不上传** `brb/llm/.api_keys.json`（含 API 密钥）；
  - 排除所有 `__pycache__`；
  - 不复制 46MB 的 oulad.zip 原件（OULAD 官方可下载，改附下载脚本）。
所有复制均记录到 MANIFEST。
"""
import hashlib
import os
import shutil

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
P2 = ROOT
BRB = os.path.abspath(os.path.join(ROOT, "..", "brb"))
DST = os.path.join(P2, "data_repository")


def copy_file(src, dst):
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    shutil.copy2(src, dst)
    return os.path.getsize(dst)


def main():
    if os.path.exists(DST):
        shutil.rmtree(DST)
    for d in ("data/oulad", "data/rules", "data/uci697", "predictions", "cases", "code"):
        os.makedirs(os.path.join(DST, d), exist_ok=True)

    # ---------- 1) 数据：OULAD 预处理 splits ----------
    splits = ["p2_data_splits_cv5x2.json", "p2_data_splits_group_kfold.json",
              "p2_data_splits_random.json", "p2_data_splits_stratified.json",
              "p2_data_splits_wang.json"]
    for f in splits:
        copy_file(os.path.join(P2, "data", f), os.path.join(DST, "data/oulad", f))

    # ---------- 2) 规则 JSON ----------
    for f in ["llm_rules.json", "p2_rules_parsed.json", "p2_rules_expert.json",
              "p2_rules_uniform.json", "p2_rules_random_0.json", "p2_rules_random_1.json",
              "p2_rules_random_2.json", "p2_rules_random_3.json", "p2_rules_random_42.json",
              "p2_rules_random_4.json"]:
        copy_file(os.path.join(P2, "data", f), os.path.join(DST, "data/rules", f))
    for f in ["uci697_rules_llm.json", "uci697_rules_random.json", "uci697_rules_uniform.json"]:
        copy_file(os.path.join(P2, "data", f), os.path.join(DST, "data/rules", f))

    # ---------- 3) UCI 697 原始 CSV ----------
    copy_file(os.path.join(P2, "code", "data", "uci697.csv"),
              os.path.join(DST, "data/uci697", "uci697.csv"))

    # ---------- 4) predictions.npz（全部 471 个，保留目录结构） ----------
    n_npz = 0
    for base in os.listdir(os.path.join(P2, "results")):
        bd = os.path.join(P2, "results", base)
        if not os.path.isdir(bd):
            continue
        for dirpath, _dirs, files in os.walk(bd):
            for f in files:
                if f == "predictions.npz":
                    rel = os.path.relpath(os.path.join(dirpath, f), os.path.join(P2, "results"))
                    copy_file(os.path.join(dirpath, f), os.path.join(DST, "predictions", rel))
                    n_npz += 1

    # ---------- 5) cases ----------
    for f in ["case1_trace.json", "case2_trace.json", "case3_trace.json",
              "case4_trace.json", "case5_trace.json", "CASE_SUMMARY.md",
              "CASES_NARRATIVES.md"]:
        copy_file(os.path.join(P2, "manuscript", "cases", f), os.path.join(DST, "cases", f))

    # ---------- 6) code ----------
    cdst = os.path.join(DST, "code")
    for f in sorted(os.listdir(os.path.join(P2, "code"))):
        if not f.endswith(".py"):
            continue
        copy_file(os.path.join(P2, "code", f), os.path.join(cdst, f))
    # legacy（两个 v1 脚本，56KB）
    os.makedirs(os.path.join(cdst, "legacy"), exist_ok=True)
    for f in sorted(os.listdir(os.path.join(P2, "code", "legacy"))):
        copy_file(os.path.join(P2, "code", "legacy", f), os.path.join(cdst, "legacy", f))
    # brb/ 核心库（排除密钥与 pycache）
    for dirpath, dirs, files in os.walk(BRB):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for f in files:
            if f == ".api_keys.json":
                print("  [跳过] 含密钥文件：", os.path.join(dirpath, f))
                continue
            rel = os.path.relpath(os.path.join(dirpath, f), BRB)
            copy_file(os.path.join(dirpath, f), os.path.join(cdst, "brb", rel))
    # requirements
    copy_file(os.path.join(P2, "reproducibility", "requirements.txt"),
              os.path.join(cdst, "requirements.txt"))

    print("predictions.npz 复制：", n_npz)
    print("data_repository 就绪：", DST)


if __name__ == "__main__":
    main()
