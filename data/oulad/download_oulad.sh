#!/usr/bin/env bash
# download_oulad.sh — 下载 OULAD 原始数据（官方 DOI：10.6084/m9.figshare.5081998）
#
# 用法：bash download_oulad.sh [目标目录]
# 默认目标目录：../../data/oulad（即 brb_repro/data/oulad/）
#
# 说明：论文只使用重新派生的特征（code/p2_data.py），本脚本仅为完整复现提供原始件。
#       本仓库已包含派生结果 p2_data_splits_*.json，不跑本脚本也能复现全部论文数字。

set -euo pipefail

TARGET="${1:-../../data/oulad}"
URL="https://doi.org/10.6084/m9.figshare.5081998"
ZIP="oulad.zip"

mkdir -p "$TARGET"
cd "$TARGET"

echo "[1/3] 目标目录：$(pwd)"
echo "[2/3] 请从以下官方地址下载 OULAD（约 47 MB）："
echo "      $URL"
echo "      或：https://analyse.kmi.open.ac.uk/open_dataset"
echo
echo "      将下载得到的 oulad.zip 放在：$(pwd)/$ZIP"
echo

if [ ! -f "$ZIP" ]; then
    echo "[3/3] 未找到 $ZIP —— 请先手动下载后重跑本脚本解压。"
    exit 1
fi

echo "[3/3] 解压 $ZIP ..."
unzip -o "$ZIP"

REQUIRED="studentInfo.csv studentVle.csv vle.csv assessments.csv studentAssessment.csv"
MISSING=0
for f in $REQUIRED; do
    if [ ! -f "$f" ]; then
        echo "  ✗ 缺失：$f"
        MISSING=1
    else
        echo "  ✓ $f  ($(wc -l < "$f") 行)"
    fi
done

if [ "$MISSING" -eq 1 ]; then
    echo "解压后仍有文件缺失，请检查 zip 内容。"
    exit 1
fi

echo "完成：OULAD 原始数据就绪。"
echo "下一步：cd ../../code && python p2_data.py"
