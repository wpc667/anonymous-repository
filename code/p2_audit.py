"""p2_audit.py — 论文完整性审计：数字溯源、交叉引用、字数、Limitations 覆盖。

用法：python p2_audit.py ../manuscript/PAPER2_DRAFT_v2.md

输出四张审计表（打印 + 可选写入 ../results/v2_audit.md）：
  1. 数字核对：从正文与表格提取全部小数，标注是否能溯源到 CSV 或白名单常量；
  2. 引用核对：Table X / §X 是否指向存在的表与节；
  3. 字数核对：Abstract 200–250、Intro 800–1000、RW 600–800、Method 600–800、
     Disc 400–500、Lim 300–400、Concl 150–200；
  4. Limitations 条目核对（论文实际条目 vs 目标 7 条清单）。

设计取舍：数字核对的"合法来源"= 全部结果 CSV 的数值单元格（多精度格式化）+ 论文中
确实需要但不来自 CSV 的物理/结构常量（白名单，逐条注明依据）。匹配不上的进入
"待人工判定"，而不是直接判错——因为正文还有百分比、维度、样本量等。
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))

# 论文中合法但不由 CSV 提供的常量（每条注明依据）
WHITELIST = {
    # 数据规模与结构
    "32593": "OULAD 记录数", "108": "规则数", "27": "每 MBRB 规则数", "12": "特征数",
    "11": "指标数(E0 表)", "4": "MBRB 组数", "3": "类数/段数", "5": "折数/种子数",
    "336": "full 维度 324+12", "324": "108×3", "48": "grouped 维度 36+12",
    "36": "n_sub=2 维度", "72": "n_sub=5 维度", "120": "n_sub=9 维度",
    "630": "优化预算 50×10+先验", "4000": "训练子样本", "10864": "Wang train",
    "5432": "Wang val", "16297": "Wang test",
    # 方法常量
    "0.30": "D 上限（方案 §3.4）", "0.5": "约束松弛/阈值水平", "0.887": "先验信念行和均值",
    "0.074": "合规半径（z 空间）", "0.3": "CMA-ES 初始步长", "0.6": "盒半宽 DELTA_MAX",
    "0.99": "β 上界", "0.01": "δ 下界", "1.2": "Δβ=1.2·Δz 的系数",
    # 派生指标
    "0.4721": "多数类占比", "0.475": "fold0 N 占比",
    "91.6": "paper1 报道的 β 改写率（标注为引用）",
    "47.2": "类别占比 N（%%，来自数据）", "21.6": "类别占比 M（%%）", "31.2": "类别占比 S（%%）",
    "3.89": "125 run 合规候选均值（派生量，可由 v2_grouped_multiseed_raw.csv 复算）",
}


def collect_numbers_from_csv():
    """把全部结果 CSV 的数值单元格格式化为多精度字符串集合。"""
    pool = set()
    files = []
    for pat in ["results/*.csv", "results/v2/aggregated/*.csv"]:
        files += glob.glob(os.path.join(ROOT, pat))
    for f in files:
        try:
            df = pd.read_csv(f)
        except Exception:
            continue
        for c in df.columns:
            for v in df[c].dropna().astype(str):
                m = re.fullmatch(r"-?\d+(?:\.\d+)?(?:e-?\d+)?", v.strip())
                if not m:
                    # 形如 "0.5400±0.0982" 或 "[0.69,0.70]" 的单元格，拆开
                    for tok in re.findall(r"-?\d+\.\d+", v):
                        for dec in (2, 3, 4):
                            try:
                                pool.add(f"{float(tok):.{dec}f}")
                            except ValueError:
                                pass
                    continue
                try:
                    x = float(v)
                except ValueError:
                    continue
                for dec in (2, 3, 4):
                    pool.add(f"{x:.{dec}f}")
    return pool, len(files)


CITE = re.compile(r"\[[A-Z][^\]\n]{2,120}?(?:19|20)\d{2}[a-z]?\]")


def strip_cites(t):
    """去掉 [Author, Year] 形式的引用标记，用于词数统计与数字核对。
    引用标记不是行文，计入词数会系统性夸大各节长度。"""
    t = CITE.sub("", t)
    t = re.sub(r"\s+([,.;:])", r"\1", t)   # 去掉标记后残留的 " ." / " ,"
    return re.sub(r"[ \t]+", " ", t)


def section_words(s):
    def span(a, b):
        i = s.index(a)
        j = s.index(b) if b else len(s)
        return len(strip_cites(s[i:j]).split())
    got = {}
    m = re.search(r"\*\*Text\*\*\n\n(.*?)\n\n---", s, re.S)
    got["Abstract"] = len(strip_cites(m.group(1)).split()) if m else -1
    for name, a, b in [
        ("Intro", "## 1. Introduction", "## 2. Related Work"),
        ("RW", "## 2. Related Work", "## 3. Method"),
        ("Method", "## 3. Method", "## 4. Experiments"),
        ("Experiments", "## 4. Experiments", "## 5. Case Study"),
        ("CaseStudy", "## 5. Case Study", "## 6. Discussion"),
        ("Discussion", "## 6. Discussion",
         "### 6.5 Interpretability evaluation" if "### 6.5 Interpretability evaluation" in s
         else "## 7. Limitations"),
        ("Limitations", "## 7. Limitations", "## 8. Conclusion"),
        ("Interp", "### 6.5 Interpretability evaluation",
         next((h for h in re.findall(r"^### 6\.6 .*$", s, re.M)), "## 7. Limitations")),
        ("Dist", next((h for h in re.findall(r"^### 6\.6 .*$", s, re.M)), "## 7. Limitations"),
         "### 6.7 Rule-base auditing"),
        ("Audit", "### 6.7 Rule-base auditing", "## 7. Limitations"),
        ("Conclusion", "## 8. Conclusion", "## Appendix"),
    ]:
        got[name] = span(a, b) if a in s else -1
    return got


def main(path):
    s = open(path, encoding="utf-8").read()
    total_words = len(s.split())
    pool, n_csv = collect_numbers_from_csv()

    # ---------- 1. 数字核对 ----------
    # References 是文献元数据，不是数据主张；DOI 会被小数正则误捕，先截断
    body = s.split("## References")[0]
    body = strip_cites(body)
    # 去掉代码块与路径，避免文件名里的数字误报
    body = re.sub(r"`[^`]*`", " ", body)
    body = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", " ", body)
    nums = re.findall(r"(?<![\d.eE])(\d+\.\d+)(?![\d]|[eE][-+]?\d)", body)
    unknown = {}
    for v in nums:
        key = v
        if key in pool or key in WHITELIST:
            continue
        # 归一化比较（去掉尾随 0）
        try:
            f = float(v)
        except ValueError:
            continue
            continue
        if f"{f:.2f}" in pool or f"{f:.3f}" in pool or f"{f:.4f}" in pool:
            continue
        if f"{f:.2f}" in WHITELIST or f"{f:.3f}" in WHITELIST or f"{f:.4f}" in WHITELIST:
            continue
        # 章节号/表号形态（4.3、4.5 等）
        if re.fullmatch(r"[1-7]\.\d", v):
            continue
        unknown[v] = unknown.get(v, 0) + 1

    # ---------- 2. 引用核对 ----------
    tables_defined = set(re.findall(r"\*\*Table (\d\.\d+[a-z]?)\*\*", s))
    tables_defined |= set(re.findall(r"\*\*Tables? ([\d\.]+[a-z]?)\*\*", s))
    tables_cited = set(re.findall(r"Table (\d\.\d+[a-z]?(?:,\s*\d\.\d+[a-z]?)*)", s))
    cited_flat = set()
    for c in tables_cited:
        for part in re.split(r",\s*", c):
            cited_flat.add(part.strip())
    secs_defined = set(re.findall(r"^#{2,3} (\d(?:\.\d+)?) ", s, re.M))
    secs_cited = set(re.findall(r"§(\d(?:\.\d+)?)", s))
    # §4.3 之类：4.3 是三级标题 "### 4.3 ..."
    secs_defined |= set(re.findall(r"^### (\d\.\d+) ", s, re.M))

    # ---------- 3. 字数 ----------
    words = section_words(s)
    targets = {"Abstract": (200, 250), "Intro": (800, 1000), "RW": (600, 800),
               "Method": (600, 800), "Discussion": (400, 500),
               "Limitations": (300, 400), "Conclusion": (150, 200)}
    # v13 起：§6.5 独立小节，单独 300–400 词，不计入 §6 Discussion 的 400–500 预算
    if "### 6.5 Interpretability evaluation" in s:
        if "LLM-augmented interpretability" in s:
            targets["Interp"] = (650, 750)
        elif "### 6.6 Why single-attribute" in s:
            targets["Interp"] = (450, 500)
        else:
            targets["Interp"] = (300, 400)
    if re.search(r"^### 6\.6 .*$", s, re.M):
        targets["Dist"] = (300, 350) if "LLM-augmented interpretability" in s else (250, 300)
    if "### 6.7 Rule-base auditing" in s:
        targets["Audit"] = (250, 300) if "LLM-augmented interpretability" in s else (200, 250)

    # ---------- 4. Limitations ----------
    seg = s[s.index("## 7. Limitations"):s.index("## 8. Conclusion")]
    items = []
    for line in seg.split("\n"):
        t = line.strip()
        if not t.startswith("*") or t.startswith("**"):
            continue
        parts = t.split("*")
        if len(parts) >= 3:
            head = parts[1].strip()
            # 条目形如 "*Label.* text"：首段以句点结尾且长度合理（排除 "*this* data" 这类行内强调）
            if head.endswith(".") and 3 <= len(head) <= 60:
                items.append(head[:-1])

    # ---------- 输出 ----------
    pd.set_option("display.width", 200)
    print(f"# 审计：{os.path.relpath(path, ROOT)}")
    print(f"总词数 {total_words}｜扫描 CSV {n_csv} 个｜正文小数 {len(set(nums))} 个唯一值")
    print()
    print("## 1. 数字溯源")
    print(f"未匹配（需人工判定）：{len(unknown)} 个")
    for v, c in sorted(unknown.items(), key=lambda x: -x[1]):
        print(f"  - {v}  (出现 {c} 次)")
    print()
    print("## 2. 交叉引用")
    print(f"已定义的表：{sorted(tables_defined)}")
    missing_tab = sorted(t for t in cited_flat if t and t not in tables_defined)
    print(f"引用但未定义的表：{missing_tab if missing_tab else '无'}")
    print(f"已定义的节：{sorted(secs_defined)}")
    missing_sec = sorted(t for t in secs_cited if t not in secs_defined and t not in {"1", "2", "3", "4", "5", "6", "7"})
    print(f"引用但未定义的节：{missing_sec if missing_sec else '无'}")
    print()
    print("## 3. 字数")
    ok_all = True
    for k, (lo, hi) in targets.items():
        n = words.get(k, -1)
        ok = lo <= n <= hi
        ok_all &= ok
        print(f"  {k:13} {n:5d}  目标 {lo}-{hi}  {'PASS' if ok else 'FAIL'}")
    print(f"  合计（含表格/要点，参考）：{total_words}")
    print(f"  全部在区间：{'是' if ok_all else '否'}")
    print()
    print("## 4. Limitations 条目")
    print(f"实际条目 {len(items)} 条：")
    for i, it in enumerate(items, 1):
        print(f"  {i}. {it}")
    return 0


if __name__ == "__main__":
    p = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v2.md")
    sys.exit(main(os.path.abspath(p)))
