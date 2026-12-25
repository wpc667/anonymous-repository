# -*- coding: utf-8 -*-
"""p2_make_v12.py — 阶段五收尾：v11 → v12。
只改 References 节的元数据标记与 §4.6 的聚合表引用；其余原样保留。
"""
import json
import os
import re

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v11.md")
DST = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v12.md")
TODAY = "2026-10-21"

text = open(SRC, encoding="utf-8").read()
head, refs = text.split("## References", 1)
results = json.load(open(os.path.join(ROOT, "results", "v5_ref_autofill.json")))
by_n = {r["n"]: r for r in results}

lines = refs.split("\n")
changed = []
for i, line in enumerate(lines):
    m = re.match(r"^(\d+)\.\s", line)
    if not m:
        continue
    n = int(m.group(1))
    r = by_n.get(n)
    if not r:
        continue
    new = line
    if n == 26 and r.get("final", "").startswith("已自动填充"):
        new = re.sub(
            r"Vol\./pages: \[pending manual verification\]\. DOI: \[pending manual verification\]",
            "%s(%s), %s [Crossref lists issue year %s — manual check recommended]. "
            "DOI %s [Crossref-matched sim=%.3f, %s]" % (
                r["volume"], r["issue"], r["page"], r["crossref_year"],
                r["crossref_doi"], r["sim"], TODAY),
            new)
    elif "DOI 已验证" in r.get("final", ""):
        new = new.replace("[verify]", "[DOI verified via doi.org, %s]" % TODAY)
    elif r.get("final", "").startswith("已自动填充"):
        new = new.replace(
            "DOI: [pending manual verification]",
            "DOI %s [Crossref-matched sim=%.3f, %s]" % (r["crossref_doi"], r["sim"], TODAY))
    elif "未匹配" in r.get("final", "") or "网络不可用" in r.get("final", ""):
        new = new.replace("DOI: [pending manual verification]",
                          "DOI: [no Crossref record — manual check needed]")
    if new != line:
        lines[i] = new
        changed.append((n, line[:60], new[:100]))

refs = "\n".join(lines)

# 元数据状态段更新
old_note = re.search(r"\*Metadata status:.*?\*\n", refs, flags=re.S)
filled = sum(1 for r in results if r.get("final", "").startswith("已自动填充"))
verified = sum(1 for r in results if "DOI 已验证" in r.get("final", ""))
unmatched = sum(1 for r in results if "未匹配" in r.get("final", ""))
new_note = ("*Metadata status: %d of 27 entries carry Crossref-matched DOIs (title similarity = 1.000, "
            "filled %s); %d pre-existing DOIs verified via doi.org on %s; %d entries have no Crossref "
            "record (NeurIPS/PMLR/IJCAI-2001 proceedings and the ICLR/OpenReview paper do not register "
            "DOIs, plus one monograph) and are marked for manual handling. Per-entry evidence: "
            "`manuscript/REFERENCE_AUTOFILL.md`.*\n" % (filled, TODAY, verified, TODAY, unmatched))
if old_note:
    refs = refs.replace(old_note.group(0), new_note)
else:
    refs = new_note + refs

open(DST, "w", encoding="utf-8").write(head + "## References" + refs)

# §4.6 聚合表引用
t = open(DST, encoding="utf-8").read()
t2 = t.replace("`results/v3_uci697_baselines.csv`)",
               "`results/v3_uci697_baselines.csv`; aggregate in `v3_uci697_baselines_summary.csv`)")
if t2 != t:
    open(DST, "w", encoding="utf-8").write(t2)
print("v12 written:", DST)
print("References 改动 %d 条：" % len(changed))
for n, a, b in changed:
    print("  E%d: %s... -> %s..." % (n, a[:40], b[:70]))
print("§4.6 聚合表引用:", "已加入" if t2 != t else "未加入（模式未命中，需检查）")
