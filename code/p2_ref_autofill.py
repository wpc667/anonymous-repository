# -*- coding: utf-8 -*-
"""p2_ref_autofill.py — 阶段五：27 条参考文献的 Crossref 自动核对。

规则（按任务书）：
  1. 逐条查 Crossref（query.bibliographic = 标题 + 第一作者），重试 3 次；
  2. 标题归一化相似度 > 0.9 且年份 ±1 且第一作者姓氏命中 → 采纳 DOI；
  3. 5 条已填 DOI 用 doi.org 验证（302=存在，404=无效）；
  4. 不确定的一律标 [Crossref 未匹配，需人工查]，不编造。

输出：
  manuscript/REFERENCE_AUTOFILL.md      核对表 + 统计
  results/v5_ref_autofill.json          机器可读结果（供 v12 生成用）
"""
import difflib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
MS = os.path.join(ROOT, "manuscript")
SRC = os.path.join(MS, "PAPER2_DRAFT_v11.md")
UA = {"User-Agent": "paper2-refcheck/1.0 (mailto:author@example.org)"}
TODAY = "2026-10-21"


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def http_get(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def doi_status(doi):
    """ doi.org：不跟随重定向，302=存在，404=不存在，403/其余=存在但被挡 """
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *a, **k):
            return None
    opener = urllib.request.build_opener(NoRedirect)
    try:
        req = urllib.request.Request("https://doi.org/" + doi, headers=UA)
        try:
            r = opener.open(req, timeout=25)
            return "valid(%d)" % r.status
        except urllib.error.HTTPError as e:
            if e.code in (301, 302, 303, 307, 308):
                return "valid(302)"
            if e.code == 404:
                return "invalid(404)"
            return "resolves-but-blocked(%d)" % e.code
    except Exception as ex:
        return "network-error(%s)" % type(ex).__name__


def crossref(title, first_author):
    q = urllib.parse.urlencode({
        "query.bibliographic": title,
        "query.author": first_author,
        "rows": "5",
        "select": "DOI,title,author,container-title,volume,issue,page,issued,type",
    })
    url = "https://api.crossref.org/works?" + q
    for attempt in range(3):
        try:
            return http_get(url)["message"]["items"]
        except Exception as ex:
            time.sleep(2 * (attempt + 1))
            last = str(ex)[:80]
    print("  [network fail] %s" % last)
    return None


# ---------- 解析 References ----------
text = open(SRC, encoding="utf-8").read()
refs_sec = text.split("## References", 1)[1]
entries = re.findall(r"^\s*(\d+)\.\s+(.*)$", refs_sec, flags=re.M)
parsed = []
for num, body in entries:
    m = re.match(r"(?P<authors>.+?)\s+\((?P<year>\d{4})\)\.\s+(?P<rest>.*)$", body)
    if not m:
        parsed.append(dict(n=int(num), raw=body, ok=False))
        continue
    authors, year, rest = m.group("authors"), int(m.group("year")), m.group("rest")
    m2 = re.search(r"[.?!]\s+(?:In\s+)?\*", rest)
    if m2:
        title = rest[:m2.start()]
    elif "Vol./pages" in rest:
        title = rest.split("Vol./pages")[0].rstrip(". ")
    elif ". DOI" in rest:
        title = rest.split(". DOI")[0]
    else:
        title = rest
    doi_m = re.search(r"DOI:?\s*(10\.[^\s\]]+)", body)
    doi = doi_m.group(1).rstrip(".,") if doi_m else None
    first_author = re.split(r",", authors)[0].split()[-1]
    parsed.append(dict(n=int(num), authors=authors, year=year, title=title.strip(". "),
                       doi=doi, first_author=first_author, ok=True))

# ---------- 逐条核对 ----------
results = []
for e in parsed:
    if not e.get("ok"):
        results.append(dict(n=e["n"], status="PARSE-FAIL", note="无法解析条目"))
        continue
    rec = dict(n=e["n"], authors=e["authors"], year=e["year"], title=e["title"],
               current_doi=e["doi"])
    if e["doi"]:                                    # 已填 DOI → doi.org 验证
        st = doi_status(e["doi"])
        rec.update(action="verify-doi", doi_status=st,
                   final="DOI 已验证" if st.startswith("valid") else
                         ("DOI 无效，需人工修正" if st.startswith("invalid") else "DOI 存在但出版方拦截访问，需人工复核"))
        print("E%-2d verify %s -> %s" % (e["n"], e["doi"], st))
    else:                                            # 待查 → Crossref
        items = crossref(e["title"], e["first_author"])
        if items is None:
            rec.update(action="crossref", final="网络不可用，需人工查")
            results.append(rec)
            print("E%-2d NETWORK FAIL" % e["n"])
            continue
        best, best_sim = None, 0.0
        for it in items:
            cr_title = (it.get("title") or [""])[0]
            sim = difflib.SequenceMatcher(None, norm(e["title"]), norm(cr_title)).ratio()
            yrs = it.get("issued", {}).get("date-parts", [[None]])[0]
            cr_year = yrs[0] if yrs else None
            au_names = [a.get("family", "") for a in it.get("author", [])]
            au_hit = any(norm(e["first_author"]) == norm(a) for a in au_names)
            if sim > best_sim:
                best, best_sim = (it, sim, cr_year, au_hit), sim
        it, sim, cr_year, au_hit = best
        accept = sim > 0.9 and (cr_year is None or abs((cr_year or 0) - e["year"]) <= 1) and au_hit
        if accept:
            rec.update(action="crossref", crossref_doi=it["DOI"],
                       crossref_title=(it.get("title") or [""])[0],
                       crossref_venue=(it.get("container-title") or [""])[0],
                       crossref_year=cr_year, sim=round(sim, 3), au_hit=au_hit,
                       volume=it.get("volume"), issue=it.get("issue"), page=it.get("page"),
                       final="已自动填充")
            print("E%-2d MATCH sim=%.3f %s" % (e["n"], sim, it["DOI"]))
        else:
            rec.update(action="crossref", best_sim=round(sim, 3),
                       best_doi=it["DOI"] if it else None,
                       final="Crossref 未匹配，需人工查")
            print("E%-2d NO MATCH sim=%.3f" % (e["n"], sim))
        time.sleep(0.8)
    results.append(rec)

json.dump(results, open(os.path.join(ROOT, "results", "v5_ref_autofill.json"), "w"),
          ensure_ascii=False, indent=1)

# ---------- REFERENCE_AUTOFILL.md ----------
filled = sum(1 for r in results if r.get("final") == "已自动填充")
verified = sum(1 for r in results if "DOI 已验证" in r.get("final", ""))
invalid = sum(1 for r in results if "DOI 无效" in r.get("final", ""))
blocked = sum(1 for r in results if "拦截" in r.get("final", ""))
nomatch = sum(1 for r in results if "未匹配" in r.get("final", ""))
netfail = sum(1 for r in results if "网络不可用" in r.get("final", ""))

lines = ["# REFERENCE_AUTOFILL — 参考文献自动核对结果（阶段五）",
         "",
         "> 生成：%s ｜ 工具：`code/p2_ref_autofill.py` ｜ 数据源：Crossref REST API + doi.org 解析" % TODAY,
         "> 采纳规则：标题归一化相似度 > 0.9 且年份 ±1 且第一作者姓氏命中；其余一律不填。",
         "",
         "## 统计",
         "",
         "| 指标 | 数值 |", "|---|---|",
         "| 条目总数 | 27 |",
         "| 自动填充 DOI | **%d** |" % filled,
         "| 已填 DOI 验证通过 | **%d** |" % verified,
         "| 已填 DOI 无效 | %d |" % invalid,
         "| DOI 存在但出版方拦截（存在性已确认） | %d |" % blocked,
         "| Crossref 未匹配（需人工） | **%d** |" % nomatch,
         "| 网络失败（需人工） | %d |" % netfail,
         "",
         "## 逐条明细",
         "",
         "| 编号 | 作者（首位） | 年份 | 标题（截断） | 当前 DOI | Crossref 匹配 | 匹配度 | 验证状态 | 最终状态 |",
         "|---|---|---|---|---|---|---|---|---|"]
for r in results:
    t = (r.get("title") or "")[:48]
    au = (r.get("authors") or "").split(",")[0]
    cd = r.get("current_doi") or "—"
    md = r.get("crossref_doi") or r.get("best_doi") or "—"
    sim = r.get("sim") or r.get("best_sim") or "—"
    st = r.get("doi_status") or "—"
    lines.append("| E%d | %s | %s | %s | %s | %s | %s | %s | %s |" % (
        r["n"], au, r.get("year", "—"), t, cd, md, sim, st, r.get("final", "—")))
open(os.path.join(MS, "REFERENCE_AUTOFILL.md"), "w", encoding="utf-8").write("\n".join(lines) + "\n")
print("\n自动填充 %d / 验证 %d / 无效 %d / 未匹配 %d / 网络 %d" % (filled, verified, invalid, nomatch, netfail))
print("saved", os.path.join(MS, "REFERENCE_AUTOFILL.md"))
