# -*- coding: utf-8 -*-
"""p2_ref_autofill_pass2.py — 对 pass1 未匹配的条目用「仅标题」再查一轮 Crossref。
只更新 results/v5_ref_autofill.json 与 manuscript/REFERENCE_AUTOFILL.md；采纳规则不变。
"""
import difflib
import json
import os
import re
import time
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
UA = {"User-Agent": "paper2-refcheck/1.0 (mailto:author@example.org)"}


def norm(s):
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def http_get(url, timeout=25):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


path = os.path.join(ROOT, "results", "v5_ref_autofill.json")
results = json.load(open(path))

for r in results:
    if "未匹配" not in r.get("final", ""):
        continue
    title = r["title"]
    q = urllib.parse.urlencode({"query.bibliographic": title, "rows": "5",
                                "select": "DOI,title,author,container-title,issued,type"})
    url = "https://api.crossref.org/works?" + q
    try:
        items = http_get(url)["message"]["items"]
    except Exception as ex:
        r["final"] = "网络不可用，需人工查"
        print("E%-2d network fail" % r["n"])
        continue
    best, best_sim = None, 0.0
    for it in items:
        cr_title = (it.get("title") or [""])[0]
        sim = difflib.SequenceMatcher(None, norm(title), norm(cr_title)).ratio()
        if sim > best_sim:
            best, best_sim = it, sim
    if best and best_sim > 0.9:
        r.update(crossref_doi=best["DOI"], sim=round(best_sim, 3),
                 crossref_title=(best.get("title") or [""])[0],
                 crossref_venue=(best.get("container-title") or [""])[0],
                 final="已自动填充（pass2 仅标题查询）")
        print("E%-2d MATCH(pass2) sim=%.3f %s" % (r["n"], best_sim, best["DOI"]))
    else:
        r["final"] = "Crossref 未匹配，需人工查"
        print("E%-2d still no match (best %.3f)" % (r["n"], best_sim))
    time.sleep(0.8)

json.dump(results, open(path, "w"), ensure_ascii=False, indent=1)
filled = sum(1 for x in results if x.get("final", "").startswith("已自动填充"))
verified = sum(1 for x in results if "DOI 已验证" in x.get("final", ""))
nomatch = sum(1 for x in results if "未匹配" in x.get("final", ""))
print("pass2 后：自动填充 %d / 验证 %d / 未匹配 %d" % (filled, verified, nomatch))
