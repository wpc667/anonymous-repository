# -*- coding: utf-8 -*-
"""p2_eswa_convert.py — PAPER2_DRAFT_v21.md → ESWA elsarticle LaTeX 包。

输出 submission_package_eswa/：
  main.tex        elsarticle（preprint,12pt）+ booktabs + 编号引用
  references.bib  27 条 BibTeX（DOI/URL 完整，无 DOI 者用 url 字段）
  tables/*.tex    11 tables (booktabs)
  figures/*.pdf   5 张图（300 dpi 双栏宽）
  Highlights.md   3-5 条，每条 <= 85 字符
转换规则：标题/粗斜体/列表/管道表/引用 [Author, Year] -> \cite{key}；
希腊字母与数学符号转 LaTeX；代码 ticks -> \texttt。
"""
import os
import re

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
SRC = os.path.join(ROOT, "manuscript", "PAPER2_DRAFT_v22.md")
OUT = os.path.join(ROOT, "submission_package_eswa")

# ---------------------------------------------------------------- 引用映射
# 各表 tabular 在 \small 下的实测自然宽度（pt）；版心 \textwidth = 390pt，
# 竖排（sidewaystable）可用高度 \textheight = 548.5pt。
# 测量方法：probe 文档 \savebox{\probe}{\small <tabular>} 后 \typeout{\the\wd\probe}。
# 若稿件表格内容变化，必须重跑探针更新此表，否则缩放决策会失准。
WIDTH_PT = {
    "tab:4_2": 459.4, "tab:4_2b": 344.3, "tab:4_3a": 449.1, "tab:4_3b": 638.7,
    "tab:4_3d": 491.2, "tab:4_3e": 554.6, "tab:4_4": 621.9, "tab:4_5a": 478.3,
    "tab:4_5b": 483.3, "tab:4_6": 622.6, "tab:4_7": 368.2,
    "tab:a6": 576.2,    # §4.3 σ 对照表（母版无题）
    "tab:a13": 972.3,   # 附录 A artefact map（母版无题，含超长路径）
}

CITE_MAP = {
    "Yang et al., 2006": "yang2006rimer",
    "Yang et al., 2007": "yang2007opt",
    "Yang & Xu, 2013": "yang2013err",
    "Yang et al., 2020": "yang2020micro",
    "Zhou et al., 2010": "zhou2010online",
    "Shafer, 1976": "shafer1976",
    "Cao et al., 2021": "cao2021",
    "Saeed et al., 2021": "saeed2021",
    "Pan et al., 2023": "pan2023",
    "Rudin, 2019": "rudin2019",
    "Kumar et al., 2020": "kumar2020",
    "Jacovi & Goldberg, 2020": "jacovi2020",
    "Hansen & Ostermeier, 2001": "hansen2001",
    "Lundberg & Lee, 2017": "lundberg2017",
    "Lipton et al., 2014": "lipton2014",
    "Niculescu-Mizil & Caruana, 2005": "niculescu2005",
    "Kirkpatrick et al., 2017": "kirkpatrick2017",
    "Ribeiro et al., 2016": "ribeiro2016",
    "Ross et al., 2017": "ross2017",
    "Romero & Ventura, 2020": "romero2020",
    "Tomasevic et al., 2020": "tomasevic2020",
    "Kuzilek et al., 2017": "kuzilek2017",
    "Realinho et al., 2021": "realinho2021",
    "Dempster, 1967": "dempster1967",
    "Elkan, 2001": "elkan2001",
    "Guo et al., 2017": "guo2017",
    "Petroni et al., 2019": "petroni2019",
    "Wang et al., 2024": "wang2024",
}

GREEK = {
    "α": r"$\alpha$", "β": r"$\beta$", "γ": r"$\gamma$", "δ": r"$\delta$",
    "λ": r"$\lambda$", "τ": r"$\tau$", "ρ": r"$\rho$", "θ": r"$\theta$",
    "μ": r"$\mu$", "σ": r"$\sigma$", "Δ": r"$\Delta$", "ε": r"$\varepsilon$",
    "κ": r"$\kappa$", "Σ": r"$\Sigma$",
    "≤": r"$\le$", "≥": r"$\ge$", "±": r"$\pm$", "×": r"$\times$",
    "→": r"$\rightarrow$", "≈": r"$\approx$", "≠": r"$\neq$",
    "≡": r"$\equiv$", "∈": r"$\in$", "∑": r"$\sum$", "∏": r"$\prod$",
    "∧": r"$\wedge$", "‖": r"$\|$", "∞": r"$\infty$", "≫": r"$\gg$",
    "√": r"$\surd$", "·": r"$\cdot$",
    "−": "-", "–": "--", "—": "---", "§": r"$\S$",
    "′": r"$'$", "″": r"$''$",
}
SUP = {"⁰": r"$^0$", "¹": r"$^1$", "²": r"$^2$", "³": r"$^3$",
       "₀": r"$_0$", "₁": r"$_1$", "₂": r"$_2$"}
# 组合音符：X + U+0304 -> $\bar{X}$（δ̄ 等）
MACRON_BARE = {"α": r"\alpha", "β": r"\beta", "γ": r"\gamma",
               "δ": r"\delta", "λ": r"\lambda", "τ": r"\tau",
               "ρ": r"\rho", "θ": r"\theta", "μ": r"\mu",
               "σ": r"\sigma", "κ": r"\kappa", "ε": r"\varepsilon"}
COMBINING_MACRON = re.compile(r"([A-Za-zα-ωΑ-Ω])\u0304")
PH_OPEN, PH_CLOSE = "\x00", "\x01"


def esc_text(s):
    """组合音符 -> 占位符 -> 希腊/数学符号 -> 还原成完整 $...$ -> 转义（保护数学段）。"""
    s = COMBINING_MACRON.sub(
        lambda m: PH_OPEN + r"\bar{%s}" % MACRON_BARE.get(m.group(1), m.group(1)) + PH_CLOSE, s)
    s = s.replace("\u0304", "")
    for k, v in SUP.items():
        s = s.replace(k, v)
    for k, v in GREEK.items():
        s = s.replace(k, v)
    # 占位符还原为完整数学段（内部不含 $，可被下面的 split 整体保护）
    s = s.replace(PH_OPEN, "$").replace(PH_CLOSE, "$")
    # 保护已生成的数学段
    parts = re.split(r"(\$[^$]*\$)", s)
    out = []
    for i, seg in enumerate(parts):
        if i % 2 == 1:
            out.append(seg)
            continue
        seg = seg.replace("\\", r"\textbackslash{}")
        for a, b in (("&", r"\&"), ("%", r"\%"), ("#", r"\#"), ("_", r"\_"),
                     ("{", r"\{"), ("}", r"\}"), ("~", r"\textasciitilde{}"),
                     ("^", r"\textasciicircum{}")):
            seg = seg.replace(a, b)
        out.append(seg)
    s = "".join(out)
    # 还原数学段里不该被转义的（前面 split 已保护，无需处理）
    return s


def inline(s):
    """行内 markdown。顺序：**先在原文上抽引用**（否则 & 被转义成 \& 就匹配不上键），
    再转义+符号替换，最后套 \texttt/\textbf/\textit 并还原 \cite。"""
    s = s.replace("\u914d\u7f6e", "configuration")

    # 1) 在**未转义**的原文上抽取引用，替换为占位符
    cites = []

    def cite_sub(m):
        keys = []
        for part in re.split(r";\s*", m.group(1)):
            part = part.strip()
            keys.append(CITE_MAP.get(part, "MISSING_" + re.sub(r"\W+", "", part)[:24]))
        cites.append(",".join(keys))
        return "\x02%d\x03" % (len(cites) - 1)

    s = re.sub(r"\[([A-Z][^\[\]]{2,60}?)\]", cite_sub, s)

    # 2) 转义 + 希腊/数学符号
    s = esc_text(s)

    # 3) 代码 / 粗体 / 斜体
    s = re.sub(r"`([^`]+)`", lambda m: r"\texttt{%s}" % m.group(1), s)
    s = re.sub(r"\*\*([^*]+)\*\*", lambda m: r"\textbf{%s}" % m.group(1), s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", lambda m: r"\textit{%s}" % m.group(1), s)

    # 4) 还原 \cite
    s = re.sub(r"\x02(\d+)\x03", lambda m: "\\cite{%s}" % cites[int(m.group(1))], s)
    return s


def md_table_to_booktabs(lines, caption, label):
    """管道表 → booktabs。返回 (tex, n_rows)。"""
    rows = [l.strip() for l in lines if l.strip().startswith("|")]
    parsed = []
    for r in rows:
        cells = [c.strip() for c in r.strip("|").split("|")]
        if all(re.fullmatch(r":?-{2,}:?", c) for c in cells if c):
            continue                      # 分隔行
        parsed.append(cells)
    if not parsed:
        return "", 0
    ncol = max(len(r) for r in parsed)
    body = []
    for i, r in enumerate(parsed):
        r = r + [""] * (ncol - len(r))
        cells = [inline(c) for c in r]
        body.append(" & ".join(cells) + (r" \\" if i < len(parsed) - 1 else r" \\"))
    colspec = "l" * ncol
    # 去掉表题里的 "Table X.Y" 前缀：elsarticle 会自动编号，留着会变成 "Table 1: Table 4.2 ..."
    cap = re.sub(r"^\\textbf\{Table [\w.]+\}\s*", "", inline(caption))
    tabular = (
        "\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s\n\\bottomrule\n\\end{tabular}"
        % (colspec, "\n".join(body))
    )

    # ---- 宽度分级（2026-10-22 实测）----
    # 探针测宽法：\savebox{\probe}{\small <tabular>} 后 \typeout{\the\wd\probe}；
    # 版心 \textwidth = 390pt，竖排可用高度 \textheight = 548.5pt。
    #   W <= 390 ：直接排（仅 4.2b / 4.7）
    #   W <= 550 ：\resizebox{\textwidth}（等效字号 >= 7.7pt）
    #   W <= 700 ：横排 + \resizebox{0.9\textheight}（等效字号 >= 8.7pt）
    #   W >  700 ：横排 + p 列换行（附录 A artefact map，972pt，含超长路径）
    W = WIDTH_PT.get(label, 0)
    if W > 700:
        # 全 p 列：首列 0.16\textheight，其余等分 0.80\textheight（合计 0.96\textheight
        # = 526pt < 可用 548.5pt），长路径可自然换行
        pw = 0.80 / max(ncol - 1, 1)
        colspec_p = "p{0.16\\textheight}" + "p{%.4f\\textheight}" % pw * (ncol - 1)
        tabular_p = (
            "\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s\n\\bottomrule\n\\end{tabular}"
            % (colspec_p, "\n".join(body))
        )
        tex = (
            "\\begin{sidewaystable}[t]\n\\centering\n\\small\n"
            "\\caption{%s}\\label{%s}\n%s\n\\end{sidewaystable}\n" % (cap, label, tabular_p)
        )
        mode = "landscape + p-column wrapping"
    elif W > 550:
        inner = "\\resizebox{0.9\\textheight}{!}{\\small %s}" % tabular
        tex = (
            "\\begin{sidewaystable}[t]\n\\centering\n\\small\n"
            "\\caption{%s}\\label{%s}\n%s\n\\end{sidewaystable}\n" % (cap, label, inner)
        )
        mode = "landscape + resizebox(0.9\\textheight)"
    elif W > 390:
        inner = "\\resizebox{\\textwidth}{!}{\\small %s}" % tabular
        tex = (
            "\\begin{table}[t]\n\\centering\n\\small\n"
            "\\caption{%s}\\label{%s}\n%s\n\\end{table}\n" % (cap, label, inner)
        )
        mode = "resizebox(\\textwidth)"
    else:
        tex = (
            "\\begin{table}[t]\n\\centering\n\\small\n"
            "\\caption{%s}\\label{%s}\n%s\n\\end{table}\n" % (cap, label, tabular)
        )
        mode = "plain"
    print("  %-9s W=%6.1fpt  %s" % (label, W, mode))
    return tex, len(parsed)


def main():
    os.makedirs(os.path.join(OUT, "tables"), exist_ok=True)
    md = open(SRC, encoding="utf-8").read()
    lines = md.split("\n")

    # 抽取摘要正文
    abs_start = next(i for i, l in enumerate(lines) if l.strip() == "**Text**")
    abs_end = next(i for i in range(abs_start, len(lines)) if lines[i].startswith("## 1. Introduction"))
    abstract = "\n".join(lines[abs_start + 1:abs_end]).strip()
    abstract = re.sub(r"^\*\*Text\*\*", "", abstract).strip()

    # 抽取标题（Option A）
    ti = next(i for i, l in enumerate(lines) if l.startswith("## Title"))
    title = ""
    for l in lines[ti + 1:ti + 8]:
        if l.startswith("*") and l.endswith("*") and "Option" not in l:
            title = l.strip("*")
            break
    title = " ".join(title.split())

    body_start = next(i for i, l in enumerate(lines) if l.startswith("## 1. Introduction"))
    body_end = next(i for i, l in enumerate(lines) if l.startswith("## Figure Captions"))
    refs_start = next(i for i, l in enumerate(lines) if l.startswith("## References"))
    sec = lines[body_start:body_end]

    out = []
    table_files = []
    tbl_no = 0
    last_sec = ""
    last_sub = ""
    appendix_started = False
    i = 0
    while i < len(sec):
        ln = sec[i]
        s = ln.strip()

        # ---- 标题 ----
        # 2026-10-22：markdown 标题自带编号（"4.2 E1 —…"），elsarticle 会自动编号，
        # 留着会渲染成 "4.2. 4.2 E1 —…"。故剥掉前导编号；附录改用 \appendix 字母编号。
        if s.startswith("### "):
            h = re.sub(r"^\d+(\.\d+)?\.?\s+", "", s[4:]).strip()
            last_sub = h
            out.append("\n\\subsection{%s}" % inline(h))
            i += 1
            continue
        if s.startswith("## "):
            last_sec = re.sub(r"^\d+(\.\d+)?\.?\s+", "", s[3:]).strip()
            if last_sec.lower().startswith("appendix"):
                if not appendix_started:
                    out.append("\n\\appendix")
                    appendix_started = True
                last_sec = re.sub(r"^Appendix\s+[A-Z]\s*[—-]\s*", "", last_sec).strip()
            out.append("\n\\section{%s}" % inline(last_sec))
            i += 1
            continue
        if s.startswith("# "):
            i += 1
            continue
        if s in ("---", "***"):
            i += 1
            continue

        # ---- 无表题的管道表（母版中确实无题：σ 对照表 + 附录 A artefact map）----
        # 2026-10-22 修复：此前只有带 **Table 题的表才被转换，无题表原样输出 markdown 管道文本。
        # LaTeX 需要表题，故按 "Table A<n>（所在节）" 自动补题；母版 markdown 不加（会突破
        # Method 节 800 词上限），此差异已记入 HANDOFF_CHECKLIST。
        if s.startswith("|"):
            tlines = []
            while i < len(sec) and sec[i].strip().startswith("|"):
                tlines.append(sec[i])
                i += 1
            tbl_no += 1
            tid = "a%d" % tbl_no
            cap = "**Table A%d** (%s)" % (tbl_no, last_sub or last_sec or "appendix")
            tex, nrow = md_table_to_booktabs(tlines, cap, "tab:%s" % tid)
            fn = "tables/table_%s.tex" % tid
            open(os.path.join(OUT, fn), "w", encoding="utf-8").write(tex)
            table_files.append(fn)
            out.append("\n\\input{%s}" % fn)
            continue

        # ---- 表题 + 管道表 ----
        if s.startswith("**Table"):
            cap = s
            j = i + 1
            while j < len(sec) and sec[j].strip() != "":
                cap += " " + sec[j].strip()
                j += 1
            while j < len(sec) and sec[j].strip() == "":
                j += 1
            tlines = []
            while j < len(sec) and sec[j].strip().startswith("|"):
                tlines.append(sec[j])
                j += 1
            tbl_no += 1
            m = re.search(r"\*\*Table ([\w.]+)", cap)
            tid = (m.group(1) if m else str(tbl_no)).replace(".", "_")
            # 不再剥离 "(source: ...)"：对整题只有来源信息的表（4.2/4.3a/4.4），
            # 剥离后表题为空（\caption{}），比保留来源信息更糟。
            cap_clean = cap.strip()
            tex, nrow = md_table_to_booktabs(tlines, cap_clean, "tab:%s" % tid)
            fn = "tables/table_%s.tex" % tid
            open(os.path.join(OUT, fn), "w", encoding="utf-8").write(tex)
            table_files.append(fn)
            out.append("\n\\input{%s}" % fn)
            i = j
            continue

        # ---- 列表（支持续行合并；- 无序 / 1. 有序）----
        m_ul = re.match(r"^[-\*]\s+(.*)$", s)
        m_ol = re.match(r"^(\d+)[.)]\s+(.*)$", s)
        if m_ul or m_ol:
            ordered = bool(m_ol)
            items = []
            if m_ul:
                items.append(m_ul.group(1))
            else:
                items.append(m_ol.group(2))
            i += 1
            # 续行：缩进且不是新条目/新结构
            while i < len(sec):
                nx = sec[i]
                nxs = nx.strip()
                if nxs == "":
                    break
                if re.match(r"^[-\*]\s+", nxs) or re.match(r"^\d+[.)]\s+", nxs):
                    break
                if nxs.startswith(("#", "|", "**Table", "---")):
                    break
                items[-1] += " " + nxs
                i += 1
            env = "enumerate" if ordered else "itemize"
            out.append("\\begin{%s}\n" % env +
                       "\n".join("  \\item " + inline(x) for x in items) +
                       "\n\\end{%s}" % env)
            continue

        # ---- 空行 ----
        if s == "":
            i += 1
            continue

        # ---- 普通段落（合并到下一个空行/结构行）----
        para = [s]
        i += 1
        while i < len(sec):
            nx = sec[i].strip()
            if nx == "" or nx.startswith(("#", "- ", "|", "**Table", "---")):
                break
            para.append(nx)
            i += 1
        out.append(inline(" ".join(para)))

    tex_body = "\n\n".join(x for x in out if x.strip())

    # ---- 图插入：在 Figure Captions 前把 5 张图按 §6.5/§6.6 位置插入 ----
    fig_insert = r"""
\begin{figure}[t]\centering
\includegraphics[width=0.48\textwidth]{figures/fig1_design_space_v2_double.pdf}
\caption{Design space of rule-prior provenance and protection mechanism, annotated with
OULAD group-k-fold macro-OvR AUC (25 runs per cell). Green: AUC $>$ 0.70; grey: 0.55--0.70;
red: $<$ 0.55.}\label{fig:design}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=0.48\textwidth]{figures/fig2_d_sweep_double.pdf}
\caption{Fidelity-cap sweep ($D \in \{0.30,\ldots,0.80\}$) at $\lambda=0.5$ on the 48-dimensional
grouped parameterisation. Only $D \le 0.60$ crosses the uncorrected threshold, and it does not
survive Bonferroni correction.}\label{fig:dsweep}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=0.48\textwidth]{figures/fig3_prior_and_band_double.pdf}
\caption{Left: prior comparison across two datasets (OULAD, UCI 697); LLM priors outperform
random and uniform. Right: performance band across six black-box baselines under identical
group-k-fold splits.}\label{fig:priors}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=0.48\textwidth]{figures/fig4_pareto_double.pdf}
\caption{Interpretability against performance. Horizontal axis: macro-OvR AUC under
group\_kfold; vertical axis: faithfulness gap (deletion AUC under random ordering minus that
under activation-weight ordering). The LLM-prior configurations occupy the upper right.}\label{fig:pareto}
\end{figure}

\begin{figure}[t]\centering
\includegraphics[width=0.48\textwidth]{figures/fig5_interpretability_matrix_double.pdf}
\caption{Interpretability evidence across seven dimensions, normalised to 0--1. Four are
validated strengths; two are identified limitations that the repairs of \S\ref{sec:audit}
mitigate (dashed marks show the pre-repair value); counterfactual non-existence holds on OULAD
(twelve features) and reverses on UCI 697 (three).}\label{fig:matrix}
\end{figure}
"""
    tex_body = tex_body + "\n" + fig_insert

    # ---- 组装 main.tex ----
    main_tex = r"""%% main.tex — ESWA (Expert Systems with Applications) submission
%% Generated from manuscript/PAPER2_DRAFT_v22.md by code/p2_eswa_convert.py
%% Compile: pdflatex main && bibtex main && pdflatex main && pdflatex main
\documentclass[preprint,12pt]{elsarticle}
%% For camera-ready two-column, switch to:
%% \documentclass[final,3p,twocolumn]{elsarticle}

\usepackage{booktabs}
\usepackage{rotating}
\usepackage[protrusion=true,expansion=false]{microtype}
\usepackage{graphicx}
\usepackage{amsmath,amssymb}
\usepackage[colorlinks=true,allcolors=blue]{hyperref}
\usepackage{caption}

\journal{Expert Systems with Applications}

\begin{document}

\begin{frontmatter}

\title{%s}

\author[inst1]{Author One\corref{cor1}}
\author[inst1]{Author Two}
\author[inst1]{Author Three\corref{cor1}}

\affiliation[inst1]{organization={Department of X, University Y},
  addressline={Street, City},
  postcode={000000},
  country={Country}}

\cortext[cor1]{Corresponding author. Email: \texttt{author@university.edu}.}

\begin{abstract}
%s
\end{abstract}

\begin{highlights}
\item LLM-generated rule priors beat random/uniform priors by +0.19 AUC.
\item Faithful: deletion AUC 0.35 vs 0.48; sparse: 15/108 rules fire.
\item Cross-dataset stability: BRB loses 0.01 ACC vs 0.06--0.11 for black boxes.
\item LLM translation raises readability from 1.70 to 4.05.
\item Rule conflicts are benign once adjudicated, not defects to repair.
\end{highlights}

\begin{keyword}
LLM-generated rule priors \sep belief rule base \sep IBRNet \sep academic early warning \sep
fidelity constraint \sep interpretability
\end{keyword}

\end{frontmatter}

%% Mark that \S6.7 is referenced from Figure 5's caption
\label{sec:audit}

%s

\bibliographystyle{elsarticle-num}
\bibliography{references}

\end{document}
""" % (title, inline(" ".join(abstract.split())), tex_body)

    open(os.path.join(OUT, "main.tex"), "w", encoding="utf-8").write(main_tex)
    print("main.tex: %d chars, %d tables" % (len(main_tex), len(table_files)))


if __name__ == "__main__":
    main()
