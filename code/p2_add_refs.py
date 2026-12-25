# -*- coding: utf-8 -*-
"""给 PAPER2_DRAFT_v3.md 插入 [Author, Year] 引用标记，产出 v3_with_refs.md。
标记只在句末/短语末插入，不改动任何数字与结论；原文件保留。"""
import re, sys

SRC = "../manuscript/PAPER2_DRAFT_v3.md"
DST = "../manuscript/PAPER2_DRAFT_v3_with_refs.md"

# (定位短语, 标记, 模式)  A=紧跟短语插入  B=插到本句句号前
INS = [
    # ---------- §1 Introduction ----------
    ("are a natural fit", "[Yang et al., 2006; Zhou et al., 2010]", "A"),
    ("evidential reasoning (ER) calculus", "[Yang & Xu, 2013; Shafer, 1976]", "B"),
    ("suggests this is feasible", "[Saeed et al., 2021; Pan et al., 2023]", "A"),
    ("L1 penalty", "[Kirkpatrick et al., 2017; Ross et al., 2017]", "B"),
    ("into attribute groups", "[Yang et al., 2020; Cao et al., 2021]", "A"),
    # ---------- §2 Related Work ----------
    ("combines rules through", "[Yang et al., 2006; Dempster, 1967; Shafer, 1976]", "B"),
    ("propagates disagreement as ignorance", "[Yang et al., 2020; Cao et al., 2021]", "A"),
    ("expert-authored rule base of modest size", "[Yang et al., 2006; Zhou et al., 2010]", "A"),
    ("natural-language task descriptions", "[Saeed et al., 2021; Pan et al., 2023; Wang et al., 2024]", "A"),
    ("typically intrinsic", "[Petroni et al., 2019; Jacovi & Goldberg, 2020]", "A"),
    ("gradient-based optimisers", "[Yang et al., 2007; Zhou et al., 2010]", "B"),
    ("while keeping its antecedent", "[Rudin, 2019; Jacovi & Goldberg, 2020]", "A"),
    ("on OULAD-like data", "[Kuzilek et al., 2017; Tomasevic et al., 2020; Romero & Ventura, 2020]", "A"),
    ("(feature importance, SHAP)", "[Ribeiro et al., 2016; Lundberg & Lee, 2017]", "A"),
    ("under what combination of conditions", "[Rudin, 2019; Kumar et al., 2020]", "A"),
    ("parameter movement", "[Rudin, 2019; Jacovi & Goldberg, 2020; Kirkpatrick et al., 2017; Ross et al., 2017; Yang et al., 2007]", "B"),
    # ---------- §3 Method ----------
    ("four attribute groups", "[Yang et al., 2006]", "A"),
    ("a learnable attribute weight", "[Yang et al., 2006; Shafer, 1976]", "A"),
    ("with an ignorance mass", "[Yang & Xu, 2013]", "A"),
    ("exceed the simplex", "[Hansen & Ostermeier, 2001]", "B"),
    ("pulled towards the majority class", "[Elkan, 2001; Niculescu-Mizil & Caruana, 2005]", "A"),
    ("restricted to quantiles of the validation score", "[Niculescu-Mizil & Caruana, 2005; Lipton et al., 2014; Guo et al., 2017]", "A"),
]

REFS = [
 ("Cao, Y., Zhou, Z.-J., Hu, C.-H., He, W., & Tang, S.-W. (2021). On the interpretability of belief rule-based expert systems. *IEEE Transactions on Fuzzy Systems*, 29(11), 3489-3503. DOI: [pending manual verification]."),
 ("Dempster, A. P. (1967). Upper and lower probabilities induced by a multivalued mapping. *The Annals of Mathematical Statistics*, 38(2), 325-339. DOI: [pending manual verification]."),
 ("Elkan, C. (2001). The foundations of cost-sensitive learning. In *Proceedings of the 17th International Joint Conference on Artificial Intelligence (IJCAI)* (pp. 973-978). DOI: [pending manual verification]."),
 ("Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017). On calibration of modern neural networks. In *Proceedings of the 34th International Conference on Machine Learning (ICML)* (pp. 1321-1330). DOI: [pending manual verification]."),
 ("Hansen, N., & Ostermeier, A. (2001). Completely derandomized self-adaptation in evolution strategies. *Evolutionary Computation*, 9(2), 159-195. DOI: [pending manual verification]."),
 ("Jacovi, A., & Goldberg, Y. (2020). Towards faithfully interpretable NLP systems: How should we define and evaluate faithfulness? In *Proceedings of the 58th Annual Meeting of the Association for Computational Linguistics (ACL)* (pp. 4198-4205). DOI: [pending manual verification]."),
 ("Kirkpatrick, J., Pascanu, R., Rabinowitz, N., Veness, J., Desjardins, G., Rusu, A. A., Milan, K., Quan, J., Ramalho, T., Grabska-Barwinska, A., Hassabis, D., Clopath, C., Kumaran, D., & Hadsell, R. (2017). Overcoming catastrophic forgetting in neural networks. *Proceedings of the National Academy of Sciences*, 114(13), 3521-3526. DOI 10.1073/pnas.1611835114 [verify]."),
 ("Kumar, I. E., Venkatasubramanian, S., Scheidegger, C., & Friedler, S. (2020). Problems with Shapley-value-based explanations as feature importance measures. In *Proceedings of the 37th International Conference on Machine Learning (ICML)* (pp. 5491-5500). DOI: [pending manual verification]."),
 ("Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset. *Scientific Data*, 4, 170171. DOI 10.1038/sdata.2017.171 [verify]."),
 ("Lipton, Z. C., Elkan, C., & Naryanaswamy, B. (2014). Optimal thresholding of classifiers to maximize F1 measure. In *Machine Learning and Knowledge Discovery in Databases (ECML PKDD)* (pp. 225-239). DOI: [pending manual verification]."),
 ("Lundberg, S. M., & Lee, S.-I. (2017). A unified approach to interpreting model predictions. In *Advances in Neural Information Processing Systems 30 (NeurIPS)* (pp. 4765-4774). DOI: [pending manual verification]."),
 ("Niculescu-Mizil, A., & Caruana, R. (2005). Predicting good probabilities with supervised learning. In *Proceedings of the 22nd International Conference on Machine Learning (ICML)* (pp. 625-632). DOI: [pending manual verification]."),
 ("Pan, S., Wang, L., Li, Y., Sun, H., Wang, X., Zhou, J., & Liu, X. (2023). Logic-LM: Empowering large language models with symbolic solvers for faithful logical reasoning. In *Findings of the Association for Computational Linguistics: EMNLP 2023*. DOI: [pending manual verification]."),
 ("Petroni, F., Rocktaschel, T., Riedel, S., Lewis, P., Bakhtin, A., Wu, Y., & Riedel, S. (2019). Language models as knowledge bases? In *Proceedings of EMNLP-IJCNLP 2019* (pp. 2463-2473). DOI: [pending manual verification]."),
 ("Ribeiro, M. T., Singh, S., & Guestrin, C. (2016). \"Why should I trust you?\": Explaining the predictions of any classifier. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining* (pp. 1135-1144). DOI 10.1145/2939672.2939778 [verify]."),
 ("Romero, C., & Ventura, S. (2020). Educational data mining and learning analytics: An updated survey. *WIREs Data Mining and Knowledge Discovery*, 10(3), e1355. DOI: [pending manual verification]."),
 ("Ross, A. S., Hughes, M. C., & Doshi-Velez, F. (2017). Right for the right reasons: Training differentiable models by constraining their explanations. In *Proceedings of the 26th International Joint Conference on Artificial Intelligence (IJCAI)* (pp. 2652-2660). DOI: [pending manual verification]."),
 ("Rudin, C. (2019). Stop explaining black box machine learning models for high stakes decisions and use interpretable models instead. *Nature Machine Intelligence*, 1(5), 206-215. DOI 10.1038/s42256-019-0048-x [verify]."),
 ("Saeed, M., Ahmadi, N., & Aditya, K. (2021). RuleBERT: Teaching soft rules to pre-trained language models. In *Proceedings of EMNLP 2021* (pp. 1460-1476). DOI: [pending manual verification]."),
 ("Shafer, G. (1976). *A Mathematical Theory of Evidence*. Princeton, NJ: Princeton University Press. DOI: [pending manual verification]."),
 ("Tomasevic, N., Gvozdenovic, N., & Vranes, S. (2020). An overview and comparison of supervised data mining techniques for student exam performance prediction. *Computers & Education*, 143, 103676. DOI: [pending manual verification]."),
 ("Wang, R., Zelikman, E., Poesia, G., Pu, Y., Haber, N., & Goodman, N. D. (2024). Hypothesis search: Inductive reasoning with language models. In *International Conference on Learning Representations (ICLR 2024)*. DOI: [pending manual verification]."),
 ("Yang, J.-B., Liu, J., Wang, J., Sii, H.-S., & Wang, H.-W. (2006). Belief rule-base inference methodology using the evidential reasoning approach - RIMER. *IEEE Transactions on Systems, Man, and Cybernetics, Part A*, 36(2), 266-285. DOI 10.1109/TSMCA.2005.851270 [verify]."),
 ("Yang, J.-B., Liu, J., Xu, D.-L., Wang, J., & Wang, H. (2007). Optimization models for training belief-rule-based systems. *IEEE Transactions on Systems, Man, and Cybernetics, Part A*, 37(4), 569-585. DOI: [pending manual verification]."),
 ("Yang, J.-B., & Xu, D.-L. (2013). Evidential reasoning rule for evidence combination. *Artificial Intelligence*, 205, 1-29. DOI: [pending manual verification]."),
 ("Yang, L.-H., Liu, J., Wang, Y.-M., & Martinez, L. (2020). A micro-extended belief rule-based system for big data multiclass classification problems. *IEEE Transactions on Systems, Man, and Cybernetics: Systems*. Vol./pages: [pending manual verification]. DOI: [pending manual verification]."),
 ("Zhou, Z.-J., Hu, C.-H., Yang, J.-B., Xu, D.-L., & Chen, M.-Y. (2010). Online updating belief-rule-base using the RIMER approach. *IEEE Transactions on Systems, Man, and Cybernetics, Part A*, 40(6), 1225-1243. DOI: [pending manual verification]."),
]

s = open(SRC, encoding="utf-8").read()
before = len(re.findall(r"\[[A-Z][^\]]{2,80}\d{4}[a-z]?\]", s))
applied, failed = [], []

for phrase, marker, mode in INS:
    idx = s.find(phrase)
    if idx < 0:
        failed.append(phrase); continue
    end = idx + len(phrase)
    if mode == "A":
        s = s[:end] + " " + marker + s[end:]
    else:
        # 找本句句号（其后为空白/换行），跳过短语内部的缩写
        m = re.search(r"\.(?=\s)", s[end:])
        if not m:
            failed.append(phrase + " [no period]"); continue
        pos = end + m.start()
        s = s[:pos] + " " + marker + s[pos:]
    applied.append(phrase)

after = len(re.findall(r"\[[A-Z][^\]]{2,80}\d{4}[a-z]?\]", s))
print(f"插入成功 {len(applied)} 处 / 计划 {len(INS)}；失败 {len(failed)}")
for f in failed: print("  FAIL:", f)
print(f"标记计数 {before} -> {after}")

# ---------- 文末 References ----------
tail = """

---

## References

*Metadata status: five entries carry a DOI marked `[verify]`; the remaining DOIs and two volume/page
fields are marked `[pending manual verification]` rather than filled speculatively. The full check
list, per-entry confidence grade and sentence-level placement map are in `manuscript/REFERENCES.md`.*

""" + "\n\n".join([f"{i+1}. {r}" for i, r in enumerate(REFS)]) + "\n"

s = s.rstrip() + tail
open(DST, "w", encoding="utf-8").write(s)
print("written:", DST, len(s), "chars")
