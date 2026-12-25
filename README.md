# Anonymous Repository (Review Copy)

**Paper**: *LLM-Generated Belief Rule Base for Academic Early Warning: Prior, Structure and Anchoring Tests*

**Status**: anonymized package prepared for peer review, 25 December 2026.
Author names, affiliations, acknowledgements and API credentials are withheld or removed.
The package can be uploaded as-is to Anonymous GitHub, OSF, or Zenodo (record license: CC BY 4.0;
code under MIT, see `code/LICENSE-MIT.txt`).

---

## 1. What is in this repository

Everything needed to inspect the rule bases, the prompts that produced them, the scripts, and the
per-run results reported in the paper:

| Directory | Contents | Size |
|---|---|---|
| `data/rules/` | All rule bases: LLM-written priors (OULAD 108 rules × 2 models; UCI 697 27 rules), expert 9 rules, uniform and Dirichlet/random controls, parsed canonical files, validation reports | ~0.7 MB |
| `prompts/` | Exact generation prompts for the four attribute groups (Chinese, as issued), their English translation, the readability-rubric prompts of Section S6, and the complete API call logs of the second-model check | ~80 KB |
| `data/oulad/` | Five pre-computed data splits of OULAD (group_kfold, cv5x2, random, stratified, wang) + download script | ~19 MB |
| `data/uci697/` | UCI 697 raw CSV (4,424 × 36) | ~0.5 MB |
| `results/` | Summary tables aggregated from the per-run outputs: `E0_summary.csv` … `E4_summary.csv`, black-box baselines, λ scan, fidelity-cap sweeps, and the model-substitution check | ~0.3 MB |
| `predictions/` | 487 per-run `predictions.npz` (per-sample probabilities, rule activations θ, belief rows β, indices), including the 15 runs of the second-model check under `alt_v4pro/` | ~394 MB |
| `cases/` | Five worked case traces (JSON) + narratives used in Section 5.6 / S1 | ~70 KB |
| `code/` | All analysis scripts `p2_*.py`, the `brb/` core library, `requirements.txt`, and `RUN.md` (end-to-end command chain) | ~1.2 MB |

The raw OULAD tables are not redistributed (they are public); `data/oulad/download_oulad.sh` fetches them.

**Key mapping to the paper**

| Paper item | Where to look |
|---|---|
| Main 108-rule LLM prior (original model, DeepSeek-V4.1-Flash / `deepseek-flash`) | `data/rules/llm_rules.json`, canonical copy `data/rules/p2_rules_parsed.json` |
| 108-rule prior written zero-shot by DeepSeek-V4-Pro (Sections 5.1 and S8) | `data/rules/llm_rules_alt_v4pro.json`, `data/rules/p2_rules_alt_v4pro.json`, validation in `p2_rules_alt_v4pro_validation.md` |
| Expert 9-rule baseline | `data/rules/p2_rules_expert.json` (also embedded in `llm_rules.json` → `baseline_brb`) |
| Uniform and Dirichlet/random controls | `data/rules/p2_rules_uniform.json`, `p2_rules_random_{0,1,2,3,4,42}.json` |
| UCI 697 27-rule base (Sections 5.6 / S4) | `data/rules/uci697_rules_{llm,random,uniform}.json` |
| Prompt template and four rendered prompts (Section S7) | `prompts/generation_*.txt`, `prompts/README.md` |
| Machine readability prompts (Section S6) | `prompts/readability_judge_prompt.txt`, `prompts/readability_selfeval_prompt.txt` |
| Raw API calls of the second-model check | `prompts/call_logs/v4pro__X{1..4}__try1.json` |
| Table 4 / Table 5 / Figure 2–4 / Figure 11 numbers | `results/E1_summary.csv`, `results/v4_baselines_summary.csv`, `results/model_substitution/` |
| Figure 7, Figure S1 sweeps | `results/dsweep/summary.csv`, `results/d050/summary.csv`, `results/sigma/summary.csv` |
| Per-fold predictions behind every number | `predictions/<stage>/<config>/predictions.npz` (+ `metrics.json`) |

## 2. Datasets and licences

### 2.1 OULAD — Open University Learning Analytics Dataset

- Kuzilek, J., Hlosta, M., & Zdrahal, Z. (2017). Open University Learning Analytics dataset.
  *Scientific Data*, 4, 170171. <https://doi.org/10.1038/sdata.2017.171> (CC BY 4.0)
- Download: <https://doi.org/10.6084/m9.figshare.5081998>, or `bash data/oulad/download_oulad.sh`.
- 32,593 students, 22 course presentations, 10,655,280 VLE clicks. We derive 12 features directly
  from the five raw tables (details in the header of `code/p2_data.py`); the derived feature table
  is not included, but the split JSONs (`p2_data_splits_*.json`) index the derived rows and
  `code/p2_data.py` reproduces the table from the raw download.

### 2.2 UCI 697 — Predict Students' Dropout and Academic Success

- Realinho, V., Vieira Martins, M., Machado, J., & Baptista, L. (2021). UCI Machine Learning
  Repository. <https://doi.org/10.24432/C5MC89> (CC BY 4.0). Raw copy in `data/uci697/uci697.csv`.
- Used with three second-semester indicators to build a 27-rule single-layer prior (Appendix S4).

## 3. Rule priors: provenance and format

All OULAD rule bases cover the 4 attribute groups × 3 indicators × 3 reference states exhausted
(27 antecedent combinations per group, 108 rules in total), with three class confidences
(N, M, S) plus an ignorance mass β_D summing to 1, and θ = 1.0.

| File | Rules | Produced by | Date | Notes |
|---|---|---|---|---|
| `llm_rules.json` | 108 (+9 expert) | DeepSeek-V4.1-Flash (`deepseek-flash`, snapshot 1017), four calls | 20 Oct 2026 | original prior; default sampling temperature 1.0; includes validation block and the 9 expert baseline rules |
| `p2_rules_parsed.json` | 108 | parsed canonical form of the above | — | the file read by all experiments |
| `llm_rules_alt_v4pro.json` / `p2_rules_alt_v4pro.json` | 108 | DeepSeek-V4-Pro (`deepseek-v4-pro`), four calls | 25 Dec 2026 | zero-shot, temperature 1.0, JSON output; no repair or manual editing |
| `p2_rules_expert.json` | 9 | BRB demonstration case | — | two-indicator expert table |
| `p2_rules_uniform.json` | 108 | uniform confidences | — | uninformative control |
| `p2_rules_random_{0..4,42}.json` | 108 | Dirichlet draws, seeds 0–4 and 42 | — | the “Dirichlet prior” control |
| `uci697_rules_llm.json` | 27 | LLM-written prior on UCI 697 | — | Appendix S4 |
| `uci697_rules_random.json` / `uci697_rules_uniform.json` | 27 | random / uniform controls | — | Appendix S4 |

The per-rule schema and the three admission checks (structural coverage, belief normalisation,
inter-rule semantic consistency) are documented in `data/README.md` and implemented in
`code/p2_rules.py` / `code/p2_validate.py`.

## 4. Prompts

`prompts/` holds the prompt material exactly as used, plus the raw request/response logs:

- `generation_system_zh.txt` — system message.
- `generation_user_template_zh.txt` — template with `{group}` and `{feature_lines}` placeholders.
- `generation_X1_zh.txt` … `generation_X4_zh.txt` — the four prompts as issued for the group-level
  passes (reference bands P10 / P50 / P90 computed on the 32,593-row analysis sample).
- `prompts/README.md` — English translation (identical to Appendix S7) and model parameters.
- `readability_judge_prompt.txt`, `readability_selfeval_prompt.txt` — the 1–5 readability rubric
  prompts used in the machine-rated readability evaluation of Appendix S6.
- `call_logs/v4pro__X{1..4}__try1.json` — full prompt, raw response, usage, model name, timestamp
  and temperature of the four DeepSeek-V4-Pro calls. The same four prompts, unchanged, were used
  for the original V4.1-Flash base (Appendix S7).

The generation script is `code/p2_llm_alt.py`; it reads API keys only from environment variables
and writes each call to `results/llm_alt_raw/`.

## 5. Reproducing the results

Full command chain: `code/RUN.md`. Quick check without re-training:

```bash
# environment (Python 3.13, CPU only)
pip install -r code/requirements.txt

# inference-engine unit tests
cd code && python p2_infer.py

# data layer (needs raw OULAD download): 12 features + 5 splits, ~90 s
python p2_data.py

# rule parsing + three admission checks + control priors
python p2_rules.py

# experiment matrix (per-stage shards), then aggregation
python p2_exp.py --stage E1 --shard 0 --n-shards 2
python p2_report.py
```

All 487 per-run `predictions.npz` files are included, so every table and figure can be rebuilt
from `predictions/` and `results/*.csv` without repeating any LLM calls or optimisation runs.
The ER inference and CMA-ES eigendecomposition rely on `torch.linalg` (see `code/brb/pcmaes.py`).

## 6. Hygiene

- No API keys: `.api_keys.json` is excluded; `p2_llm_alt.py` reads keys from environment variables
  only. Secret-scan of all text files for `sk-…` patterns returns no hits.
- No `__pycache__` directories.
- No author names, affiliations, e-mail addresses or local absolute paths.
- `MANIFEST.md` lists every file with size and SHA-256 (first 16 hex digits).

## 7. Citation (placeholder until de-anonymisation)

```bibtex
@misc{anonymous2026llm_brb,
  author = {Anonymous},
  title  = {Data and code for: LLM-Generated Belief Rule Base for Academic Early Warning:
            Prior, Structure and Anchoring Tests},
  year   = {2026},
  note   = {Anonymous review repository; will be made public upon acceptance}
}
```

Dataset citations are the two entries in Section 2 above (Kuzilek et al., 2017; Realinho et al., 2021).
