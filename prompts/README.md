# prompts/ — generation and rating prompts

This folder holds every prompt used to produce the artifacts in `data/rules/`, in the exact form
issued, together with the API logs for the second-model check. Paths refer to the scripts in
`code/`.

## 1. Files

| File | What it is |
|---|---|
| `generation_system_zh.txt` | System message issued with every rule-generation call |
| `generation_user_template_zh.txt` | User-message template with `{group_cn}`, `{group_en}`, `{feature_lines}` placeholders (identical to the template in `code/p2_llm_alt.py`) |
| `generation_X1_zh.txt` … `generation_X4_zh.txt` | The four prompts exactly as sent, one per attribute group (X1 behavioural engagement, X2 academic performance, X3 resource use, X4 social interaction) |
| `readability_judge_prompt.txt` | 1–5 readability prompt used by the external machine raters of Appendix S6 (`code/p2_v9_deepseek.py`) |
| `readability_selfeval_prompt.txt` | The combined causal-chain + readability prompt used for the rule-generating agent’s own scores (`code/p2_v8_selfeval.py`) |
| `call_logs/v4pro__X{1..4}__try1.json` | Complete call record of the DeepSeek-V4-Pro replication (Section S8): exact prompt, raw response, usage, model id, timestamp, finish reason, parsed rule count |

The four rendered prompts `generation_X{1..4}_zh.txt` are byte-identical to the `prompt` fields in
`call_logs/`. They were produced by `p2_llm_alt.build_prompt()` using the P10 / P50 / P90 reference
bands of the 32,593-row analysis table (`data/p2_data_processed.csv` in the working tree, regenerated
by `code/p2_data.py`). The same template and bands were used for the original four passes of
20 October 2026 (Section S7); no wording was changed for the second model.

## 2. Generation settings

| | Original base | Second-model check |
|---|---|---|
| Model | DeepSeek-V4.1-Flash, API id `deepseek-flash`, snapshot 1017 | DeepSeek-V4-Pro, API id `deepseek-v4-pro` |
| Date | 20 October 2026 | 25 December 2026 |
| Access | agent API, one call per attribute group (4 calls) | DeepSeek chat completions API, one call per group (4 calls) |
| Temperature | provider default 1.0 (not set explicitly) | 1.0 (explicit) |
| Output | strict JSON object, 27 rules per call | strict JSON object, 27 rules per call; `max_tokens` 32000 |
| Repair | none | none |
| Resulting base | `data/rules/llm_rules.json`, `p2_rules_parsed.json` | `data/rules/llm_rules_alt_v4pro.json`, `p2_rules_alt_v4pro.json` |

Each call names the group’s three indicators, their educational definitions and the reference bands
(P10 / P50 / P90; for X1: weekly clicks 0 / 44.75 / 191, active weeks 0 / 2.75 / 7, resource
coverage 0 / 0.076 / 0.170), and asks for all 27 antecedent combinations (3³), each with three class
confidences, an ignorance mass and a rule weight θ = 1.0, plus a pattern label and a one-sentence
rationale.

## 3. English translation of the generation prompt (Appendix S7)

> “You are a teacher-designer with ten years of experience. Write belief rules (IF–THEN–WITH) for
> student academic risk diagnosis for the group ‘{group}’. Indicators of this group and their
> educational definitions (with P10 / P50 / P90): {indicator}: {definition}; P10 = …, P50 = …,
> P90 = … . Reference states (all three indicators are oriented so that a higher value means a
> safer academic state): low = lowest ~10% (≤ P10); medium = middle ~80% (P10–P90, P50 as
> midpoint); high = highest ~10% (≥ P90). Outcome states: N = normal, M = mild warning, S = severe
> warning. Rule format: IF indicator 1 is low/medium/high AND indicator 2 is low/medium/high AND
> indicator 3 is low/medium/high, THEN academic risk is (N, β_N), (M, β_M), (S, β_S), WITH rule
> weight θ. Hard constraints: (1) the antecedent is fixed to this group’s three indicators, in the
> order given, each taking low, medium or high; (2) β_N + β_M + β_S + β_D = 1, where β_D is
> ignorance and all β lie in [0, 1]; (3) rules must agree with pedagogical common sense — for
> example, low engagement with low grades and a low rank cannot be normal — and combinations whose
> directions conflict must carry a larger β_D; (4) all 27 antecedent combinations must be covered
> exactly once, and the rule weight θ is 1.0 throughout (to be calibrated later); (5) give each rule
> a pattern label and a one-sentence rationale. Output a single JSON object {"rules": [{"levels":
> [0, 0, 0], "belief": {"N": …, "M": …, "S": …}, "ignorance": …, "theta": 1.0, "pattern": …,
> "rationale": …}, …]}, where levels 0 / 1 / 2 mean low / medium / high in the indicator order
> above.” (Appendix S7 of the manuscript; the Chinese original is in
> `generation_user_template_zh.txt`.)

## 4. Re-running the generation

```bash
set DEEPSEEK_API_KEY=sk-...            # read from the environment; never written to disk
python code/p2_llm_alt.py --provider deepseek --model deepseek-v4-pro --slug v4pro --max-tokens 32000
python code/p2_alt_eval.py --rules-file ../data/p2_rules_alt_v4pro.json --tag v4pro \
       --archs flat ibrnet --folds 5
```

`p2_llm_alt.py` writes one JSON per call to `results/llm_alt_raw/` with the prompt hash, raw
response, usage and timing; `p2_alt_eval.py` evaluates the new base on the same five module-grouped
folds and writes `results/model_substitution/`.

## 5. Readability rubric (Appendix S6)

`readability_judge_prompt.txt` (external raters, 1 = completely incomprehensible, 5 = fully
comprehensible, integer-only reply) and `readability_selfeval_prompt.txt` (agent’s own rating on
the 1–5 causal-chain and readability scales, JSON reply) are the two prompts of the machine-rated
evaluation. All external calls used temperature 0.
