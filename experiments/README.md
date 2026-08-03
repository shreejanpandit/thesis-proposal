# Training-Free Failure Attribution (Who&When)

Regenerate each agent step from the conversation prefix, measure embedding deviation from the real message, rank steps, predict the most anomalous one.

**No fine-tuning. No judge LLM at scoring time. No ground-truth labels at inference.**

## Method (inference)

For each agent step `i` (Computer_terminal excluded):

1. **Prompt** = user question + framework note + agent role + conversation prefix (steps `< i` from the log).
2. **Regenerate** `k=3` continuations (temperature 0.8, seeds 0,1,2).
3. **Deviation** = spread-normalized distance from real message embedding to regen embeddings (`deviation.py`).
4. **Predict** = step with highest deviation (`eval.pick_predicted_step`).

Ground truth is used **only** to compute accuracy after prediction.

## What this is not

| Not used at inference | Notes |
|----------------------|--------|
| Mistake-type labels | `classify_mistake()` is analysis-only |
| Ground-truth step/agent | Metrics only |
| Per-dataset tuning | Same hyperparameters for alg and hand-crafted |
| Different prompts per provider | Ollama and API share `regen.build_prompt()` |

## Repository layout

```
config.py              paths, k=3, MAIN_PICKER
whowhen_io.py          load logs, agent_steps(), ground_truth()
regen.py               build_prompt(), ollama_chat(), api_chat()
deviation.py           spread + cosine scorers, pickers
eval.py                score_one_case(), baseline_no_regen()
cost_tracker.py        API budget cap
run_eval_alg.py        Ollama regen + score (126 alg)
run_proposal_metrics.py    thesis metrics table
run_api_regen.py       optional GPT-4o-mini ablation
analyze_regen_repeat.py    regen-repeat bottleneck analysis
diagnose_bottleneck.py     failure decomposition (126 alg)
```

**Reports:** `eval_alg_report.json`, `proposal_metrics_report.json`, `scoring_sweep_report.json`, `diagnosis_126.json`, `regen_repeat_analysis.json`, `ROOT_CAUSE_REPORT.md`

**Artifacts:** Hugging Face — see `ARTIFACTS.md`

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
# Download Who&When logs into data/whowhen_alg/ and data/whowhen_hc/
```

## Reproduce (Ollama, 126 algorithm-generated)

```bash
ollama pull qwen2.5:14b
python run_eval_alg.py --skip-existing    # regenerate
python run_eval_alg.py --scores-only      # score only
python run_proposal_metrics.py            # full metrics table
```

## Optional API ablation (gpt-4o-mini)

Same prompts and scorer; only the regeneration backend changes.

```bash
export OPENAI_API_KEY=sk-...
python run_api_regen.py prepare alg
python run_api_regen.py preflight alg     # ~$1.20 for 126 alg
python run_api_regen.py regen alg --skip-existing
python run_api_regen.py score alg
```

Hand-crafted (58 cases, long contexts): set `BUDGET_USD = 25` in `config.py`, then `regen hc` / `score hc`.

## Published results (qwen2.5:14b, 126 alg)

| Method | Step@1 |
|--------|--------|
| Baseline (no regen) | 7.9% (10/126) |
| Cosine ablation | 11.9% |
| Spread + max-dev picker | 14.3% (18/126) |
| **Spread + `cosine_tiebreak_5` (locked)** | **19.8% (25/126)** |

Step@3 ≈ 52%. Agent@1 ≈ 44%. See `METHOD_REFERENCE.md` and `scoring_sweep_report.json`.

**Regen caches** (~70 MB) are on Hugging Face, not in this branch — see `ARTIFACTS.md`.

## Realistic expectations

- **25% on 184** requires ~46 exact step hits. Locked qwen result is **25/126** on alg.
- Swapping to gpt-4o-mini may add cases if regens stop repeating mistakes; it is **not guaranteed**.
- Report API numbers as a **separate row** (model ablation), not a replacement for the locked Ollama run unless you explicitly promote it.

## Citation

Who&When benchmark; SelfCheckGPT-style regeneration consistency; spread normalization inspired by SAC3-style agreement weighting.

## License

Code: MIT (add LICENSE file before publishing). Who&When data: follow original dataset license.
