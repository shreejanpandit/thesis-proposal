# API run checklist (gpt-4o-mini)

Identical prompts to Ollama (`regen.build_prompt`). Agent steps only.

## 126 algorithm-generated (~$1.20, BUDGET_USD=5)

```bash
export OPENAI_API_KEY=sk-...
cd proposal-latex/presentation/experiments && source .venv/bin/activate

python run_api_regen.py prepare alg
python run_api_regen.py preflight alg
python run_api_regen.py regen alg --skip-existing
python run_api_regen.py score alg
```

Output: `eval_api_alg_report.json`, regens in `ablation_outputs_api/`.

## 58 hand-crafted (~$19, set BUDGET_USD=25 in config.py)

```bash
python run_api_regen.py prepare hc
python run_api_regen.py preflight hc
python run_api_regen.py regen hc --skip-existing
python run_api_regen.py score hc
```

## Combined 184

```bash
python run_api_regen.py score all
```

## Resume after interrupt

Re-run the same `regen` command with `--skip-existing`.

## Thesis reporting

| Row | Description |
|-----|-------------|
| Main | qwen2.5:14b + spread, 126 alg → 14.3% |
| Ablation | gpt-4o-mini + spread, same prompt → measured |
| Optional | 184 combined if budget allows |

Do not claim 25%+ unless `score all` shows it.
