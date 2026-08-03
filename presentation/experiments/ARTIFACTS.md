# Regeneration caches (Hugging Face)

Regen text files (~28 MB) are **not** in Git. Download from:

**https://huggingface.co/datasets/shreejan6/whowhen-regen-artifacts**

| Folder | Contents |
|--------|----------|
| `ablation_outputs/` | Qwen2.5-14B, 126 alg (main run) |
| `ablation_outputs_api/` | GPT-4o-mini, 126 alg |
| `ablation_outputs_pilot_diverse/` | Diverse-prompt pilot |
| `corrective_pilot/` | Corrective-regen pilot |
| `hybrid_eval/` | Always-judge hybrid |
| `top3_rerank_pilot/` | Top-3 judge rerank |

Full file backup (all commits): Git branch `thesis/experiments-locked`.

## Download + score (no Ollama)

```bash
cd presentation/experiments
hf download shreejan6/whowhen-regen-artifacts --local-dir . --repo-type dataset
python run_eval_alg.py --scores-only
python run_proposal_metrics.py
```

## Browse on HF

`ablation_outputs` → `case_1` → `step0` → `real.txt`
