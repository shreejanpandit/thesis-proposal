# Experiment artifacts (Hugging Face)

Large regen caches (~70 MB, ~11k small `.txt` files) are **not** in this Git branch.
They live on Hugging Face so the repo stays small and reviewable.

## Dataset (after you upload)

**Repo:** `https://huggingface.co/datasets/shreejanpandit/whowhen-regen-artifacts`  
*(create this — name can match your HF username)*

| Folder | Contents |
|--------|----------|
| `ablation_outputs/` | Qwen2.5-14B regens, 126 alg cases |
| `ablation_outputs_api/` | GPT-4o-mini regens, 126 alg |
| `ablation_outputs_pilot_diverse/` | 24-case diverse-prompt pilot |
| `corrective_pilot/` | Corrective-regen pilot (24 hard cases) |
| `hybrid_eval/` | Always-judge hybrid (126) |
| `top3_rerank_pilot/` | LLM judge rerank (48 cases) |

**Git branch with full files (backup):** `thesis/experiments-locked` on GitHub.

## Package locally

From `presentation/experiments/` on a machine that has the artifact folders:

```bash
./package_for_hf.sh
```

Produces `whowhen-regen-artifacts.tar.gz` (~60 MB compressed).

## Upload to Hugging Face (one-time)

```bash
pip install huggingface_hub
huggingface-cli login

# Option A: dataset repo + tarball
huggingface-cli repo create whowhen-regen-artifacts --type dataset --private  # or public
tar -xzf whowhen-regen-artifacts.tar.gz -C /tmp/hf_upload
huggingface-cli upload shreejanpandit/whowhen-regen-artifacts /tmp/hf_upload .

# Option B: upload extracted folders directly (same result)
huggingface-cli upload shreejanpandit/whowhen-regen-artifacts ./ablation_outputs ablation_outputs
# ... repeat per folder, or use the tarball
```

Add a short `README.md` on the dataset card:

- Who&When alg split, qwen2.5:14b + gpt-4o-mini, k=3, temp=0.8  
- Cite your thesis + original Who&When paper  
- Link back to this GitHub experiments folder  

## Download for scoring only

```bash
cd presentation/experiments
huggingface-cli download shreejanpandit/whowhen-regen-artifacts \
  --local-dir . --repo-type dataset
python run_eval_alg.py --scores-only
```

No Ollama needed if caches are present.
