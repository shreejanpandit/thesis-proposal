# Training-Free Failure Attribution (Who&When)

Regenerate each agent step from the conversation prefix, rank steps by embedding deviation, predict the failure step.

## Files

| File | Purpose |
|------|---------|
| `config.py` | Paths, k=3, model names |
| `whowhen_io.py` | Load Who&When JSON logs |
| `regen.py` | Ollama regeneration |
| `deviation.py` | Spread + cosine scoring, step picker |
| `eval.py` | Per-case metrics |
| `run_eval_alg.py` | Regen + evaluate 126 alg cases |
| `run_proposal_metrics.py` | Baseline / cosine / spread table |

| Report | Purpose |
|--------|---------|
| `eval_alg_report.json` | Per-case results (locked picker) |
| `proposal_metrics_report.json` | Summary metrics table |
| `ROOT_CAUSE_REPORT.md` | Bottleneck analysis (narrative) |

Regen caches: [Hugging Face](https://huggingface.co/datasets/shreejan6/whowhen-regen-artifacts) — see `ARTIFACTS.md`.

## Setup

```bash
cd experiments
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5:14b
```

## Reproduce

```bash
# Download caches from HF (fast) OR regenerate locally:
hf download shreejan6/whowhen-regen-artifacts --local-dir . --repo-type dataset

python run_eval_alg.py --scores-only
python run_proposal_metrics.py
```

## Locked results (126 alg, qwen2.5:14b)

| Method | Step@1 |
|--------|--------|
| Baseline (no regen) | 7.9% |
| Cosine | 11.9% |
| Spread + tie-break picker | **19.8% (25/126)** |

Step@3 ≈ 52%. Details in `METHOD_REFERENCE.md`.
