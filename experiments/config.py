"""Paths and hyperparameters."""

from pathlib import Path

ROOT = Path(__file__).parent

DATA_ALG = ROOT / "data" / "whowhen_alg"
DATA_HC = ROOT / "data" / "whowhen_hc"

OUT_ALG = ROOT / "ablation_outputs"
OUT_HC = ROOT / "ablation_outputs_hc"

# backward compatible aliases
DATA_DIR = DATA_ALG
OUT_DIR = OUT_ALG

SPLITS = {
    "alg": {"data": DATA_ALG, "out": OUT_ALG, "report": "eval_alg_report.json"},
    "hc": {"data": DATA_HC, "out": OUT_HC, "report": "eval_hc_report.json"},
}

K = 3
TEMPERATURE = 0.8
MODEL = "qwen2.5:14b"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAIN_METHOD = "spread"
ABLATION_METHOD = "cosine"
