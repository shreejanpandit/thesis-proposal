"""Paths and hyperparameters."""

from pathlib import Path

ROOT = Path(__file__).parent

DATA_ALG = ROOT / "data" / "whowhen_alg"
DATA_HC = ROOT / "data" / "whowhen_hc"
DATA_DIR = DATA_ALG

OUT_DIR = ROOT / "ablation_outputs"

K = 3
TEMPERATURE = 0.8
MODEL = "qwen2.5:14b"

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAIN_METHOD = "spread"
ABLATION_METHOD = "cosine"
