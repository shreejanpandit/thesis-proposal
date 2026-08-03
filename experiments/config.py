"""Paths and hyperparameters — single source of truth."""

from pathlib import Path

ROOT = Path(__file__).parent

# Data (Who&When JSON logs)
DATA_ALG = ROOT / "data" / "whowhen_alg"  # 126 algorithm-generated
DATA_HC = ROOT / "data" / "whowhen_hc"    # 58 hand-crafted
DATA_DIR = DATA_ALG

# Regeneration outputs (never mix providers in one directory)
OUT_QWEN_ALG = ROOT / "ablation_outputs"
OUT_API_ALG = ROOT / "ablation_outputs_api"
OUT_API_HC = ROOT / "ablation_outputs_api_hc"
OUT_DIR = OUT_QWEN_ALG
API_OUT_DIR = OUT_API_ALG

# API billing tracker (optional gpt-4o-mini ablation)
API_RUN_DIR = ROOT / "api_run"
API_SPEND_FILE = API_RUN_DIR / "api_spend.json"

# Regeneration — shared across Ollama and API
K = 3
TEMPERATURE = 0.8

# Ollama (local, locked thesis run)
MODEL = "qwen2.5:14b"

# OpenAI API (optional ablation; same prompts in regen.py)
API_MODEL = "gpt-4o-mini"
API_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV = "OPENAI_API_KEY"
USE_SEED = True
PRICE_PER_MILLION = {"input": 0.15, "output": 0.60}
BUDGET_USD = 5.0

# Scoring
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAIN_METHOD = "spread"
ABLATION_METHOD = "cosine"
MAIN_PICKER = "cosine_tiebreak_5"  # locked: 25/126 step@1 on alg
