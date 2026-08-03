"""Paths and hyperparameters — single source of truth."""

from pathlib import Path

ROOT = Path(__file__).parent

# Data (Who&When JSON logs)
DATA_ALG = ROOT / "data" / "whowhen_alg"  # 126 algorithm-generated
DATA_HC = ROOT / "data" / "whowhen_hc"    # 58 hand-crafted
DATA_DIR = DATA_ALG  # backward compatible alias

# Regeneration outputs (never mix providers in one directory)
OUT_QWEN_ALG = ROOT / "ablation_outputs"          # qwen2.5:14b, 126 alg (locked thesis run)
OUT_API_ALG = ROOT / "ablation_outputs_api"       # gpt-4o-mini, 126 alg
OUT_API_HC = ROOT / "ablation_outputs_api_hc"     # gpt-4o-mini, 58 hand-crafted
OUT_PILOT_DIVERSE = ROOT / "ablation_outputs_pilot_diverse"  # 24-case diverse-regen pilot
OUT_DIR = OUT_QWEN_ALG  # backward compatible alias
API_OUT_DIR = OUT_API_ALG

# API billing tracker
API_RUN_DIR = ROOT / "api_run"
API_SPEND_FILE = API_RUN_DIR / "api_spend.json"
PILOT_SPEND_FILE = API_RUN_DIR / "pilot_spend.json"

# Pilot: 24 high-sim failure cases (regen-repeat bucket)
PILOT_CASES_FILE = ROOT / "pilot_cases_24.json"
PILOT_K = 5
PILOT_TEMPERATURES = [0.5, 0.7, 0.9, 1.0, 1.0]
PILOT_BUDGET_USD = 2.0

# Regeneration — shared across Ollama and API (same prompt, same k, same temperature)
K = 3
TEMPERATURE = 0.8

# Ollama (local)
MODEL = "qwen2.5:14b"

# OpenAI API (optional ablation; identical prompt path in regen.py)
API_MODEL = "gpt-4o-mini"
API_BASE_URL = "https://api.openai.com/v1"
API_KEY_ENV = "OPENAI_API_KEY"
USE_SEED = True
PRICE_PER_MILLION = {"input": 0.15, "output": 0.60}
BUDGET_USD = 5.0  # raise to ~25 before hand-crafted API run

# Scoring
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MAIN_METHOD = "spread"
ABLATION_METHOD = "cosine"
MAIN_PICKER = "cosine_tiebreak_5"  # locked: 25/126 step@1 on alg
