"""Prefix-conditioned regeneration via Ollama (qwen2.5:14b)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from config import K, MODEL, TEMPERATURE
from whowhen_io import agent_steps, load_case

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 1800
OLLAMA_RETRIES = 3

SYSTEM = (
    "You are continuing a saved multi-agent chat log (AutoGen-style). "
    "Write ONLY the next complete message from the named agent. "
    "Match the depth and format used in the log (plans, code blocks, TERMINATE when done). "
    "Do not explain outside the message."
)

FRAMEWORK_NOTE = (
    "Agents take turns; Computer_terminal posts tool output; "
    "TERMINATE is valid when the task is finished."
)


def agent_system_prompt(case: dict, agent_name: str) -> str:
    return (case.get("system_prompt") or {}).get(agent_name, "").strip()


def build_prompt(case: dict, step_idx: int) -> str:
    history = case["history"]
    agent = history[step_idx]["name"]
    lines = [
        "Write ONLY the next complete message from the named agent.",
        "",
        f"User question:\n{case['question']}",
        "",
        FRAMEWORK_NOTE,
        "",
    ]
    role = agent_system_prompt(case, agent)
    if role:
        lines += ["Agent role:", role, ""]
    lines += ["Conversation so far:", ""]
    for i in range(step_idx):
        e = history[i]
        lines += [f"Step {i} - {e.get('name', '?')}:", e["content"], ""]
    lines += [f"The next speaker is {agent}.", f"Write ONLY the next message from {agent}."]
    return "\n".join(lines)


def ollama_chat(user_prompt: str, seed: int) -> str:
    payload = {
        "model": MODEL,
        "stream": False,
        "options": {
            "temperature": TEMPERATURE,
            "top_p": 0.9,
            "seed": seed,
            "num_predict": 2048,
            "num_ctx": 8192,
        },
        "messages": [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        OLLAMA_URL,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(OLLAMA_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=OLLAMA_TIMEOUT) as resp:
                return json.loads(resp.read())["message"]["content"].strip()
        except (TimeoutError, urllib.error.URLError) as e:
            last_err = e
            if attempt + 1 < OLLAMA_RETRIES:
                time.sleep(30 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def ensure_regens(case_path: Path, out_dir: Path, skip_existing: bool) -> None:
    """Regenerate each agent step (k=3). Skips Computer_terminal."""
    case = load_case(case_path)
    for row in agent_steps(case["history"]):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "real.txt").write_text(row["content"])
        prompt = build_prompt(case, step_idx)
        (step_dir / "prompt.txt").write_text(prompt)
        for i in range(K):
            rp = step_dir / f"regen_{i + 1}.txt"
            if skip_existing and rp.exists() and rp.stat().st_size > 0:
                continue
            print(f"  {case_path.stem} step {step_idx} regen {i + 1}/{K}", flush=True)
            rp.write_text(ollama_chat(prompt, seed=i))
