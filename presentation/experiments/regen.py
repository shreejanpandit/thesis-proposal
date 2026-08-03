"""Regeneration: one prompt template, two backends (Ollama or OpenAI API)."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from pathlib import Path

from config import (
    API_BASE_URL,
    API_KEY_ENV,
    API_MODEL,
    API_SPEND_FILE,
    BUDGET_USD,
    K,
    MODEL,
    PRICE_PER_MILLION,
    TEMPERATURE,
    USE_SEED,
)
from whowhen_io import agent_steps, load_case

OLLAMA_URL = "http://localhost:11434/api/chat"
OLLAMA_TIMEOUT = 1800
OLLAMA_RETRIES = 3
API_TIMEOUT = 120

# Standard continuation: single rollout replay (thesis main run, locked).
SYSTEM = (
    "You are continuing a saved multi-agent chat log (AutoGen-style multi-agent framework). "
    "Write ONLY the next complete message from the named agent — same depth and format as in the log "
    "(plans, verification, Python/shell code blocks when that agent would normally include them). "
    "If the task appears fully resolved and verified, the agent may reply with exactly: TERMINATE. "
    "Do not give the final task answer unless the conversation already contains a verified result. "
    "Do not explain outside the message. "
    "Do not discuss failure attribution."
)

# --- LOCKED PILOT / COUNTERFACTUAL REGEN (v3_final) ---
# Mechanism: SelfCheckGPT-style alternative sampling at regen time — NOT an LLM judge at score time.
# Target bottleneck: 62% of failures = regen repeats mistake (gt_whole_sim >= 0.65).
# Do NOT add: ground_truth answer, mistake labels, "contains an error?", or A2P judge scaffolding.
PROMPT_DIVERSE_VERSION = "v3_final"
SYSTEM_DIVERSE = (
    "You continue a saved AutoGen multi-agent chat log. "
    "Output ONLY the next complete message from the named agent. "
    "This is counterfactual sampling: one plausible ALTERNATIVE branch from the prefix — "
    "not a replay of this agent's previous wording. "
    "Keep the agent's role and usual format (plans, Python/shell code blocks, TERMINATE only if done). "
    "When the prefix allows multiple valid actions, change substance: "
    "data source (search, file, API, or assumed data), verification steps, tool/code path, or next subgoal. "
    "Paraphrase-only changes are invalid. "
    "No preamble, no meta-commentary, no mention of errors, evaluation, or versions."
)

FRAMEWORK_NOTE = (
    "Log format: agents take turns; Computer_terminal posts execution output; "
    "TERMINATE is a valid one-word message when the agent believes the task is finished."
)

# Max chars of this agent's prior turn in prefix (contrast anchor; label-free).
PRIOR_AGENT_SNIP_CHARS = 1500


def agent_system_prompt(case: dict, agent_name: str) -> str:
    prompts = case.get("system_prompt") or {}
    return prompts.get(agent_name, "").strip()


def _last_message_from_agent(history: list, step_idx: int, agent: str) -> str:
    for i in range(step_idx - 1, -1, -1):
        if history[i].get("name") == agent:
            return history[i].get("content", "").strip()
    return ""


def _diverse_closing_block(agent: str, step_idx: int, prior_from_agent: str) -> list[str]:
    """Final instructions — models attend most to the end of the user prompt."""
    lines = [
        f"=== NEXT: Step {step_idx} — {agent} ===",
        f"Write ONE complete next message from {agent} only.",
        "",
        "Counterfactual rules (mandatory):",
        f"1. Stay in character as {agent}.",
        "2. Plausible alternative branch — do NOT replay this agent's prior turn (see PRIOR_TURN).",
        "3. Change at least ONE substantive element when alternatives exist:",
        "   • data source: web search / real file / API call vs invented or sample data",
        "   • verification: check evidence vs assume prior messages are correct",
        "   • code/tool: different library, URL, filename, query, or algorithm",
        "   • plan: different immediate subgoal or action order",
        "4. Single message body only (prose and/or ``` code blocks). TERMINATE only if truly done.",
        "5. No text outside the agent message.",
    ]
    if prior_from_agent:
        snip = prior_from_agent[:PRIOR_AGENT_SNIP_CHARS]
        if len(prior_from_agent) > PRIOR_AGENT_SNIP_CHARS:
            snip += "\n... [truncated]"
        lines += [
            "",
            "PRIOR_TURN (same agent in prefix — do NOT reproduce or paraphrase):",
            snip,
        ]
    else:
        lines += [
            "",
            "PRIOR_TURN: none — this is this agent's first turn in the prefix.",
            "Do not only restate the manager plan; pick a concrete distinct first action "
            "(e.g. search, load file, run code, or ask for missing evidence).",
        ]
    lines += ["", f"Message from {agent}:"]
    return lines


def build_prompt(case: dict, step_idx: int, conditioned: bool = True, mode: str = "continuation") -> str:
    """Prefix-conditioned continuation. mode: continuation (locked main) | diverse (v3_final pilot)."""
    history = case["history"]
    agent = history[step_idx]["name"]

    if mode == "diverse":
        lines = [
            f"User task:\n{case['question']}",
            "",
        ]
        if conditioned:
            lines.append(FRAMEWORK_NOTE)
            lines.append("")
            role = agent_system_prompt(case, agent)
            if role:
                lines += ["Agent role / system prompt:", role, ""]
        lines += ["Conversation prefix (fixed):", ""]
        for i in range(step_idx):
            e = history[i]
            name = e.get("name", "?")
            lines += [f"Step {i} - {name}:", e["content"], ""]
        prior = _last_message_from_agent(history, step_idx, agent)
        lines += _diverse_closing_block(agent, step_idx, prior)
        return "\n".join(lines)

    lines = [
        "Write ONLY the next complete message from the named agent.",
        "Match the length and style typical for that agent in this log.",
        "",
        f"User question:\n{case['question']}",
        "",
    ]
    if conditioned:
        lines.append(FRAMEWORK_NOTE)
        lines.append("")
        role = agent_system_prompt(case, agent)
        if role:
            lines += ["Agent role / system prompt:", role, ""]
    lines += ["Conversation so far:", ""]
    for i in range(step_idx):
        e = history[i]
        lines += [f"Step {i} - {e.get('name', '?')}:", e["content"], ""]
    lines += [
        f"The next speaker is {agent}.",
        f"Write ONLY the next complete message from {agent}.",
    ]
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


def api_chat(
    user_prompt: str,
    seed: int,
    *,
    system: str | None = None,
    temperature: float | None = None,
    spend_file: Path | None = None,
    budget_usd: float | None = None,
) -> str:
    import os

    from cost_tracker import CostTracker

    api_key = os.environ.get(API_KEY_ENV)
    if not api_key:
        raise RuntimeError(f"Set {API_KEY_ENV} before API regen.")

    tracker = CostTracker(
        path=spend_file or API_SPEND_FILE,
        budget_usd=budget_usd if budget_usd is not None else BUDGET_USD,
        price_per_million=PRICE_PER_MILLION,
    )
    tracker.check_before_call(estimated_input_tokens=(len(system or SYSTEM) + len(user_prompt)) // 4)

    payload = {
        "model": API_MODEL,
        "temperature": temperature if temperature is not None else TEMPERATURE,
        "top_p": 0.9,
        "max_completion_tokens": 2048,
        "messages": [
            {"role": "system", "content": system or SYSTEM},
            {"role": "user", "content": user_prompt},
        ],
    }
    if USE_SEED:
        payload["seed"] = seed

    req = urllib.request.Request(
        f"{API_BASE_URL}/chat/completions",
        data=json.dumps(payload).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    last_err: Exception | None = None
    for attempt in range(OLLAMA_RETRIES):
        try:
            with urllib.request.urlopen(req, timeout=API_TIMEOUT) as resp:
                body = json.loads(resp.read())
                text = body["choices"][0]["message"]["content"].strip()
                usage = body.get("usage", {})
                cost = tracker.record_actual(
                    input_tokens=usage.get("prompt_tokens", 0),
                    output_tokens=usage.get("completion_tokens", 0),
                )
                print(f"    api ${cost:.5f} | {tracker.summary()}", flush=True)
                return text
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"API {e.code}: {e.read().decode(errors='replace')}") from e
        except (TimeoutError, urllib.error.URLError) as e:
            last_err = e
            if attempt + 1 < OLLAMA_RETRIES:
                time.sleep(10 * (attempt + 1))
    raise last_err  # type: ignore[misc]


def ensure_regens(
    case_path: Path,
    out_dir: Path,
    skip_existing: bool,
    backend: str = "ollama",
    k: int = K,
    *,
    prompt_mode: str = "continuation",
    temperatures: list[float] | None = None,
    spend_file: Path | None = None,
    budget_usd: float | None = None,
) -> None:
    """Regenerate agent steps only (Computer_terminal is not scored)."""
    chat = api_chat if backend == "api" else ollama_chat
    system = SYSTEM_DIVERSE if prompt_mode == "diverse" else SYSTEM
    case = load_case(case_path)
    for row in agent_steps(case["history"]):
        step_idx = row["step"]
        step_dir = out_dir / f"step{step_idx}"
        step_dir.mkdir(parents=True, exist_ok=True)
        (step_dir / "real.txt").write_text(row["content"])
        prompt = build_prompt(case, step_idx, mode=prompt_mode)
        (step_dir / "prompt.txt").write_text(prompt)
        (step_dir / "prompt_mode.txt").write_text(
            f"{prompt_mode}:{PROMPT_DIVERSE_VERSION}" if prompt_mode == "diverse" else prompt_mode
        )
        for i in range(k):
            rp = step_dir / f"regen_{i + 1}.txt"
            if skip_existing and rp.exists() and rp.stat().st_size > 0:
                continue
            temp = temperatures[i] if temperatures and i < len(temperatures) else TEMPERATURE
            print(f"  {case_path.stem} step {step_idx} regen {i + 1}/{k} (T={temp})", flush=True)
            if backend == "api":
                rp.write_text(
                    chat(
                        prompt,
                        seed=i,
                        system=system,
                        temperature=temp,
                        spend_file=spend_file,
                        budget_usd=budget_usd,
                    )
                )
            else:
                rp.write_text(chat(prompt, seed=i))
