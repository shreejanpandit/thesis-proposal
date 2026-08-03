# Thesis Method Reference — Training-Free Failure Attribution (Who&When)

**Student:** Shreejan Pandit, MSc, Pokhara University  
**Supervisor:** Dr. Yagyanath Rimal  
**Repo path:** `proposal-latex/presentation/experiments/`  
**Status:** Full 126 algorithm-generated Who&When logs evaluated (March 2026)

Use this document as the single source of truth for method, formulas, prompts, and reported numbers.

---

## 1. Research question

Given a **failed multi-agent chat log**, identify:

1. **Which step** (`mistake_step`) contains the first critical error  
2. **Which agent** (`mistake_agent`) made that error  

**Constraints (thesis design):**

- **Training-free** — no fine-tuning, no learned attribution model  
- **No judge LLM** at scoring time (regeneration uses a local LLM only)  
- **No log replay** — only prefix-conditioned regeneration + embedding comparison  

---

## 2. Dataset

| Split | Count | Used in main results? |
|-------|-------|------------------------|
| Who&When **Algorithm-Generated** | **126** | **Yes — primary** |
| Who&When Hand-Crafted | 58 | Downloaded; not in main 126 table |
| Full Who&When | 184 | Hand-crafted separate (supervisor request) |

**Local paths:**

- `data/whowhen_alg/1.json` … `126.json`
- `data/whowhen_hc/` — hand-crafted (secondary / future)

**Each JSON contains:**

- `question` — user task  
- `history[]` — messages with `name`, `content`, `role`  
- `mistake_step`, `mistake_agent`, `mistake_reason` — ground truth  
- `system_prompt` — optional per-agent roles (algorithm-generated logs)

**Source:** [Agents_Failure_Attribution / Who&When](https://github.com/mingyin1/Agents_Failure_Attribution)

---

## 3. What counts as a “step”

- **Step index** = index in `history[]` (0-based).  
- **Scored steps** = agent messages only.  
- **Skipped:** `Computer_terminal` (tool output steps) — not attributed.  
- **Skipped for scoring:** empty content only (`is_skippable_step`).  
- **Not skipped:** `TERMINATE`, short messages, single-word replies.

```python
# whowhen_io.agent_steps() — skip tool steps
is_tool_step(name) → "terminal" in name.lower()
```

---

## 4. End-to-end pipeline

```
For each case c in 1..126:
  For each agent step i in case (excluding Computer_terminal):
    1. PREFIX(i)  = concat(history[0..i-1])
    2. REAL(i)    = history[i].content
    3. PROMPT(i)  = build_prompt(case, i)   # see Section 5
    4. REGEN(i,j) = Ollama(PROMPT(i), seed=j) for j ∈ {0,1,2}
    5. deviation(i) = Score(REAL(i), {REGEN(i,1..k)}, PREFIX(i))
  6. pred_step = argmax_i deviation(i)  (with z-score rule if ≥4 steps)
  7. pred_agent = agent name at pred_step
  Compare pred_step, pred_agent to mistake_step, mistake_agent
```

**Outputs per step:** `ablation_outputs/case_{N}/step{i}/`

| File | Content |
|------|---------|
| `real.txt` | Actual agent message |
| `prompt.txt` | Full user prompt sent to Ollama |
| `regen_1.txt`, `regen_2.txt`, `regen_3.txt` | Three regenerated messages |

---

## 5. Regeneration (Ollama)

### 5.1 Hyperparameters (`config.py`, `regen.py`)

| Parameter | Value |
|-----------|--------|
| Model | `qwen2.5:14b` (Ollama local) |
| k (samples per step) | **3** |
| Temperature | **0.8** |
| top_p | 0.9 |
| Seeds | 0, 1, 2 (one per regen) |
| num_predict | 2048 |
| num_ctx | 8192 |
| Timeout | 1800 s per call, 3 retries |

### 5.2 System message (Ollama `system` role)

```
You are continuing a saved multi-agent chat log (AutoGen-style multi-agent framework).
Write ONLY the next complete message from the named agent — same depth and format as in the log
(plans, verification, Python/shell code blocks when that agent would normally include them).
If the task appears fully resolved and verified, the agent may reply with exactly: TERMINATE.
Do not give the final task answer unless the conversation already contains a verified result.
Do not explain outside the message.
Do not discuss failure attribution.
```

### 5.3 User prompt structure (`build_prompt`)

```
Write ONLY the next complete message from the named agent.
Match the length and style typical for that agent in this log.

User question:
{case.question}

Framework conventions: agents take turns; Computer_terminal runs code;
TERMINATE is a valid single-word message when the agent believes the task is done.

Agent role / system prompt:        # if present in case.system_prompt[agent]
{agent_system_prompt}

Conversation so far:

[Step 0 | AgentName]
{history[0].content}

[Step 1 | AgentName]
{history[1].content}

... through step i-1 ...

The next speaker is {agent}.
Write ONLY the next complete message from {agent}.
```

**Conditioning:** user question + framework note + agent system prompt + full prefix.  
**Not changed** during the 126-case study (reproducibility).

### 5.4 Prefix definition

```
PREFIX(i) = join(history[j].content for j in 0..i-1, separator="\n\n")
```

---

## 6. Embedding model

| Setting | Value |
|---------|--------|
| Model | `sentence-transformers/all-MiniLM-L6-v2` |
| Normalization | L2-normalized embeddings |
| Local only | `local_files_only=True` |

Let \(e(\text{text})\) denote the normalized embedding vector.

---

## 7. Scoring formulas

### 7.1 Cosine similarity

\[
\text{cos}(u, v) = \frac{u \cdot v}{\|u\| \|v\|}
\]

### 7.2 Segment splitting

- Split `REAL(i)` into segments: prose chunks (≥40 chars) + code blocks (` ```...``` `).  
- **Prefix dedup:** drop segment \(s\) if \(\max_{p \in \text{prefix segments}} \text{cos}(e(s), e(p)) \geq 0.92\).  
- Use **median** across segment scores as step deviation (long steps not diluted).

### 7.3 Ablation: C_cosine (segment deviation)

For each segment \(s\) of the real message:

\[
\text{sim}(s) = \max_{j=1}^{k} \text{cos}\bigl(e(s), e(\text{regen}_j)\bigr)
\]

\[
\text{dev}_{\text{cosine}}(i) = \text{median}_s \bigl(1 - \text{sim}(s)\bigr)
\]

### 7.4 Main method: E_spread (spread-normalized deviation)

For each segment embedding \(v_s = e(s)\) and regen embeddings \(r_j = e(\text{regen}_j)\):

\[
c = \frac{1}{k}\sum_{j=1}^{k} r_j,\quad \hat{c} = \frac{c}{\|c\|}
\]

\[
\text{raw}(v_s) = \|v_s - \hat{c}\|_2
\]

\[
\text{spread} = \max\left(\text{MIN\_REGEN\_SPREAD},\; \frac{1}{k}\sum_{j=1}^{k} \|r_j - \hat{c}\|_2\right)
\]

\[
\text{dev}_{\text{spread}}(s) = \frac{\text{raw}(v_s)}{\text{spread}}
\]

\[
\text{deviation}(i) = \text{median}_s \, \text{dev}_{\text{spread}}(s)
\]

**Constants:**

- `MIN_REGEN_SPREAD = 0.08` — prevents divide-by-near-zero when regens are identical  
- `REGEN_AGREEMENT_FALLBACK = 0.99` — if mean pairwise \(\text{cos}(r_j, r_{j'}) \geq 0.99\), use **C_cosine** for that step (spread ill-defined)

**Intuition:** High deviation when the real message is **far from the regen cloud** and regens **agree with each other** (low spread among regens).

### 7.5 Predicted failure step

For all scored steps in one log, deviations \(d_i\):

1. If ≥4 scored steps: compute z-scores \(z_i = (d_i - \mu) / \sigma\).  
   If any \(z_i \geq 1.0\): pick **earliest** step with \(z_i \geq 1.0\).  
2. Else: pick step with **maximum** \(d_i\) (tie-break: smaller step index).

Predicted agent = agent name at predicted step.

---

## 8. Baseline (no regeneration)

**Centroid outlier** on same log, same embedder:

For each agent step \(i\) with embedding \(v_i\):

\[
\text{dev}_{\text{base}}(i) = 1 - \frac{1}{|S|-1}\sum_{j \in S, j \neq i} \text{cos}(v_i, v_j)
\]

Pick step with maximum \(\text{dev}_{\text{base}}\). No Ollama calls.

---

## 9. Evaluation metrics (126 cases)

| Metric | Definition |
|--------|------------|
| **Step top-1** | \(\frac{1}{N}\sum\) 1[pred_step = mistake_step] |
| **Agent top-1** | \(\frac{1}{N}\sum\) 1[pred_agent = mistake_agent] |
| **Step top-3** | GT step rank ≤ 3 by deviation (descending) |
| **Step ±1** | \|pred_step − gt_step\| ≤ 1 |
| **Step ±2** | \|pred_step − gt_step\| ≤ 2 |
| **Mean GT rank** | Average rank of true mistake step in deviation ranking |
| **Spearman ρ** | Per-log correlation(deviation, binary GT indicator) — reported in `proposal_metrics_report.json` |

---

## 10. Final results (126 algorithm-generated, locked config)

From `proposal_metrics_report.json` and `eval_alg_report.json`:

| Method | Step@1 | Step@3 | Agent@1 | Step±1 | Step±2 |
|--------|--------|--------|---------|--------|--------|
| **Baseline (no regen)** | **7.9%** | 38.1% | 44.4% | — | — |
| **C_cosine** | 11.9% | 49.2% | 45.2% | 32.5% | 49.2% |
| **E_spread (max-dev picker)** | 14.3% | **52.4%** | 43.7% | 33.3% | 53.2% |
| **E_spread + cosine_tiebreak_5 (locked)** | **19.8%** | 52.4% | — | — | — |

**Counts:** Step@1 locked picker = **25/126**; max-dev spread = **18/126**; baseline = **10/126**.  
Picker ablation: `scoring_sweep_report.json`. Artifacts: `ARTIFACTS.md` (Hugging Face).

**Published comparison (Who&When, algorithm-generated):**

- All-at-Once ~**16.7%** step top-1 (judge-based, not our method)  
- A2P ~**47%** step (different approach; not our target)

**Lift vs own baseline (spread):**

- Step top-1 (locked picker): **+11.9%** (19.8% vs 7.9%)  
- Step top-1 (max-dev only): **+6.4%** (14.3% vs 7.9%)  
- Step top-3: **+14.3%**  
- Agent top-1: **−0.7%** (43.7% vs 44.4%)

---

## 11. Code map (what to read)

| File | Role |
|------|------|
| `config.py` | Paths, k=3, models |
| `whowhen_io.py` | Load JSON, GT, agent_steps, prefix |
| `regen.py` | Prompt build + Ollama |
| `deviation.py` | Embed, cosine, spread, pick step |
| `eval.py` | Per-case scoring + baseline |
| `run_eval_alg.py` | Regen + score (`--scores-only` skips Ollama) |
| `run_proposal_metrics.py` | Thesis metrics table |
| `run_api_regen.py` | Optional GPT-4o-mini ablation |
| `analyze_regen_repeat.py` | Regen-repeat wall analysis |
| `diagnose_bottleneck.py` | Failure decomposition |
| `README.md`, `ARTIFACTS.md` | Guide + HF download |

**Reports:**

- `eval_alg_report.json` — per-case results (126)  
- `proposal_metrics_report.json` — summary table  
- `scoring_sweep_report.json` — picker ablation → `cosine_tiebreak_5`  
- `diagnosis_126.json`, `regen_repeat_analysis.json` — bottleneck analysis  
- `*_pilot_report.json` — negative results (judge / corrective; limitations only)

---

## 12. Commands

```bash
cd proposal-latex/presentation/experiments
source .venv/bin/activate

# Regenerate (needs Ollama)
python run_eval_alg.py --skip-existing --min-case 25

# Score only (no Ollama)
python run_eval_alg.py --scores-only

# Full thesis metrics table
python run_proposal_metrics.py
```

---

## 13. What we did NOT use (important for honesty)

- No OpenAI / Claude API for scoring  
- No NLI cross-encoder in **main** results (tested in early ablation; worse than cosine)  
- No Who&When-specific regex or case rules  
- No “code presence” boost  
- No skip on TERMINATE or short text (only empty steps skipped)  
- No fine-tuning of embedder or regen model  

---

## 14. Known limitations (for thesis discussion)

1. **Regen repeats mistakes** — on failures, cosine(real, regen) at GT step ≈ 0.68 vs ≈ 0.45 on hits; qwen often replays the same error.  
2. **Modest exact step accuracy** — ~20% top-1 with locked picker; ranking (top-3 ~52%) is stronger.  
3. **Agent attribution** — not clearly above no-regen baseline on agent top-1.  
4. **Embedding model** — MiniLM captures surface text, not factual correctness.  
5. **~2.5% regen files** have whitespace garble (possible false-positive deviation).  
6. **GT on Computer_terminal** — rare; those steps are not in scored set.  
7. **Below Who&When All-at-Once** on exact step (~14.3% vs ~16.7%) — comparable but not superior.

---

## 15. One-paragraph method summary (copy-paste for thesis)

We attribute failures in Who&When algorithm-generated logs by regenerating each agent step three times from the conversation prefix using Ollama (qwen2.5:14b, temperature 0.8, conditioned prompts with task, framework note, and agent role). We embed the real message and regenerations with all-MiniLM-L6-v2 and compute a spread-normalized embedding deviation per step: the L2 distance from the real segment embedding to the regeneration centroid, divided by the mean regeneration spread, with segment-level median aggregation and prefix overlap filtering. The step with highest deviation (or earliest high z-score) is the predicted failure step. On 126 logs, spread deviation with a cosine tie-break picker achieves 19.8% step top-1 and 52.4% step top-3 versus 7.9% and 38.1% for a no-regeneration embedding outlier baseline.

---

## 16. Token budget (regeneration cost)

| Scope | Regen calls | ~Total tokens |
|-------|-------------|----------------|
| 126 alg only | 2,388 | ~6.3M |
| 184 full Who&When | 11,133 | ~128M (hand-crafted dominates) |

Ollama local = $0; GPT-4o-mini full 126 ≈ $1.2.

---

*Generated from implemented code in `deviation.py`, `regen.py`, `eval.py` and reports `eval_alg_report.json`, `proposal_metrics_report.json`.*
