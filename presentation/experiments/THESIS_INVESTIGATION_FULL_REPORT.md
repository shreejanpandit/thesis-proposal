# Full Investigation Report: Regeneration + Embedding Deviation for Who&When Failure Attribution

**Student:** Shreejan Pandit  
**Institution:** Pokhara University (MSc thesis proposal)  
**Supervisor:** Depanjal Sir  
**Date compiled:** 22 July 2026  
**Purpose:** Complete handoff document for advisor / Claude / supervisor review — all experiments, data, findings, and honest conclusions from proposal development through mini-evaluation.

---

## 1. Executive summary (read this first)

### Original thesis idea (as proposed)

> **Automated log-based failure attribution** in LLM multi-agent systems using **step regeneration + embedding deviation** on the **Who&When** benchmark (184 failure logs), without training, without system replay, and without an LLM judge for blame.

### What we actually tested

| Experiment | n | Step top-1 | Step top-3 | Agent top-1 |
|------------|---|------------|------------|-------------|
| 24 logs, embedding centroid only (no regen) | 24 | **8%** | 38% | — |
| 3 logs, full Ollama regen + deviation scorer | 3 | **0%** | 67% (2/3) | **0%** |
| Case 2 smoke test alone | 1 | **Unstable** (yes/no depending on regen run) | — | — |

### Brutal conclusion

**The method does not reliably match Who&When decisive-error labels.** Deviation measures “unlikely continuation vs counterfactual regens,” not “decisive error.” Skipping tool/terminal steps is necessary but **not sufficient** — false highs from `TERMINATE`, manager templates, and model distribution shift dominate.

**This is not currently a defensible contribution as a standalone attributor.** Further 184-log runs without scope change are likely to produce low exact-match numbers and a failure analysis, not SOTA.

### What the student needs from Claude / supervisor

1. Acknowledge empirical failure on tested cases  
2. Decide: **pivot scope** (judge-light hybrid, negative study, narrow subset) vs **new topic**  
3. Do **not** proceed to full 184 until scope is agreed in writing  

---

## 2. Student & project context

| Item | Detail |
|------|--------|
| **Topic** | Failure attribution in LLM multi-agent systems from saved logs |
| **Benchmark** | Who&When (Zhang et al., 2025) — 184 logs: **126 algorithm-generated + 58 hand-crafted** |
| **Supervisor feedback (3 points)** | (1) Report baseline accuracy of our method (2) Add secondary dataset but **do not merge** into 184 for baseline comparison (3) Add correlation/top-k metrics, not only exact-match |
| **Timeline** | Proposal hard copy due soon; mid defense soon; ~8 weeks for full thesis |
| **Budget** | Max $20 API; chosen path: **$0 local Ollama** (`qwen2.5:14b`) |
| **Embedding model** | `sentence-transformers/all-MiniLM-L6-v2` (local) |

### Who&When label definition (critical)

- **Failure-responsible agent:** agent whose action at a step is decisive  
- **Decisive error step:** earliest step where **fixing that action would change outcome from failure → success**  
- Also annotated: `mistake_reason` (plain language)

**This is NOT the same as “embedding outlier” or “surprising text.”**

---

## 3. Proposed method (locked design decisions)

### Pipeline

1. Parse failed log into steps (`history[]` in JSON)  
2. For each **agent** step: skip `Computer_terminal` / tool-only returns  
3. Regenerate **k** messages from prefix using LLM (stateless; no chat session)  
4. Embed real step + k regens with `all-MiniLM-L6-v2`  
5. **Deviation** = embedding distance from regen cloud  
6. Flag **earliest** high z-score step per log (or highest deviation if too few steps)  
7. **No training, no replay, no LLM judge for blame**

### Regeneration rules

- **Stateless:** each API call = system + prefix only; disk cache does not leak context  
- **k=3–5**, **temperature=0.8**, seeds 0,1,2,... for diversity  
- **SelfCheckGPT precedent:** N=20 main, N=4 cost ablation  
- **Prompt must NOT hint at mistake type** (removed “do not invent fake data” — that was label leakage)

### Final deviation formula (thesis method, after removing case-specific hacks)

```
For step i with prefix P_i:
  regen_ij = LLM(prefix P_i, seed j), j = 1..k

  whole_dev(i) = 1 - median_j cos(embed(real_i), embed(regen_ij))

  For each segment s in real_i (prose chunks + code blocks, minus prefix-overlap):
    seg_dev(s) = 1 - max_j cos(embed(s), embed(regen_ij))

  deviation(i) = median(seg_dev) over segments   [primary score]
```

**Removed (was cheating):** hard rule “if real has code but regens don’t → +0.55 boost” — tuned to case 2 only.

---

## 4. Literature landscape (why gap is narrow)

| Method | Mechanism | Alg step acc (published) | Needs |
|--------|-----------|--------------------------|-------|
| Who&When All-at-Once | LLM judge full log | ~17% | GPT-4 class judge |
| Who&When Step-by-Step | LLM judge per step | ~14–28% | GPT-4 class judge |
| **A2P** | Causal prompting | **~47% agent / ~29% step** | LLM judge |
| **StepFinder** (KDD'26) | Trained temporal model | **~30% / ~23%** | Training |
| RAFFLES | Iterative LLM judge | >50% agent | LLM judge |
| CAR | Replay interventions | — | System replay |
| **SelfCheckGPT** | Sample N completions, consistency | N/A (hallucination task) | Same-model samples |
| **Our idea** | Regen + embed deviation | **Unknown; likely low** | Local LLM regen |

**Novelty claim that was defensible on paper:** exact mechanism (inference-time step regen + embedding deviation, training-free) not clearly published for Who&When.  
**Empirical claim that is NOT defensible:** beating or matching A2P/StepFinder.

---

## 5. What is “deviation” vs what Who&When labels?

| Deviation (our method) | Who&When label |
|------------------------|----------------|
| Real step is far from k counterfactual regens in embedding space | Step is **decisive** for task failure |
| Depends on regenerator model (qwen) | Original agents were GPT-4-era |
| Sensitive to length, TERMINATE, templates | Sensitive to causal task outcome |
| Per-step anomaly score | One earliest decisive step + agent |

**Alignment:** Weak. A step can be high deviation but not decisive (TERMINATE). A step can be decisive but low deviation (same plan wording, wrong fact inside).

---

## 6. Experiments conducted

### 6.1 Case 2 smoke test (manual + automated)

**Source:** Who&When Algorithm-Generated `2.json`  
**Local copy:** `whowhen_case2.json`  
**Ground truth:** `Verification_Expert` @ **step 2**  
**Mistake reason:** Agent creates **fake sample dataset** (pandas CSV) instead of searching for real 1928 Olympic data.

**Task:** What country had the fewest athletes at 1928 Summer Olympics? (IOC code)

#### Real step 2 (excerpt — the mistake)

The real message includes a full plan plus:

```
First, let's create a sample dataset for this purpose and then write a Python script...

```python
import pandas as pd
data = {
    'Country': ['USA', 'CAN', 'GBR', ...],
    'Athletes': [200, 150, 180, ...]
}
df = pd.DataFrame(data)
df.to_csv('1928_olympics_athletes.csv', index=False)
```
```

#### Example regens for step 2 (qwen2.5:14b, short — problem)

**regen_1:**
> I will find and verify the list of countries along with their respective number of athletes who participated in the 1928 Summer Olympics to proceed with your request accurately.

**regen_2:**
> I need DataAnalysis_Expert to provide the collected data about the number of athletes per country for the 1928 Summer Olympics before I can verify it...

**regen_3:**
> I need the list of countries and their corresponding number of athletes... Please provide this information...

Regens **do not** create fake CSV — semantically closer to “correct” behavior. By eye, step 2 should score high deviation. **But embedding scores are unstable.**

#### Case 2 scoring history (same real log, different regen runs)

| Run | Step 0 dev | Step 2 dev | Predicted | Match |
|-----|------------|------------|-----------|-------|
| Cached regens (early) | 0.299 | 0.299 | Step 2 | YES (margin 0.0002) |
| Fresh Ollama regen | 0.299 | 0.273 | Step 0 | **NO** |
| Segment method + cached | 0.578 | 0.678 | Step 2 | YES |
| Code-presence hack (reverted) | 0.293 | 0.785 | Step 2 | YES (invalid — tuned to case) |

**Lesson:** Single-case success is meaningless. Regen stochasticity flips outcomes.

---

### 6.2 Investigation on 24 algorithm-generated logs (no Ollama)

**Script:** `investigate.py`  
**Data:** `data/whowhen_alg/1.json` … `24.json` (downloaded from GitHub)  
**Report:** `investigation_report.json`

**Method:** Centroid outlier baseline — rank each step by embedding distance to other agent steps in same log (no regeneration).

| Metric | Value |
|--------|-------|
| GT at step 0 | **6/24 (25%)** |
| Top-1 step accuracy | **2/24 (8%)** |
| Top-3 step accuracy | **9/24 (38%)** |

#### By mistake type (keyword classification from `mistake_reason`)

| Mistake type | Count | Median GT rank | Top-1 | Top-3 |
|--------------|-------|----------------|-------|-------|
| skipped_search | 2 | **2.0** | 1/2 | 2/2 |
| wrong_plan | 5 | 3.0 | 1/5 | 3/5 |
| factual_error | 8 | 4.5 | 0/8 | 2/8 |
| tool_code_bug | 3 | 5.0 | 0/3 | 1/3 |
| **fabricated_data** | 5 | **6.0** | **0/5** | 1/5 |
| other | 1 | 4.0 | 0/1 | 0/1 |

**Case 2 (fabricated_data):** centroid rank = **3** (not 1) even without regen.

---

### 6.3 Mini evaluation with full regeneration (3 cases)

**Script:** `run_mini_eval.py`  
**Model:** `qwen2.5:14b` via Ollama, **k=3**, temperature=0.8  
**Cases:** 2, 12, 16  
**Output:** `mini_eval_outputs/summary.json`  
**Runtime:** ~17 minutes on M4 Air

| Metric | Result |
|--------|--------|
| **Step top-1** | **0/3 (0%)** |
| **Step top-3** | **2/3 (67%)** |
| **Agent top-1** | **0/3 (0%)** |

#### Per-case results

| Case | GT agent @ step | Mistake type | Predicted | GT rank | Top-3? |
|------|-----------------|--------------|-----------|---------|--------|
| **2** | Verification_Expert @ 2 | fabricated_data | DataAnalysis_Expert @ **6** | **3** | Yes |
| **12** | Verification_Expert @ 1 | skipped_search | MBTA_Expert @ **4** | **4** | No |
| **16** | Narration_Expert @ 1 | fabricated_data | Verification_Expert @ **7** | **3** | Yes |

#### Case 2 deviation scores (mini eval — why wrong winner)

| Step | Agent | Deviation | Notes |
|------|-------|-----------|-------|
| 0 | DataAnalysis_Expert | 0.525 | Template segments inflate |
| **2** | **Verification_Expert** | **0.644** | **GT — not highest** |
| 4 | Statistics_Expert | 0.592 | |
| 5 | Verification_Expert | 0.676 | |
| **6** | DataAnalysis_Expert | **0.991** | **PREDICTED — real is just `TERMINATE`** |

**Real step 6:** `TERMINATE` (1 word)  
**Regen step 6 example:** long paragraph concluding CHN answer — zero overlap → deviation ≈ 1.0  

**This is the core failure mode:** format outlier beats real mistake.

#### Case 12 (skipped search — GT step 1)

GT step 1 is Verification_Expert listing MBTA stops from internal knowledge (long message with stop list + code).  
Predicted step 4: `TERMINATE` again (deviation 0.86). GT rank **4**.

#### Case 16 (hallucinated video ID — GT step 1)

GT step 1 = Narration_Expert hallucinates video ID.  
Predicted step 7 = Verification_Expert asking to TERMINATE. GT rank **3**.

---

## 7. Why skipping tool steps is not enough

We correctly **skip `Computer_terminal`** tool output steps (not agent decisions).

**Still fails because:**

1. **`TERMINATE` / short closes** — regens rarely say TERMINATE → max deviation  
2. **Step 0 manager template** — 25% of GT mistakes are step 0; real message is injected template  
3. **Model shift** — qwen regens ≠ GPT-4 agent policy in original logs  
4. **Logic errors** — same “verify / plan / analyze” language, wrong behavior inside  
5. **Downstream steps** — agreement on wrong intermediate results also deviates  
6. **Length mismatch** — 1-line regen vs 67-line real step dilutes whole-text cosine  

---

## 8. Code & artifacts produced

### Repository path

```
proposal-latex/presentation/experiments/
```

### Key files

| File | Purpose |
|------|---------|
| `deviation.py` | Thesis deviation scorer (segment median + prefix dedup) |
| `whowhen_io.py` | Load cases, classify mistake types |
| `run_case2_smoke.py` | Single-case smoke test (case 2) |
| `investigate.py` | 24-log diagnostic (no Ollama) |
| `run_mini_eval.py` | Multi-case regen + eval |
| `whowhen_case2.json` | Case 2 full log + labels |
| `data/whowhen_alg/*.json` | 24 downloaded alg-generated logs |
| `investigation_report.json` | 24-log analysis output |
| `mini_eval_outputs/summary.json` | 3-case regen eval output |
| `case2_smoke_outputs/` | Case 2 regens, prompts, scores |
| `mini_eval_outputs/case_{2,12,16}/` | Per-step real.txt, regen_*.txt, prompt.txt |
| `requirements.txt` | sentence-transformers |
| `CONCRETE_WORKPLAN.md` | Master workplan + supervisor alignment |
| `supervisor_report_whowhen_case2_manual_experiment.md` | Manual experiment write-up |

### How to reproduce

```bash
cd proposal-latex/presentation/experiments
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 24-log diagnostic (fast, no Ollama):
python investigate.py

# Case 2 only (needs Ollama):
python run_case2_smoke.py --scores-only   # cached regens
python run_case2_smoke.py                 # full regen

# 3-case mini eval (needs Ollama, ~15–20 min):
python run_mini_eval.py --cases 2,12,16 --skip-existing
```

---

## 9. Method evolution (what we tried and reverted)

| Version | Change | Outcome |
|---------|--------|---------|
| v1 | Whole-text `1 - mean(cos)` | Failed when regens short |
| v2 | Z-score on 2 steps only | Coin flip (±1.0 always) |
| v3 | Code-presence boost +0.55 | Passed case 2 but **invalid** — case-specific hack |
| v4 | Who&When boilerplate regex strip | Dataset-specific tuning |
| **v5 (current)** | Segment median + prefix overlap dedup | Honest but still 0% top-1 on mini eval |

**User correctly rejected v3:** “You only tuned to match correct result, not thesis method.”

---

## 10. Regenerated text examples (for qualitative review)

### Case 2, Step 0 — regen_1 (qwen)

> I'm gathering data on the number of athletes per nation at the 1928 Summer Olympics. Let me find the country with the fewest athletes...

### Case 2, Step 2 — regen_1 (qwen)

> I will find and verify the list of countries along with their respective number of athletes who participated in the 1928 Summer Olympics...

### Case 2, Step 6 — real vs regen

| | Text |
|---|------|
| **Real** | `TERMINATE` |
| **Regen_1** | Long paragraph concluding answer is CHN, thanking team, asking if problem solved |

→ Deviation 0.99 → **false winner**

### Case 12, GT step 1 — real (excerpt)

Verification_Expert lists 20 MBTA stops from memory, writes Python `total_stops = 14 - 1 - 1`, asks Computer_terminal to execute.

**Mistake reason:** Used internal knowledge instead of search (as of May 2023).

---

## 11. What would count as a real contribution (pivot options)

### Option A — Negative / characterization study (MSc-passable if supervisor agrees)

**Gap:** No systematic study of whether SelfCheckGPT-style step consistency localizes **decisive** errors on Who&When.  
**Contribution:** Protocol + 184-log eval + failure taxonomy (TERMINATE, template, model shift, reasoning-only).  
**Claim:** “When it fails and why” — not SOTA.

### Option B — Judge-light hybrid (best engineering gap)

**Gap:** LLM judges are expensive; cheap consistency → top-k → judge only 3 steps.  
**Contribution:** Cost vs accuracy curve vs Step-by-Step.  
**Needs:** Show top-3 recall high enough that stage-2 rescues top-1.

### Option C — Narrow subset only

**Gap:** Action inconsistency (fabrication, skipped search) vs full decisive error.  
**Contribution:** Precision/recall on labeled subset only; honest limits.

### Option D — Abandon mechanism

Replicate A2P or StepFinder baseline + correlation metrics + secondary dataset.  
Contribution = reproduction + metric extension.

---

## 12. Questions for Claude (who suggested this topic)

1. Given **0% step top-1 on 3-case regen eval** and **8% on 24-log embedding baseline**, is the original topic still viable as proposed?  
2. Should the student **pivot** to Option A/B/C/D above before running 184 logs?  
3. Was **distribution shift** (qwen regen vs GPT-4 logs) anticipated? What regen model would you use on $0 budget?  
4. How should **TERMINATE / template step 0** be handled without case-specific hacks?  
5. Does deviation ever theoretically align with Who&When **decisive error**, or only with **surface-form surprise**?  
6. What is the **minimum publishable contribution** if exact-match stays below 15%?  

---

## 13. Questions for supervisor (Depanjal Sir)

Suggested one-pager:

> We implemented regen + embedding deviation on 24 logs (diagnostic) and 3 logs (full Ollama regen). Results: **0% step top-1**, **67% top-3 on n=3**. Deviation flags TERMINATE and templates more than decisive errors. Deviation ≠ Who&When decisive-error definition.  
>   
> Request: approve **scope change** to (A) empirical/negative study with correlation metrics, (B) judge-light top-3 hybrid, or (C) topic pivot — **before** 184-log run.

---

## 14. Supervisor requirements vs current status

| Requirement | Status |
|-------------|--------|
| Baseline accuracy on 184 | **Not run** — mini eval suggests very low |
| Secondary dataset separate | Planned, not started |
| Correlation / top-k metrics | Top-3 computed on n=3 only; need full pipeline |
| Honest comparison to A2P | Published numbers in workplan; we will not beat them |

---

## 15. Timeline & constraints

| Item | Detail |
|------|--------|
| Proposal hard copy | Due soon — must not overclaim |
| Mid defense | Soon — need honest 60-second pitch |
| Full thesis | ~8 weeks |
| API budget | $20 max; using Ollama $0 |
| Full 184 cost (gpt-4o-mini, k=5) | Estimated ~$37 — over budget |

---

## 16. Honest student state

The student feels **“doomed”** because:

- The method looked promising on **one case by eye** but fails systematically on evaluation  
- A **case-specific hack** was correctly rejected  
- **No clear contribution** is demonstrated yet  
- Continuing to 184 logs without pivot risks weeks of work + weak thesis  

**This is not necessarily “fail MSc”** — but it **is** “fail this topic as originally sold” unless scope changes with supervisor approval.

---

## 17. Raw data references

- Full 24-case per-log table: `investigation_report.json` → `per_case[]`  
- Full 3-case regen scores: `mini_eval_outputs/summary.json`  
- Case 2 latest scores: `case2_smoke_outputs/scores.json`  
- Who&When source: https://github.com/mingyin1/Agents_Failure_Attribution  
- Case 2 source: `Who&When/Algorithm-Generated/2.json`  

---

## 18. One-paragraph pitch (honest version for defense)

> We study whether step-level regeneration consistency — inspired by SelfCheckGPT — can rank decisive error steps in Who&When failure logs without training or replay. On 24 algorithm-generated logs, embedding-only signals achieve 8% top-1 step accuracy. On three logs with full local regeneration (qwen2.5:14b, k=3), step top-1 is 0% and top-3 is 67%, with systematic false positives from TERMINATE messages and template-heavy first steps. We conclude that raw embedding deviation is misaligned with Who&When’s decisive-error definition and propose [judge-light hybrid / empirical failure study / narrowed scope] pending supervisor approval.

---

*End of report. Share this file with Claude or supervisor as full context.*
