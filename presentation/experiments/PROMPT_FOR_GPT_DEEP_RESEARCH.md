# GPT Deep Research Prompt — Failure Step + Agent Attribution (Who&When)

**Instructions for you (human):** Copy everything below the horizontal rule into GPT (Deep Research / o3 / similar). Do **not** edit the numbers unless your local `eval_alg_report.json` has changed. Run 2–3 times on different days; compare answers — do not treat any single run as gospel.

---

## ROLE

You are a **critical** ML systems + NLP research advisor reviewing an **MSc thesis in progress** (not a greenfield proposal). Your job is to:

1. State what the **honest target** should be given the evidence below.
2. Recommend what method to **pursue vs abandon** for the remaining thesis time (~2–4 months).
3. Be **brutally honest** — if the current direction is weak, say so with evidence.
4. **Do not** give generic “build an execution graph + counterfactual replay + LLM judge” advice unless you explain **cost, feasibility, and expected lift on THIS benchmark** with THIS budget.
5. Acknowledge that your own output is **non-deterministic** — give **ranges**, **confidence levels**, and **falsifiable predictions**, not single heroic percentages.
6. Separate: **(A) publishable MSc thesis**, **(B) competitive SOTA**, **(C) engineering product** — they are different targets.

---

## STUDENT CONTEXT

- **Student:** Shreejan Pandit, MSc (Pokhara University), supervisor Dr. Yagyanath Rimal
- **Task:** Automatically identify **failure step** and **responsible agent** from a **failed multi-agent LLM execution log**
- **Benchmark:** [Who&When](https://arxiv.org/abs/2407.11511) — 126 algorithm-generated (alg) + 58 hand-crafted (HC) failure logs with GT `mistake_step`, `mistake_agent`, `mistake_reason`
- **Constraint:** Started as **training-free** (no fine-tuning). ~**$5 OpenAI API budget** total; local Ollama for regen. HC eval not run yet (~$19 if full API regen).
- **Original proposal idea:** Prefix-conditioned **regeneration** (SelfCheckGPT-style) + **embedding deviation**; flag **first** step where real deviates from regens; **stop** regen after first flag. **Implementation diverged** (batch regen all steps, global ranking).

---

## WHAT WE ACTUALLY BUILT (LOCKED PIPELINE)

### Data & infra
- 126 alg JSON logs in `data/whowhen_alg/`
- Cached qwen regens: `ablation_outputs/` (qwen2.5:14b, k=3, temp=0.8, per agent step)
- Cached API regens: `ablation_outputs_api/` (gpt-4o-mini, same prompts, 126 alg)
- Embedder: `sentence-transformers/all-MiniLM-L6-v2`
- Scoring code: `deviation.py`, `eval.py`, `regen.py`

### Core method (Stage 1 — embedding + regen consistency)
For each **agent step** \(i\) with conversation prefix \(P_i\):
1. Regenerate message \(k=3\) times from \(P_i\) (same prompt: task, agent role, framework note)
2. Embed real message + regens (segment split, prefix-overlap filter)
3. **Spread deviation:** L2 distance from real embedding to regen centroid, normalized by regen spread (fallback to cosine when regens nearly identical)
4. **Pick predicted step** (evolved):
   - **Old (`max_dev`):** earliest z≥1 if ≥4 steps, else highest deviation → **18/126 (14.3%)**
   - **Current (`prefix_z_lo`):** walk steps in order; first step with prefix z≥0.75 vs prior steps; else fallback → **22/126 (17.5%)**

### Results table (126 alg, locked regens)

| Method | Step@1 | Step@3 | Agent@1 | Notes |
|--------|--------|--------|---------|-------|
| Baseline (no regen, centroid outlier) | 7.9% (10/126) | 38.1% | 44.4% | Same embedder |
| Cosine (1 − mean cos to regens) | 11.9% (15/126) | 49.2% | 45.2% | Ablation |
| Spread (main scorer) + old picker | 14.3% (18/126) | 52.4% | 43.7% | Locked in early report |
| Spread + **prefix_z_lo** picker | **17.5% (22/126)** | **52.4%** | ~45% | **Best free method** |
| Max-dev ensemble (qwen∪api per step) | 17.5% (22/126) | — | — | Same as prefix_z_lo alone |
| Oracle union (spread OR cosine OR max_regen) | 23.0% (29/126) | — | — | **Ceiling analysis only** (uses GT to pick scorer) |

### Literature anchors (alg step@1, approximate)
- Who&When **All-at-Once** judge: ~**16.7%**
- **StepFinder** (trained): ~**29.6%** alg / ~**23%** HC
- **A2P** (heavy judge): ~**47%** alg
- Our **17.5%** is training-free, no full-log judge at inference

### Failure decomposition (`diagnosis_126.json`, ~108 wrong @ 18/126 baseline; similar @ 22/126)
| Bucket | ~Cases | Mechanism |
|--------|--------|-----------|
| **Regen-repeat** | ~67 | At GT step, regen copies mistake (cos≥0.65) → low deviation |
| **Competitive ranking** | ~48 | GT in **top-3** by deviation but not #1 |
| **Z-picker edge** | ~2 | GT has max dev but earlier step picked |
| **Unscorable GT** | 2 | GT on Computer_terminal output (cases 14, 59) |

**Key insight:** Method measures **distributional surprise vs counterfactual regens**, NOT factual wrongness or “decisive error” (Who&When definition: earliest step whose fix would flip failure→success).

---

## EXPERIMENTS ALREADY RUN (DO NOT RE-RECOMMEND BLINDLY)

| Experiment | Result | Verdict |
|------------|--------|---------|
| Diverse regen prompts (24 hard cases, k=5, API) | GT sim dropped but **4/24** hits vs 2/24 API baseline | **Do not scale to 126** |
| Repeat-aware scoring `spread*(1-min_sim)` | Hurt accuracy | Rejected |
| Repeat bonus `spread + 2*(1-min_sim)` when sim≥0.65 | **20/126** on qwen | Small gain; not locked |
| **Top-3 rerank pilot** (45 pool: top3 hit, stage-1 miss) | Judge **+9/45** in pool | Promising locally |
| **Full-126 always-judge** top-3 (gpt-4o-mini) | **18/126** (−4 vs stage-1) | **13 regressions**, 9 flips — **worse globally** |
| **Margin trigger** judge (<5% dev margin) | **22/126** (ties stage-1, 21 judge calls) | No gain |
| Oracle hybrid (judge only ranking pool) | **31/126** projected | **Not deployable** (needs GT to know pool) |
| Pool k=6 regens | 17/126 | Worse than max-dev |
| NLI cross-encoder (early) | Worse than cosine | Abandoned |

**API spend so far:** ~$1.30 full 126 API regen + ~$0.01 top-3 pilot + ~$0.02 hybrid eval ≈ **under $2**.

---

## IMPLEMENTATION GAPS vs ORIGINAL PROPOSAL

| Proposal | Implemented? |
|----------|--------------|
| Regen k counterfactuals per step | Yes |
| Embedding deviation | Yes |
| First deviation in log order | **Partly** (`prefix_z_lo`) |
| Stop regen after first flag | **No** (all steps regen’d) |
| Execution graph | **No** |
| Dependency backtracking | **No** |
| Counterfactual replay | **No** |
| Tool success / constraint signals | **No** |
| Natural language explanation | **No** |

---

## ALTERNATIVE ARCHITECTURE (FROM ANOTHER LLM — EVALUATE CRITICALLY)

Someone suggested this pipeline:

```
Failed Log → Log Parser → Execution Graph
    ├─ Static Analyzer (tool failures, constraints, contradictions, …)
    └─ LLM Judge
         → Candidate Generator (top-k suspicious steps)
         → Counterfactual Replay (fix step, replay pipeline)
         → Dependency Backtracking
         → Root Cause Ranking + Explanation
```

**Your job:** Do NOT praise this by default. For **Who&When + our budget + MSc timeline**, assess:
- What is **worth doing** vs **thesis scope creep**?
- What is **feasible without re-running 126 full agent trajectories** (logs are static; replay may be impossible)?
- Where does our **existing top-3 ranking (52%)** fit in “candidate generation”?
- Is **counterfactual replay** realistic when we only have frozen logs, not live agents?

---

## OPEN QUESTIONS FOR YOU (GPT)

### 1. Target setting
Given our **actual numbers**, what should the **realistic** thesis targets be?
- Step@1: ? (we have 17.5% free, 29/126 oracle ceiling, StepFinder 29.6% trained)
- Step@3: ? (we have 52.4%)
- Agent@1: ? (weak, ~44–45%)
- Is **step@3 + analysis** a defensible MSc contribution if step@1 stays ~18–22%?

### 2. Method decision (pick ONE primary path for remaining time)
Evaluate these options **with expected lift ranges** and **weeks of effort**:

| Option | Description |
|--------|-------------|
| **A. Lock & write** | Report 17.5% + bottleneck study + limitations; skip HC or minimal HC |
| **B. Free scoring only** | Repeat bonus, better picker, rerank rules on cached regens — ceiling ~20–23%? |
| **C. Selective judge** | Judge only when (d1−d2)/d1 < ε or top-3 margin — we saw <5% ties at 22/126 |
| **D. Better regen** | API/diverse regen on GT-step or all steps — cost vs regen-repeat fix |
| **E. Graph + static signals** | Parse Who&When logs into graph; tool/code/TERMINATE heuristics — no replay |
| **F. Counterfactual replay** | Re-execute pipeline after patching one step — feasibility on frozen logs? |
| **G. Train something small** | Ranker on deviation features, or fine-tune embedder — breaks training-free claim |
| **H. Pivot benchmark/task** | Narrow to subset (e.g. factual_error only) or different dataset |

**Deliver:** Ranked top 3 options with **P(step@1 gain)**, **effort weeks**, **thesis risk**.

### 3. Brutal honesty
- Is **17.5% training-free** a **passable MSc** result in 2026 given StepFinder/A2P?
- Is our method **novel** or **incremental**? What is the **one sentence** contribution if we stop now?
- What would a **hostile reviewer** say? Write 3 bullet objections and how to address each **with evidence we already have**.

### 4. Concrete next 2 weeks
- **Maximum 3 experiments** — each with: hypothesis, exact N cases, metric, **continue/stop threshold**
- **Do-not-do list** (things that sound good but failed or can't work on static logs)

### 5. Thesis structure
- Suggested chapter outline mapping **what we did** → **what we learned** → **what we did not do and why**
- One paragraph **abstract** draft that does **not** oversell

---

## OUTPUT FORMAT (STRICT)

```markdown
## Executive verdict (3 sentences, no hedging fluff)

## Realistic targets (table: metric | conservative | optimistic | evidence)

## Recommended path (ONE primary + ONE backup)
- Why not the others (1 line each)

## Expected outcomes (ranges, not point estimates)
- Step@1: X–Y% with 70% confidence because …

## Hostile reviewer (3 objections + rebuttals)

## Next 2 weeks (max 3 experiments, with stop rules)

## Do-not-do list

## Abstract draft (120 words, honest)

## Confidence & limitations of THIS advice
(state what you might be wrong about; note your output is non-deterministic)
```

---

## DATA FILES (if you need to reason about specifics)

- `eval_alg_report.json` — per-case results
- `diagnosis_126.json` — failure buckets
- `hybrid_eval_report.json` — judge regressions/flips
- `top3_rerank_pilot_report.json` — pool +9 judge
- `ROOT_CAUSE_REPORT.md`, `METHOD_REFERENCE.md`

---

## ANTI-BIAS RULES

- Do **not** assume counterfactual replay is feasible without addressing **frozen logs**.
- Do **not** recommend “yet another LLM judge” as the whole solution — we measured **−4** on full-126 always-judge.
- Do **not** cite StepFinder/A2P as achievable without **training** or **heavy judge cost**.
- Do **not** claim 31/126 hybrid without **oracle trigger** caveat.
- **Prefer** recommendations testable in **<1 week** and **<$2** unless payoff is large and justified.

---

*End of prompt. Student will paste your response back to their coding assistant for implementation.*
