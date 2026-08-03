# Prompt for Claude — Thesis Topic Review & Better Approach Search

**Instructions:** Copy everything below the line into a new Claude conversation. Attach or paste the full contents of `THESIS_INVESTIGATION_FULL_REPORT.md` in the same message.

---

## Your role

You are a senior ML/NLP research advisor reviewing an **MSc thesis** that is already in progress (proposal due, mid-defense soon, ~8 weeks to finish). Be **brutally honest**. Do not give false hope. If beating SOTA is unrealistic, say so and propose the strongest defensible alternative.

---

## Context: what I was advised to do

I was advised to pursue this thesis topic:

> **Automated log-based failure attribution** in LLM multi-agent systems using **step regeneration + embedding deviation** on the **Who&When** benchmark (184 annotated failure logs: 126 algorithm-generated + 58 hand-crafted), without training, without system replay, and without an LLM-as-judge for blame.

**Proposed mechanism (SelfCheckGPT-inspired):**
1. Parse failed log into steps
2. For each agent step (skip tool/terminal messages), regenerate k counterfactual next messages from the conversation prefix using an LLM
3. Embed real step + regens with `all-MiniLM-L6-v2`
4. Deviation = embedding distance from the regen cloud
5. Predict earliest high-deviation step as the decisive error

**Constraints:**
- MSc student, Pokhara University
- Budget: ~$20 API max (currently using free local Ollama `qwen2.5:14b`)
- Supervisor wants: (1) baseline accuracy of our method on Who&When, (2) secondary dataset reported separately (not merged into 184), (3) correlation + top-k metrics not only exact-match
- Timeline: ~8 weeks for full thesis after proposal

---

## What actually happened (empirical failure)

I implemented and tested the method. Full details are in the attached **`THESIS_INVESTIGATION_FULL_REPORT.md`**. Summary:

| Experiment | n | Step top-1 | Step top-3 | Agent top-1 |
|------------|---|------------|------------|-------------|
| 24 Who&When logs, embedding only (no regen) | 24 | **8%** | 38% | — |
| 3 logs, full Ollama regen + deviation | 3 | **0%** | 67% | **0%** |
| Single case (case 2) smoke test | 1 | **Unstable** — correct or wrong depending on regen run | — | — |

**Key failures discovered:**
- **Deviation ≠ Who&When decisive error.** Deviation measures "unlikely continuation vs counterfactual regens," not "earliest step whose fix would flip failure→success."
- **TERMINATE / short closing steps** get maximum false deviation (regens don't say TERMINATE).
- **25% of ground-truth mistakes are at step 0** (manager template injection) — regens don't match template format.
- **Model distribution shift:** qwen regens vs GPT-4-era original agent logs.
- **Fabricated-data mistakes** (the case that looked promising by eye) had **median rank 6** on 24 logs — worst category.
- A case-specific hack (boost if real has code but regens don't) was correctly rejected as invalid tuning.

**Literature we must beat or honestly compare to:**

| Method | Published step accuracy (approx) | Mechanism |
|--------|----------------------------------|-----------|
| Who&When Step-by-Step | 14–28% (alg) | LLM judge per step |
| Who&When All-at-Once | ~12–17% | LLM judge full log |
| **A2P** | **~29–47%** | Causal abduct-act-predict prompting |
| **StepFinder** (KDD'26) | **~23–30%** | Trained temporal retrieval model |
| RAFFLES | >20% HC | Iterative LLM judge |
| CAR | — | System replay with interventions |
| SelfCheckGPT | N/A (different task) | N-sample consistency for hallucination |

Our method in current form will **not** beat A2P or StepFinder on exact-match. That is established.

---

## The core problem I need you to address

1. **Is the original idea (regen + embedding deviation alone) salvageable** as a thesis with a real contribution? Or should I pivot entirely?

2. **Search the literature** (2024–2026) for:
   - Who&When, A2P, StepFinder, RAFFLES, CAR, AgentRx, REFLECT, TraceElephant, MASC, and any newer arXiv/GitHub work on multi-agent failure attribution
   - Whether **regeneration consistency** has been applied to **decisive-step localization** (not just hallucination detection)
   - Methods that achieve **high step accuracy without full system replay**
   - **Judge-light** or **training-free** approaches that actually report strong numbers

3. **Propose the best realistic approach** that could:
   - Address a **real gap** (not crowded, not already done better by A2P/StepFinder)
   - Maximize **step-level and agent-level accuracy** on Who&When 184
   - Work within **$0–20 budget** and **8 weeks**
   - If beating A2P (~29% step) is impossible, state that clearly and propose the **highest-accuracy achievable alternative** with honest expected numbers

4. **If you propose a new method**, specify:
   - Exact algorithm (step by step)
   - Why it aligns with Who&When **decisive error** definition (not just surface surprise)
   - How it differs from SelfCheckGPT, StepFinder, A2P, CAR
   - What preprocessing fixes TERMINATE/template/step-0 issues **without case-specific hacks**
   - Expected accuracy range (honest estimate)
   - What to run first as a **10–20 log validation** before committing to 184

5. **Rank 3–5 concrete thesis directions** from best to worst for an MSc pass + weak-to-moderate contribution, with:
   - Gap claim (one sentence)
   - Mechanism (one paragraph)
   - Expected step accuracy vs A2P
   - Feasibility in 8 weeks
   - Risk of failure

---

## What I do NOT want

- Vague encouragement ("keep trying embedding tweaks")
- Claims we can beat StepFinder without evidence or a fundamentally different mechanism
- Suggestions that require training a large model or full CAR-style replay (out of scope)
- Merging a secondary dataset into 184 for baseline comparison (supervisor said separate)
- Case-specific rules tuned to one Who&When log

---

## What I DO want

- **Search-backed** recommendations with paper names, years, and reported numbers
- A **single recommended path** for the next 2 weeks (what to implement first)
- Honest probability that we can exceed **20% / 30% / 40%** step accuracy
- If the answer is "this topic cannot beat SOTA," tell me what **minimum pivot** still uses Who&When and satisfies an MSc committee
- Updated **contribution statement** I can put in my proposal (2–3 sentences)

---

## Attached document

Please read **`THESIS_INVESTIGATION_FULL_REPORT.md`** in full before answering. It contains:
- All experiment numbers and per-case results
- Regenerated text examples (case 2, 12, 16)
- Mistake-type breakdown on 24 logs
- Code paths and reproduction commands
- Pivot options we already identified (negative study, judge-light hybrid, narrow subset, abandon mechanism)
- Questions we already asked ourselves

---

## Output format

Structure your response as:

### 1. Verdict on original idea (salvage / pivot / abandon)
### 2. Literature search results (table: method, year, step acc, mechanism, gap)
### 3. Root cause analysis (why regen+embed failed — mechanistic, not implementation)
### 4. Recommended approach (detailed algorithm + why it matches decisive error)
### 5. Expected accuracy (honest ranges vs A2P/StepFinder)
### 6. 8-week execution plan (week by week)
### 7. Ranked alternative directions (3–5 options)
### 8. Proposal contribution paragraph (copy-paste ready)
### 9. First experiment to run tomorrow (specific: N logs, metric, success criterion to continue or stop)

Be brutal. I would rather pivot now than waste 6 weeks on a method that gives 5% step accuracy.
