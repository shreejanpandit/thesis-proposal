# Root Cause Investigation: Why Failure Attribution Misses (126 alg cases)

**Date:** 2026-07-29  
**Pipeline:** qwen2.5:14b regen (k=3, temp=0.8) → MiniLM embeddings → spread deviation → z-picker  
**Data:** `diagnosis_126.json`, `eval_alg_report.json`, `proposal_metrics_report.json`, cached regens in `ablation_outputs/`  
**Result:** 18/126 step@1 (14.3%), 66/126 step@3 (52.4%)

This report answers: *what actually breaks, what does not, and why your “ball vs balloon” intuition only partly matches what the method measures.*

---

## 1. Executive verdict (read this first)

| Suspected cause | Is it the main bottleneck? | Evidence |
|-----------------|----------------------------|----------|
| **Regen repeats the mistake** (high similarity at GT step) | **YES — dominant (~60% of failures)** | 65/108 wrong cases: sim≥0.65 at GT but another step wins |
| **Wrong step looks more “anomalous”** (competitive ranking) | **YES — secondary (~23%)** | 25/108: GT spread-dev rank ≥3 |
| **Z-picker picks earlier step** | **Minor (2 cases)** | Cases 68, 126: GT has max deviation but earlier step flagged |
| **Embedding / spread scorer wrong** | **Minor (~3–8 cases)** | Spread beats cosine +3; low-sim but GT not rank-1 |
| **Log parsing / tokenization** | **No** | Agent steps and `real.txt` match source JSON; no tokenizer in pipeline |
| **Skipping Computer_terminal** | **Partially (2 cases)** | GT is terminal *output* for cases 14, 59 — unscorable by design |
| **Missing agent system code in prompt** | **Not primary** | System prompts included when present; failures still high when present |
| **Text length** | **Weak correlate** | Not the main separator between hits and fails |
| **“Meaning” / factual wrongness** | **Out of scope for method** | Method measures *distributional surprise*, not factuality |

**One-sentence root cause:**  
The method assumes *regenerating from the prefix usually produces something different from the recorded wrong message*. In most failures, the regen model **reproduces the same mistake** (or another step looks more surprising), so deviation at the true step is not highest.

---

## 2. Your mental model (“ball” vs “balloon”) — what the method actually tests

### What you expect

```
Prefix + prompt → agent wrote "ball" (wrong)
Regen from same prefix → "balloon, balloon, balloon"
→ Very different → HIGH deviation → FLAG as mistake ✓
```

### What the method actually measures

It does **not** ask: “Is this message factually wrong?”  
It asks: “If we sampled the next message from this prefix again, **how often would we get something like what was written?**”

```
deviation(step i) ≈ distance( embed(real_i), cloud of embed(regen_ij) )
```

- **Low deviation** = regens look like the real message → step looks *consistent* with the generative model → **not flagged**
- **High deviation** = regens diverge from real → step looks *surprising* → **flagged**

### When your balloon model works (measured)

Among cases where **cosine(real, regen) < 0.45** at the GT step (“very different” text):

| Outcome | Count | Rate |
|---------|-------|------|
| step@1 **hit** | 7 | **38.9%** |
| step@1 **miss** | 11 | 61.1% |

So: **when regen truly diverges, you are right ~39% of the time** — but **61% still fail** because *another step* in the same log has even higher deviation. The method is a **relative ranking** across steps, not an absolute “different = wrong” test.

### When your balloon model fails (most common)

Among cases where **cosine(real, regen) ≥ 0.65** at GT (“regen repeats mistake”):

| Outcome | Count |
|---------|-------|
| Failures | **~67–92** (depending on threshold) |
| Hits | only **8** at sim≥0.75 |

**Example — Case 2 (FAIL, fabricated data):**  
GT step 2 (`Verification_Expert`) created a **fake Olympic dataset** instead of searching the web. Regen continues the same failure mode:

- **Real:** step-by-step plan + `pandas` code with fabricated `USA, CAN, GBR...` athlete counts  
- **Regen 1:** another fake `requests` API + fabricated processing script  
- **Mean similarity ≈ 0.79** → low deviation → GT is **not** the top step (rank 3)

The regen is not “balloon”; it is another **“ball”** — same class of error.

**Example — Case 6 (HIT, tool/search error):**  
GT step 1 used a questionable `arxiv_search` for a journal article.

- **Real:** cautious multi-step verification plan  
- **Regen 1:** jumps to a **confident wrong answer** (“clichéd was quoted…”)  
- Regen **diverges in style and content** → high deviation → **correctly flagged**

**Lesson:** Success depends on **sampling instability**, not on **semantic incorrectness**.

---

## 3. Component-by-component elimination (detective trace)

### 3.1 Is the log / parsing wrong?

**Checked:**

- `whowhen_io.agent_steps()` walks `history[]`, skips only `Computer_terminal` by name
- `real.txt` in `ablation_outputs/case_N/stepS/` is copied from the same step in the JSON
- Ground truth: `mistake_step` (int), `mistake_agent`, `mistake_reason` from Who&When labels
- No subword tokenization in scoring — SentenceTransformer encodes full strings

**Finding:** Parsing is consistent. **Not the bottleneck.**

**Edge case (2 cases):** Cases **14** and **59** label `mistake_agent` as an expert, but `mistake_step` points to a **Computer_terminal** turn (tool output). Your pipeline **does not score terminal steps**, so GT is **unscored** (`gt_unscored: true` in diagnosis). This is a **dataset/pipeline alignment** issue, not random corruption.

| Case | Labeled agent | Actual step at `mistake_step` |
|------|---------------|-------------------------------|
| 14 | Culinary_Awards_Expert | Computer_terminal (search results) |
| 59 | DataExtraction_Expert | Computer_terminal (failed code output) |

One additional case (**15**): `mistake_agent` name ≠ speaker name at that index (still an agent step, still scored).

---

### 3.2 Is skipping Computer_terminal the problem?

**What you skip:** Regeneration and scoring of `Computer_terminal` messages.

**What you keep:** Terminal outputs **remain inside the prefix** for all later steps.

**Effect:**

- You **cannot** attribute mistakes that Who&When places on terminal output (2 cases)
- You **do not** lose terminal context for later agent steps
- Most mistakes (124/126) are on **named agent** steps — skipping terminal is **correct** for those

**Verdict:** Skipping terminal is **not** why 108 cases fail. It explains **at most 2 unscored GT cases**.

---

### 3.3 Is the regen model the bottleneck?

**Primary metric:** `gt_whole_sim` = mean cosine(embed(real_GT), embed(regen_k)) at the GT step.

| Group | Mean sim at GT | n |
|-------|----------------|---|
| **Hits** (18 cases) | **0.557** | 18 |
| **Fails** (106 scored) | **0.670** | 106 |
| **Delta** | **+0.113** (fails more similar) | |

Threshold breakdown on **all 126**:

| sim(real, regen) at GT | n cases | step@1 hit rate |
|------------------------|---------|-----------------|
| [0.00, 0.45) very different | 18 | **38.9%** |
| [0.45, 0.55) | 10 | 0.0% |
| [0.55, 0.65) | 19 | 5.3% |
| [0.65, 0.75) | 25 | 8.0% |
| [0.75, 1.00) very similar | 52 | 15.4% |

**Regen pairwise agreement at GT** (do the 3 regens agree with each other?):

| Group | Mean pairwise regen sim |
|-------|-------------------------|
| Hits | lower |
| Fails | higher (~0.79 mean) |

**Verdict:** **Yes — regen behavior is the #1 bottleneck.** When qwen regen copies the mistake, deviation cannot spike at GT.

---

### 3.4 Is the embedding model wrong?

**Evidence embedding helps:**

| Method | step@1 |
|--------|--------|
| Baseline (no regen, compare steps in log) | 10/126 (7.9%) |
| Cosine + regen | 15/126 (11.9%) |
| Spread + regen | **18/126 (14.3%)** |

Regen + embedding adds **+8 cases** over baseline; spread adds **+3** over cosine.

**Evidence embedding is not the ceiling:**

- Only **17** cases have GT as **rank-1** by spread deviation (oracle max-dev picker)
- You already get **18** with z-picker (z sometimes wins when GT is not max dev)
- Failures with **low sim at GT** but GT **not rank-1**: ~10–15 cases → rank competition, not embedder blindness alone

**Verdict:** Embedding is **adequate but not sufficient**. Replacing MiniLM might move a few rank-2 cases; it **cannot** fix high-sim regen repeats.

---

### 3.5 Is the spread scorer / z-picker wrong?

**Spread vs cosine:**

- Same predicted step: **~high overlap** (most cases)
- Spread rescues cosine: **3 cases** | Cosine rescues spread: **0** (on this run)
- Spread fallback to cosine at GT (k regens collapsed): rare

**Z-picker (earliest z≥1 vs max deviation):**

- Costs **2** cases: **68**, **126** (GT has max deviation, earlier same-agent step wins)
- Switching to max-dev-only would **gain 2** but **lose 3** elsewhere → net worse

**Verdict:** Scorer/picker is **tuned reasonably**. Not the main leak.

---

## 4. Failure taxonomy (108 wrong cases)

Buckets from `diagnosis_126.json` (mutually informative, some overlap):

| Code | Description | Count | % of fails |
|------|-------------|-------|------------|
| **A** | sim≥0.65 at GT, GT **not** rank-1 dev | **65** | **60%** |
| **F** | GT rank ≥3 by spread dev | **25** | **23%** |
| **D** | Low sim (<0.55), GT rank ≤3 but not picked | **10** | **9%** |
| **E** | GT rank exactly 2 | **4** | **4%** |
| **B** | sim≥0.65, GT rank-1, picker wrong | **2** | **2%** |
| **—** | GT unscored (terminal GT) | **2** | **2%** |

### Plain-language reading

1. **60% — “Regen didn’t embarrass the mistake”**  
   The model would make the same kind of error again; another step looked more surprising.

2. **23% — “Signal too flat”**  
   Even when regen differs somewhat, **three or more steps** look equally or more deviant.

3. **9% — “Close but wrong pick”**  
   GT is in the top-3 by deviation; z-picker / competition still misses step@1.

4. **2% — “Picker”**  
   GT is the best step; earlier z-flagged step wins.

5. **2% — “Can’t score GT”**  
   Label points at terminal output.

---

## 5. What happens on a miss? (prediction geometry)

From `eval_alg_report.json` (108 misses):

| Predicted step vs GT | Count |
|----------------------|-------|
| Predicted **earlier** than GT | 49 |
| Predicted **later** than GT | 59 |

**48/108** misses still have GT in **top-3** deviation ranks — the signal is often “near” but step@1 is strict.

**Mean GT rank when wrong:** ~3.6 (spread), vs random baseline much worse — the method **does move** GT upward; it rarely lands exactly on #1.

---

## 6. Mistake-type breakdown (spread step@1)

| Mistake type | Hits / Total | Rate |
|--------------|--------------|------|
| factual_error | 8 / 51 | 16% |
| other | 2 / 20 | 10% |
| fabricated_data | 2 / 15 | 13% |
| tool_code_bug | 2 / 14 | 14% |
| verification_failure | 2 / 11 | 18% |
| wrong_plan | 1 / 10 | 10% |
| skipped_search | 1 / 5 | 20% |

No type reaches high accuracy. **Fabricated data / skipped search** (your “should have searched” cases) still fail when regen **also fabricates or skips**.

---

## 7. Does giving the regen model “exact agent code” help?

**Already in pipeline** (`regen.py`):

- `case["system_prompt"][agent_name]` appended when present in JSON
- Full prefix including terminal outputs
- Framework note (AutoGen, TERMINATE, etc.)

**Facts:**

- Most alg cases **include** long system prompts (see case 2 JSON)
- Failures occur **with** system prompts present
- Regen still fabricates data, repeats plans, copies tone

**Extra agent source code** (beyond system prompt in the log) is **not in Who&When** and would be **external augmentation** — might help slightly, but **does not fix** the core issue: conditional generation is **modeled on prefix**, and the prefix already supports the wrong action.

---

## 8. Text length and segment effects

- Spread scorer splits long messages into segments; prefix overlap filter removes segments already explained by context (`PREFIX_OVERLAP_THRESHOLD = 0.92`)
- Long GT messages can dilute or strengthen signal depending on whether the **mistake segment** is novel vs repeated boilerplate
- **Not** a dominant split in aggregate stats (hits vs fails GT char length overlap heavily)

**Verdict:** Length matters at the margin; **not #1 bottleneck**.

---

## 9. k=3 and temperature

At GT among failures:

- Regens often **agree with each other** (mean pairwise sim ~0.79)
- Near-identical regens (≥0.99): **non-trivial fraction** of fails
- k=3 did **not** collapse to identical strings in most cases (diagnosis note), but **semantic** collapse is common

**Verdict:** k=3 is **not** the main bug; **conditional distribution peaked on “repeat mistake”** is.

---

## 10. Summary diagram

```
                    ┌─────────────────────────────────────┐
                    │  Prefix (full log up to step i)      │
                    └─────────────────┬───────────────────┘
                                      │
                    ┌─────────────────▼───────────────────┐
                    │  qwen regen ×3 (same prompt)         │
                    └─────────────────┬───────────────────┘
                                      │
              ┌───────────────────────┼───────────────────────┐
              │                       │                       │
     ┌────────▼────────┐    ┌─────────▼─────────┐   ┌────────▼────────┐
     │ Regen ≈ real    │    │ Regen differs      │   │ Another step j  │
     │ (repeat mistake)│    │ (balloon case)     │   │ even more dev   │
     │  ~60% of fails  │    │  ~39% hit if sim   │   │  ~23% rank≥3    │
     │  LOW deviation  │    │     <0.45          │   │  at GT          │
     └────────┬────────┘    └─────────┬─────────┘   └────────┬────────┘
              │                       │                       │
              └───────────────────────┼───────────────────────┘
                                      │
                    ┌─────────────────▼───────────────────┐
                    │  MiniLM embed + spread deviation       │
                    │  z-picker across agent steps only      │
                    └─────────────────┬───────────────────┘
                                      │
                              18/126 step@1
```

---

## 11. What would actually improve results (aligned to root cause)

| Intervention | Targets | Thesis-safe? | Expected gain |
|--------------|---------|--------------|---------------|
| **Regen that encourages diversity** (fixed prompt, higher k, lower T) | Regen repeat | Yes, if fixed before eval | Moderate |
| **Max-dev ensemble (qwen+API)** | Different blind spots | Yes (measured 22/126) | +4 step@1 |
| **Score terminal steps** OR map GT to preceding agent | Cases 14, 59 | Yes, document choice | +0–2 |
| **Stronger embedder** | Rank-2 cases | Yes (ablation) | Small |
| **Factuality judge / mistake-type routing** | Semantic errors | **No** (label leakage or not training-free) | — |
| **Expecting “wrong meaning” to deviate** | Category error | N/A | — |

---

## 12. What to write in the thesis (honest limitations)

1. **Method detects distributional surprise, not factual incorrectness.** A step is flagged when re-sampling the prefix rarely reproduces it — not when it is wrong in the world.

2. **Primary failure mode:** regeneration **replicates** the errant behavior (high sim), so deviation does not peak at GT (~60% of errors).

3. **Secondary failure mode:** multiple steps are surprising; GT is often top-3 (52%) but not top-1 (14%).

4. **Infrastructure caveats:** 2 cases label GT on `Computer_terminal`; agent-only scoring cannot hit step@1 there without a mapping rule.

5. **Your pipeline is not broken** — it beats baseline and published-ish numbers on the same split; the ceiling is **task + regen physics**, not a bug in `eval.py`.

---

## 13. Source commands to reproduce

```bash
cd proposal-latex/presentation/experiments
.venv/bin/python diagnose_bottleneck.py    # writes diagnosis_126.json
.venv/bin/python run_proposal_metrics.py   # baseline / cosine / spread
.venv/bin/python run_ensemble_eval.py      # ensemble + McNemar
```

Key files:

- `diagnosis_126.json` — per-case sim, rank, mistake type
- `eval_alg_report.json` — per-case preds and ranks
- `ROOT_CAUSE_REPORT.md` — this document

---

## 14. Final answer to “what should I do?”

**For understanding:** Stop asking “is embedding wrong?” as the first question. Ask: **“At the GT step, did regen produce something different enough, and was that difference larger than at every other step?”** On ~60% of failures the answer to the first part is **no**. On many of the rest, the second part is **no**.

**For the thesis:** Report the method as **training-free, regen-based surprise detection** with **14.3% step@1**, strong **step@3**, and a **documented regen-repeat limitation** backed by the sim statistics in this report. Optional: **17.5%** with label-free max-dev ensemble (22/126).

**For future work (not required to pass):** Change the **generative** part (diversity, k, prompt fixed ablation), not another scorer hack.
