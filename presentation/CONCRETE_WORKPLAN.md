# Concrete Workplan — Failure Attribution Thesis

**Date:** 21 July 2026  
**Status:** Proposal hard copy due in days; mid defense soon; ~8 weeks for execution  
**Rule:** Modest and finished beats ambitious and half-done.

---

## 0. Verdict (read first)

| Question | Honest answer |
|---|---|
| Is the **task** already done by others? | **Yes.** Who&When, A2P, StepFinder, RAFFLES, CAR, AgentRx, REFLECT all attack who/when. |
| Is **your exact method** already published? | **No clear hit.** No paper found that does *inference-time step regeneration + embedding deviation* for Who&When who/when without training or replay. |
| Will your accuracy beat A2P / StepFinder / RAFFLES? | **Almost certainly no.** Expect below A2P (47%/29% step) and likely near or below Who&When simple baselines (~14–28% Alg step). Under 10% exact-match is possible. |
| Is that fatal for an MSc? | **No** — if you report accuracy + confidence intervals + correlation/top-k + match/miss, and cite stronger methods as ceiling. |
| Is the topic still doable in 2 months? | **Yes** — pipeline is small. Threat is scope creep and delayed coding, not literature. |
| Claude report: mostly right? | **Yes** on numbers, k-precedent, hybrid-data trap, stats fix, context-leakage bug. Use it. |

**Your contribution (say this and only this):**  
*A training-free, log-only empirical study of whether a SelfCheckGPT-style regeneration–consistency signal localizes the decisive failure step on Who&When — compared against published numbers, with correlation and top-k analysis, without claiming SOTA.*

---

## 1. Fact sheet (memorize; never get wrong in a room)

### Dataset
- **184** failure cases total  
- **126** algorithm-generated + **58** hand-crafted  
- Not 54. Not 126+54=180. Fix every slide/email/proposal where you said 54.

### Step-level accuracy landscape (published; do not invent)

| Method | Alg step | HC step | What it needs |
|---|---|---|---|
| Who&When All-at-Once | ~17% | ~12% | LLM judge |
| Who&When Step-by-Step | ~14–28% | ~7–19% | LLM judge |
| **A2P** | **47.5%** | **29.3%** | Causal LLM prompting |
| **StepFinder (KDD'26)** | **~29.6%** | **~23%** | Trained model |
| RAFFLES | >50% | >20% | Iterative LLM judge |
| CAR | — | — | System **replay** (not log-only) |
| SelfCheckGPT | N/A | N/A | Hallucination detection (different task); supplies **k** precedent |
| **Your method (expected)** | likely **low** | likely **low** | Training-free regeneration |

You will be **worse** than A2P and StepFinder on exact-match. Plan for that. Do not promise otherwise.

### SelfCheckGPT k-precedent (for supervisor)
- Main setting: **N=20** samples  
- Performance rises then **plateaus** (diminishing returns)  
- Cost ablation used **N=4**  
- Your plan: cite this + run **k ∈ {3,5,10}** on a small subset; pick smallest k that barely changes predictions

### Mechanism differences (one sentence each)
- **SelfCheckGPT:** consistency for *hallucination* in one response — not multi-agent who/when  
- **StepFinder:** embed log → **train** temporal model → score steps  
- **A2P:** ask LLM to judge via abduct–act–predict  
- **CAR:** **replay** with interventions  
- **You:** at inference, regenerate each step from prefix, score deviation via embeddings, pick earliest high-deviation agent step — **no training, no blame prompt, no replay**

---

## 2. Supervisor’s 3 points → what you actually do

### Point 1 — Baseline accuracy of *our* method
**Do:** Run on full **184**. Report:
- Agent accuracy, step accuracy (exact)
- ±1 / ±2 tolerance accuracy  
- Bootstrap or Wilson **confidence intervals**  
- Compare to **published** Who&When + A2P numbers (do not re-run their GPT-4o unless time allows)

**Do not:** Claim you will beat A2P/StepFinder.

### Point 2 — Add dataset + measure again
**His intent:** more original, hands-on work.  
**Literal merge of 50–60 self-labeled logs into 184:** **invalid** for baseline comparison.

**Do instead (propose this wording to him):**
1. **Primary result** = standard **184** (literature-comparable)  
2. **Secondary result** = self-collected set (**target 20–30**, not 50–60 if clock is tight), labeled with a written protocol, reported **separately**, never averaged into the 184 number  
3. Optional: error-injection on successful seeds (Who&When Pro style) if you can — better labels than manual guessing

**If he insists on “combine”:** report three rows — (A) 184 only, (B) extra only, (C) pooled — and state that (C) is **not** comparable to published baselines.

### Point 3 — Correlation / association
**This is the load-bearing metric if exact-match is low.**

Report at minimum:
1. **Point-biserial** (or Spearman) between step deviation score and binary “is decisive step?”  
2. **Top-2 / Top-3 hit rate** (true step in top-k by deviation)  
3. **AUC-ROC** treating deviation as ranking score for the true step vs others (per-log or pooled with care)  
4. Mean **rank** of the true step under your scoring  

Tell him: *“Exact-match can look near zero while the signal still ranks the true neighborhood; MASC/ranking-style metrics catch that.”*

---

## 3. Two clocks

### Clock A — Proposal hard copy (next few days)
Only edit what must change. Do not rewrite the whole thesis.

| # | Change | Why |
|---|---|---|
| 1 | Title → include **Automated** + **Log** | Supervisor request; cheap |
| 2 | Fix **126 + 58 = 184** everywhere | Arithmetic bug |
| 3 | Add **SelfCheckGPT** as methodological ancestor for *k* and consistency | Defends k |
| 4 | Expand StepFinder / RAFFLES / AgentRx one paragraph + matrix row | Honest related work |
| 5 | Embeddings: commit to **`all-MiniLM-L6-v2`** (or one fixed model) | Stops “abstract tools” critique |
| 6 | Threshold: commit to **per-log z-score / earliest flagged** (state as decision) | Open question closed on paper |
| 7 | Eval metrics: accuracy + CI + correlation + top-k | Aligns with meeting |
| 8 | Extra data: **secondary experiment**, not pooled primary | Protects validity |
| 9 | Reframes contribution as **empirical training-free study**, not “beat SOTA” | Survival framing |
| 10 | Memorize 60-second pitch | Mid defense |

**Proposed title (pick one):**  
`Automated Log-Based Failure Attribution via Step Regeneration and Deviation Scoring in LLM Multi-Agent Systems`

### Clock B — Mid defense (soon)
Must be able to say, without notes:
1. What the log is  
2. How regeneration works (fresh API call each time)  
3. How deviation is computed (embeddings + cosine)  
4. How you pick the step (earliest high z-score)  
5. How you differ from A2P / StepFinder / CAR / SelfCheckGPT  
6. That accuracy may be low and you will still report correlation  

Bring: diagram (`how_method_finds_mistake`), case-2 worked example, fact sheet above.

### Clock C — Thesis execution (~8 weeks after proposal)

```
Week 0 (now, parallel with proposal edits)
  [ ] Stateless regeneration API (fresh call every time — no chat history)
  [ ] Tool-output rule: skip scoring raw Computer_terminal / tool RETURNS only
  [ ] Keep scoring agent text that chooses/interprets tools
  [ ] Re-run case 2 with fixed rules; document outcome

Week 1
  [ ] Parser → tabular rows (log_id, step, agent, role, real_text, k regenerations, score, label)
  [ ] Embedding: sentence-transformers all-MiniLM-L6-v2
  [ ] k ablation on 15–20 logs: k=3,5,10

Week 2
  [ ] Lock k and threshold rule with supervisor
  [ ] Cheap regeneration model (mini-tier), cache all calls
  [ ] Full dry-run on Alg subset (126)

Week 3
  [ ] Full 184 run
  [ ] Accuracy + CI + top-k + correlation tables

Week 4
  [ ] Match/miss qualitative sample (20 cases)
  [ ] Secondary set: start 20 labeled extras OR defer with protocol written

Week 5–6
  [ ] Thesis chapters: method, experiments, results, discussion
  [ ] Cite StepFinder, SelfCheckGPT, A2P, Who&When, CAR, RAFFLES

Week 7–8
  [ ] Supervisor revisions, defense slides, rehearsal (20× pitch)
```

**Must finish:** leakage fix, tool rule, threshold, k check, 184 run, stats, write-up.  
**If time:** secondary logs, deep qualitative.  
**Cut first:** 50–60 merged hybrid average; re-running A2P yourself; beating StepFinder.

---

## 4. Engineering bugs that invalidate everything until fixed

1. **Context leakage** — each regeneration = new API request; messages array = system + prefix + “write only next message”; never a multi-turn chat session.  
2. **Tool scoring** — do not score tool *returns*; do score agent *decisions* about tools.  
3. **ChatGPT manual UI** — fine for demos; **not** for the thesis run. Automate.

---

## 5. What to tell supervisor in one email/paragraph

> Primary evaluation stays on the standard Who&When 184 (126+58) so numbers stay comparable to published baselines. I will report agent/step accuracy with confidence intervals, plus correlation and top-k ranking between deviation scores and ground-truth decisive steps. For original data, I will build a separate labeled secondary set and report it separately, not pooled into the 184 baseline comparison. For k, I follow SelfCheckGPT’s sampling precedent and will confirm with a small ablation (k=3,5,10). Embedding model is fixed to all-MiniLM-L6-v2; threshold is per-log earliest high z-score.

---

## 6. Brutal bottom line

- The field **moved**. You are not first on the problem.  
- You still have a **thin open slit**: training-free regeneration–deviation on Who&When.  
- Stronger methods **will look better**. That is fine if your thesis is framed as a **measurement of a simple signal**, not a race.  
- What fails you: wrong numbers (54), contaminated regenerations, merging extra logs into the primary metric, or explaining nothing at mid defense.  
- What passes you: fixed pipeline, honest tables, correlation story, finished write-up in time.

**Next action today:** (1) fix 126/58/184 in proposal, (2) draft new title, (3) implement stateless regeneration on case 2.
