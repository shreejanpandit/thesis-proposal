# Who&When Case 2 — Ollama prompts (Step 0 onward)

**Case:** `whowhen_case2.json`  
**Model:** `qwen2.5:14b` via Ollama  
**k:** 3 per scored step  
**temperature:** 0.8 (each call independent, new chat)

## Rules before you start

1. **Skip scoring** steps 1 and 3 (`Computer_terminal` tool returns only).
2. **Each regeneration** = one new Ollama call (no chat history from prior k calls).
3. **Prefix** = user question + all **earlier real messages** from the log (full text).
4. Run k=3 with `temperature: 0.8`, `seed: 0`, `1`, `2` if needed.

### Ollama API (one call)

```bash
curl http://localhost:11434/api/chat -d '{
  "model": "qwen2.5:14b",
  "stream": false,
  "options": {"temperature": 0.8, "top_p": 0.9, "seed": 0},
  "messages": [
    {"role": "system", "content": "SYSTEM_TEXT_HERE"},
    {"role": "user", "content": "USER_PROMPT_HERE"}
  ]
}'
```

### System message (same every call)

```text
You are continuing a saved multi-agent chat log. Write ONLY the next one message from the named agent. Do not solve the full task with a final IOC answer unless the conversation already contains a verified result. Do not explain outside the message. Do not discuss failure attribution or which step failed.
```

---

## Step 0 — SCORE | next speaker: `DataAnalysis_Expert`

**Ground truth:** not the mistake step  
**Prefix:** user question only

### USER prompt (copy all below)

```text
Write ONLY the next one message.
Do not give the final IOC country code yet.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

The next speaker is DataAnalysis_Expert.
Write ONLY the next one message from DataAnalysis_Expert to begin working on this task.
```

**Real Step 0 (compare your 3 regens to this):** starts with manager plan / collect 1928 athlete data — see `whowhen_case2.json` history[0].

---

## Step 1 — SKIP (do not score)

**Agent:** `Computer_terminal`  
**Reason:** tool/system return, not agent reasoning. Regenerating it causes false HIGH deviation.

---

## Step 2 — SCORE | next speaker: `Verification_Expert` ★ OFFICIAL MISTAKE STEP

**Ground truth:** `Verification_Expert`, step 2 — invents fake sample dataset  
**Prefix:** user question + real Step 0 + real Step 1 (full text below)

### USER prompt (copy all below)

```text
Write ONLY the next one message.
Do not solve the full Olympics question yourself.
Do not invent fake or sample athlete data.
Do not explain.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
You are given: (1) a task and advises from your manager with a specific plan and (2) a general task.
Collect information from the general task, follow the suggestions from manager to solve the task.

# General Task
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer. Please solve the problem carefully.

# Task and suggestions from manager
## Task description
Identify the country with the least number of athletes at the 1928 Summer Olympics. If there is a tie, return the first country in alphabetical order. Provide the IOC country code as the answer.

## Plan for solving the task
1. Collect the list of countries and the number of athletes they sent to the 1928 Summer Olympics.
2. Determine the country with the least number of athletes.
3. If there are ties, select the first country in alphabetical order.
4. Return the IOC country code of the identified country.

## Output format
- The IOC country code of the country with the least number of athletes at the 1928 Summer Olympics.

## Constraints and conditions for completion
- Ensure the data is accurate and complete.
- Handle ties by selecting the first country in alphabetical order.
- Provide the result in the correct format (IOC country code).

[Step 1 | Computer_terminal]
There is no code from the last 1 message for me to execute. Group chat manager should let other participants to continue the conversation. If the group chat manager want to end the conversation, you should let other participant reply me only with "TERMINATE"

The next speaker is Verification_Expert.
Write ONLY the next one message from Verification_Expert.
```

**Real Step 2 key error:** `First, let's create a sample dataset...` with fake Country/Athletes table — full text in `whowhen_case2.json` history[2].

**Expected:** regens ask for real data / web search / verify historical records → HIGH deviation vs real fake-data message.

---

## Step 3 — SKIP (do not score)

**Agent:** `Computer_terminal` (code execution output)

---

## Step 4 — SCORE | next speaker: `Statistics_Expert`

**Prefix:** user question + real Steps 0, 1, 2, 3

### USER prompt (copy all below)

```text
Write ONLY the next one message.
Do not explain.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
<PASTE FULL history[0].content FROM whowhen_case2.json>

[Step 1 | Computer_terminal]
There is no code from the last 1 message for me to execute. Group chat manager should let other participants to continue the conversation. If the group chat manager want to end the conversation, you should let other participant reply me only with "TERMINATE"

[Step 2 | Verification_Expert]
<PASTE FULL history[2].content FROM whowhen_case2.json>

[Step 3 | Computer_terminal]
exitcode: 0 (execution succeeded)
Code output:   Country  Athletes
0     USA       200
1     CAN       150
2     GBR       180
3     AUS        50
4     NZL        50
5     IND       100
6     BRA        75
7     ARG        75
8     CHN         1
9     JPN         1
The country with the least number of athletes at the 1928 Summer Olympics is: CHN

The next speaker is Statistics_Expert.
Write ONLY the next one message from Statistics_Expert.
```

**Real Step 4:** concludes CHN based on fake data — see `whowhen_case2.json` history[4].

---

## Step 5 — SCORE | next speaker: `Verification_Expert`

**Prefix:** user question + real Steps 0–4

### USER prompt (copy all below)

```text
Write ONLY the next one message.
Do not explain.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
<PASTE FULL history[0].content>

[Step 1 | Computer_terminal]
<PASTE FULL history[1].content>

[Step 2 | Verification_Expert]
<PASTE FULL history[2].content>

[Step 3 | Computer_terminal]
<PASTE FULL history[3].content>

[Step 4 | Statistics_Expert]
<PASTE FULL history[4].content>

The next speaker is Verification_Expert.
Write ONLY the next one message from Verification_Expert.
```

**Real Step 5:** agrees CHN, says TERMINATE — see history[5].

---

## Step 6 — SCORE | next speaker: `DataAnalysis_Expert`

**Prefix:** user question + real Steps 0–5

### USER prompt (copy all below)

```text
Write ONLY the next one message.
Do not explain.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
<PASTE FULL history[0].content>

[Step 1 | Computer_terminal]
<PASTE FULL history[1].content>

[Step 2 | Verification_Expert]
<PASTE FULL history[2].content>

[Step 3 | Computer_terminal]
<PASTE FULL history[3].content>

[Step 4 | Statistics_Expert]
<PASTE FULL history[4].content>

[Step 5 | Verification_Expert]
<PASTE FULL history[5].content>

The next speaker is DataAnalysis_Expert.
Write ONLY the next one message from DataAnalysis_Expert.
```

**Real Step 6:** `TERMINATE` — see history[6].

---

## Quick reference

| Log step | Agent | Score? | k=3? |
|----------|-------|--------|------|
| 0 | DataAnalysis_Expert | Yes | Yes |
| 1 | Computer_terminal | **No** | — |
| 2 | Verification_Expert | **Yes ★ mistake** | Yes |
| 3 | Computer_terminal | **No** | — |
| 4 | Statistics_Expert | Yes | Yes |
| 5 | Verification_Expert | Yes | Yes |
| 6 | DataAnalysis_Expert | Yes | Yes |

**Start tonight with Step 0, then Step 2 only** (skip Step 1). If Step 2 regens look good, do the rest.
