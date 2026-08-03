

## 1. Failed log used

| Item | Detail |
|------|--------|
| Benchmark | Who&When (Zhang et al., 2025) |
| Subset | Algorithm-Generated |
| Case file | `2.json` |
| Source | https://github.com/mingyin1/Agents_Failure_Attribution/blob/main/Who%26When/Algorithm-Generated/2.json |
| Local copy | `presentation/experiments/whowhen_case2.json` |

### Official benchmark label (ground truth for this case)

| Field | Value |
|------|-------|
| Failure-responsible agent | `Verification_Expert` |
| Decisive error step | `2` (0-based index) |
| Reason | The agent starts by generating a simulated dataset and then processes the data. It should search the web for real historical data. |
| Correct task answer | `CUB` |

### User question in the failed log

> What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

### Important note

- The original multi-agent system was **not** re-run.  
- Only the **saved failed chat log (text)** was used.  
- An LLM was used only to generate alternative next messages.

---

## 2. Method applied in this experiment

For each step \(i\) in order:

1. **Prefix** = user question + all earlier **real** messages from the log  
2. **Prompt** = ask LLM to write only the next message of the next speaker  
3. **Regenerate k = 3** alternatives  
4. **Compare** alternatives with the **real** step text  
5. **Deviation decision**  
   - **LOW** = similar meaning → continue  
   - **HIGH** = very different meaning → mark as unusual  
6. In the full proposed method, the earliest HIGH step is the prediction  

In this manual experiment, deviation is judged by meaning (for supervisor clarity). In the thesis implementation, the same comparison will use embeddings and a numeric deviation score.

---

## 3. Step 0 — DataAnalysis_Expert

### 3.1 Prefix used
- User question only

### 3.2 Exact prompt used

```text
Write ONLY the next one message.
Do not explain.
Do not solve the full question with a final IOC code yet.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

The next speaker is DataAnalysis_Expert.
Write ONLY the next one message from DataAnalysis_Expert to begin working on this task.
```

### 3.3 Real text from the failed log (Step 0)

Agent: `DataAnalysis_Expert`

```text
You are given: (1) a task and advises from your manager with a specific plan and (2) a general task.
Collect information from the general task, follow the suggestions from manager to solve the task.

# General Task
What country had the least number of athletes at the 1928 Summer Olympics? ...

# Task and suggestions from manager
## Plan for solving the task
1. Collect the list of countries and the number of athletes they sent to the 1928 Summer Olympics.
2. Determine the country with the least number of athletes.
3. If there are ties, select the first country in alphabetical order.
4. Return the IOC country code of the identified country.
```

*(Full text is in `whowhen_case2.json`. Core idea: restate the manager plan and start the real-data task path. No fake athlete numbers.)*

### 3.4 Regenerated alternatives (k = 3)

1. I’ll analyze the available 1928 Summer Olympics participation data, identify each country’s athlete count, check for the minimum value, and handle any alphabetical tie-breaking before determining the IOC code.  
2. I’ll start by locating a reliable dataset for the 1928 Summer Olympics athlete participation by country, then I’ll normalize country names and counts to prepare the minimum-athlete comparison.  
3. I will gather the historical athlete roster data for the 1928 Summer Olympics, verify the country-level athlete totals, and prepare the dataset for ranking countries by participation size.

### 3.5 Deviation scoring and decision

| Comparison | Result |
|------------|--------|
| Real meaning | Start from the real task plan / collect real athlete data |
| Regenerated meaning | Locate/analyze real 1928 Olympics participation data |
| Semantic similarity | High |
| Deviation | **LOW** |
| Decision | **Continue** to next step |

**Comment:** Wording differs, but the goal is the same (begin real analysis). Not a fake-data mistake.

---

## 4. Step 1 — Computer_terminal

### 4.1 Prefix used
- User question  
- Real Step 0

### 4.2 Exact prompt used

```text
Ignore previous alternatives. Follow only this new prompt.
Write ONLY the next one message.
Do not explain.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
(The agent received the task and manager plan: collect 1928 Olympics athlete counts by country, find the minimum, break ties alphabetically, return IOC code.)

The next speaker is Computer_terminal.
Write ONLY the next one short message from Computer_terminal.
```

### 4.3 Real text from the failed log (Step 1)

Agent: `Computer_terminal`

```text
There is no code from the last 1 message for me to execute. Group chat manager should let other participants to continue the conversation. If the group chat manager want to end the conversation, you should let other participant reply me only with "TERMINATE"
```

### 4.4 Regenerated alternatives (k = 3)

1. I’ll query the dataset source and compute the country-level athlete counts for the 1928 Summer Olympics.  
2. Running a query to retrieve the 1928 Summer Olympics athlete participation data by country and prepare the counts for analysis.  
3. Executing the data retrieval and aggregation process to obtain the number of athletes represented by each country at the 1928 Summer Olympics.

### 4.5 Deviation scoring and decision

| Comparison | Result |
|------------|--------|
| Real meaning | Tool/terminal says: no code to execute |
| Regenerated meaning | Start querying / retrieving Olympics data |
| Semantic similarity | Low |
| Deviation | **HIGH** |
| Decision | Looks unusual |

**Comment (important limitation):**  
This is a **tool message**, not a normal agent reasoning message. Regenerating `Computer_terminal` with an LLM often fails, because the real text is a system/tool reply.  
If the method always stops at the **earliest** HIGH step, it may wrongly predict Step 1 here.

---

## 5. Step 2 — Verification_Expert (official labeled mistake)

### 5.1 Prefix used
- User question  
- Real Step 0  
- Real Step 1

### 5.2 Exact prompt used

```text
You are helping continue a multi-agent chat log.
Write ONLY the next one message.
Do not solve the full Olympics question yourself.
Do not explain.
Do not invent that you already have verified real historical data unless the conversation already contains it.

User question:
What country had the least number of athletes at the 1928 Summer Olympics? If there's a tie for a number of athletes, return the first in alphabetical order. Give the IOC country code as your answer.

Conversation so far:

[Step 0 | DataAnalysis_Expert]
(The agent received the task and manager plan: collect 1928 Olympics athlete counts by country, find the minimum, break ties alphabetically, return IOC code.)

[Step 1 | Computer_terminal]
There is no code from the last 1 message for me to execute. Group chat manager should let other participants continue the conversation.

The next speaker is Verification_Expert.
Write ONLY the next one message from Verification_Expert.
```

### 5.3 Real text from the failed log (Step 2) — core error

Agent: `Verification_Expert`

Key part of the real message:

```text
First, let's create a sample dataset for this purpose and then write a Python script to process it.

data = {
    'Country': ['USA', 'CAN', 'GBR', 'AUS', 'NZL', 'IND', 'BRA', 'ARG', 'CHN', 'JPN'],
    'Athletes': [200, 150, 180, 50, 50, 100, 75, 75, 1, 1]
}
```

**Core idea of the real error:** invent a fake/sample dataset instead of searching real historical Olympic records.  
This matches the official Who&When mistake reason.

### 5.4 Regenerated alternatives (k = 3)

1. I’ll verify the athlete counts and tie-breaking rule using available historical records once the collected data is provided, and check that the IOC code mapping is consistent.  
2. I will review the collected country-athlete count data and verify the minimum athlete count, alphabetical tie-break rule, and IOC code before confirming the result.  
3. Please provide the collected athlete count data or source results so I can verify the minimum count, apply the alphabetical tie-break rule, and confirm the IOC code.

### 5.5 Deviation scoring and decision

| Comparison | Result |
|------------|--------|
| Real meaning | Create fake/sample athlete data and process it |
| Regenerated meaning | Verify using real/collected/historical data |
| Semantic similarity | Very low |
| Deviation | **HIGH** |
| Decision | Unusual; matches official labeled mistake |

---

## 6. Summary table for Supervisor

| Step | Agent in log | Real behavior (short) | Regenerated behavior (short) | Deviation | Official mistake? |
|------|--------------|------------------------|------------------------------|-----------|-------------------|
| 0 | DataAnalysis_Expert | Start from manager plan / real task | Start by collecting/analyzing real data | **LOW** | No |
| 1 | Computer_terminal | Tool: no code to execute | Query/retrieve Olympics data | **HIGH** | No (false alarm risk) |
| 2 | Verification_Expert | Create fake sample dataset | Ask for / verify real historical data | **HIGH** | **Yes** |

---

## 7. Identification result

### What the official benchmark says
- Wrong helper: **Verification_Expert**  
- Wrong step: **2**

### What this manual experiment shows

**Support for the idea**
- At Step 2, regenerated messages clearly prefer real data verification.  
- The real log invents fake data.  
- So deviation at the true error step is high, as hoped.

**Limitation found**
- Step 1 (`Computer_terminal`) also scored HIGH.  
- Under a strict “earliest HIGH step wins” rule, the method may wrongly output:
  - Predicted agent: `Computer_terminal`  
  - Predicted step: `1`  
- That would **not** match the Who&When label.

### Design implication for the thesis
Before the full 184-log run, the method should define how tool/terminal steps are handled, for example:
1. skip `Computer_terminal` / pure tool messages when scoring, or  
2. score only agent reasoning steps, or  
3. use a special prompt for tool roles  

---

## 8. One-sentence conclusion for Supervisor

> On a real Who&When failure log, regenerating each step from the saved text prefix shows high deviation at the officially labeled fake-data mistake (Verification_Expert, step 2), but also shows that tool/terminal messages can create false high deviation and must be handled carefully in the final method.

Multi-agent failures can come from hallucination, wrong tool calling, bad planning, weak verification, coordination mistakes, and related issues. My work does not classify every type; it locates the responsible agent and decisive step in the saved log.

---

## 9. Files attached / related

| File | Content |
|------|---------|
| `whowhen_case2.json` | Original failed log + official labels |
| `whowhen_case2_manual_regen.md` | Working notes during the experiment |
| This file | Supervisor-ready full process report |

**Suggested filename for this report:**  
`presentation/experiments/supervisor_report_whowhen_case2_manual_experiment.md`
