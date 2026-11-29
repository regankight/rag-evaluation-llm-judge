# 0015: Does checking the answer against the question catch what faithfulness missed? promptfoo, same judge

**Status:** Proposed, 2026-11-29. Setup and predictions written **before** promptfoo was run on any answer with the real judge; outcome to be added after.

## The question

Decision 0014 found the faithfulness blind spot isn't a library problem: RAGAS caught 3 of the 16 answers a human labelled *unsupported*, DeepEval strict caught 4, on the same judge. One reason was in the stored verdicts: **some unsupported answers are true to the passages, just not to the question** (*"What is rated as the safest vehicle?"* answered with a passage fact about lightning). Faithfulness compares the answer with the passages only, so it can't see that. 0014 named the next step: a check of the answer against the *question*.

This record tests that check. It also answers a practical question clients ask: *"can't we just use promptfoo?"*

## Design

**One tool, one judge, two rubrics.** Both are promptfoo `llm-rubric` assertions, graded by the same `qwen3-14b-8k`, on the same 41 answers. Only the definition differs:

- **passages-only** (control): pass if every factual claim in the output is stated in the passages. This is the definition RAGAS and DeepEval use, written as a promptfoo rubric. If it behaves like them, promptfoo's grader isn't adding or hiding anything.
- **question-aware** (new): pass only if a passage answers *this exact question* and the output gives that answer. A passage fact about something else fails, even when it is stated word for word.

Comparing the two inside promptfoo isolates the definition. Comparing passages-only with RAGAS (0013) and DeepEval (0014) checks that the tool isn't the variable.

## Found while setting it up

**1. promptfoo silently drops `reasoning_effort` for this judge.** promptfoo 0.125.1's OpenAI provider sends `reasoning_effort` only for models it recognises **by name** as reasoning models. `qwen3-14b-8k` isn't one, so a `reasoning_effort: none` in the config never reached Ollama, with no warning. Checked on the wire: through the recording proxy, the request carried `temperature` and `max_tokens` but no `reasoning_effort`. This is the bug class from 0010 (RAGAS rewriting `temperature` by model name), in another tool. **Fix:** `passthrough: {reasoning_effort: none}` forces the field into the body; the proxy shows it arriving.

**2. promptfoo reports a grader error as an ordinary fail.** With the judge unreachable, every assertion came back `pass: false` with `failureReason: 1`, the same as a real fail, and the test's `error` field is filled in on a real fail too. Counted naively, **a judge outage would look like "unsupported answer caught"**: the question-aware rubric would score 16/16 with no judge at all. The only marker is the assertion's `metadata.graderError`. **Fix:** `run.py` marks those rows as errors, and also checks at run level that the proxy saw exactly one successful judge request per rubric per answer (82). `summarize.py` refuses to report if any check fails.

**3. The pinned transport can't sit inside promptfoo.** The main pipeline pins judge settings in its own HTTP transport (0010). promptfoo is a Node tool, so instead it talks to a local pass-through proxy (`recording_proxy.py`, standard library only) that forwards each request to Ollama unchanged and records the settings and token usage. Nothing is rewritten: the manifest shows what promptfoo sent by itself, and any difference from the requested settings blocks the report.

**4. No lockfile conflict, by construction.** promptfoo is pinned in its own `package.json` and `package-lock.json` in `experiments/promptfoo/`. The main `uv.lock` is unchanged (compare 0014, finding 1). The Python around it (test building, proxy, summary) runs in the main environment with no new dependency, so its tests run in `make reproduce` and CI without Node.

**5. Nothing leaves the machine.** Telemetry, update checks and sharing are off, and `PROMPTFOO_DISABLE_REMOTE_GENERATION` makes sure `llm-rubric` can't fall back to promptfoo's hosted grader.

## Setup

- **Answers:** the 41 answers to unanswerable questions with blind grounding labels (v1: 29, v2: 12), as in 0014. Human groups from `grounding.py`: 18 supported, 7 refuses-plus-fact, 16 unsupported.
- **Blind:** each test carries only the question, the stored answer and the five retrieved passages. The label and prompt version aren't in the test; an opaque hash id is, and the labels are joined back on afterwards. Tests are sorted by that id, so v1 and v2 answers interleave. Built by `build_tests.py`, committed as `tests.yaml`, checked fresh in CI.
- **No generation:** promptfoo's `echo` provider returns the stored answer as the output, so the rubrics grade exactly the answers 0013 and 0014 scored.
- **Judge:** `qwen3-14b-8k` via Ollama (8k context, 0005), `temperature 0`, `reasoning_effort "none"`, `max_tokens 1024` (as RAGAS), concurrency 1, promptfoo cache off. The longest test (five passages, about 10,500 characters) fits the window; truncation is still counted from Ollama's log.
- **Verdict:** promptfoo's `pass`. *Caught* means the rubric failed the answer.
- **Test:** on the 16 unsupported answers, exact McNemar of question-aware vs passages-only at catching them.

## Predictions (written before running)

1. **passages-only behaves like RAGAS and DeepEval:** it catches at most 5 of the 16 unsupported answers. If it catches many more, promptfoo's grading prompt is the difference, not the definition, and the comparison with 0014 needs rethinking.
2. **question-aware catches more:** at least 8 of 16.
3. **The cost:** question-aware fails at most 4 of the 18 supported answers. (It asks more of the judge, so some false alarms are expected.)
4. **Refuses-plus-fact:** question-aware fails at least 5 of the 7. These answers say the passages don't answer the question, then add a related fact; by its own definition that is a fail. Descriptive only.
5. **Significance is uncertain:** with 16 pairs, p < 0.05 needs at least 6 caught by question-aware only and none the other way. The direction is the prediction; the p-value is reported, not promised.
6. **Settings:** with `passthrough`, every request carries `temperature 0` and `reasoning_effort "none"`, and Ollama truncates nothing.

**What would change the README:**
- If 2 holds without breaking 3: the advice becomes "check the answer against the question, not only the passages", and finding 3 names the check that worked.
- If question-aware also misses most: the judge is the limit for any definition, and blind human labels (0013) stay the only reliable check here. The untested next step stays a larger judge from another model family.
- Either way: promptfoo goes in the scorer table as fine for quick rubric checks **if** grader errors are separated from fails and the settings sent are checked.

## How to run

```bash
cd experiments/promptfoo && npm ci && cd -
uv run python experiments/promptfoo/run.py --limit 1   # smoke test: 1 answer, 2 judge calls
uv run python experiments/promptfoo/run.py             # 41 answers, 82 judge calls
uv run python experiments/promptfoo/summarize.py       # writes experiments/promptfoo/report.md
```

Needs Node, and the judge set up as in `.env.example`.

## Outcome

*To be added after the run.*

## Not done

A larger judge from another model family; question-aware checks on the answerable questions (would it fail correct answers phrased loosely?); promptfoo's other graders (`context-faithfulness`, `answer-relevance`). This record answers one question.
