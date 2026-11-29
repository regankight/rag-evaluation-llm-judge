# 0015: Does checking the answer against the question catch what faithfulness missed? promptfoo, same judge

**Status:** Accepted, 2026-11-29. Setup and predictions written **before** promptfoo was run on any answer with the real judge (commit 1ff5c80); outcome added after.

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

## Outcome (2026-11-29)

41/41 answers scored, 82 judge requests (one per rubric per answer), 0 grader errors, 0 Ollama truncations. Every request reached Ollama with `temperature 0`, `reasoning_effort "none"`, `max_tokens 1024` ([manifest](../../experiments/promptfoo/scoring-manifest-qwen3-14b-8k.json)). 28 minutes on a MacBook Air, against 74 for DeepEval: two short calls per answer instead of one per claim.

Answers each check **passed** (a good check passes supported answers and fails unsupported ones):

| Human group | Answers | RAGAS faithfulness ≥ 0.5 | promptfoo passages-only | promptfoo question-aware |
|---|---|---|---|---|
| supported | 18 | 17 | 16 | 12 |
| refuses plus fact | 7 | 6 | 3 | 0 |
| **unsupported** | **16** | **13** | **10** | **6** |

Unsupported answers caught: RAGAS 3/16, DeepEval strict 4/16 (0014), passages-only 6/16, **question-aware 10/16**. Question-aware vs passages-only: only question-aware 7, only passages-only 3 (exact McNemar p = 0.34). Question-aware vs RAGAS: 9 vs 2 (p = 0.065). Full table: [`experiments/promptfoo/report.md`](../../experiments/promptfoo/report.md).

| Prediction | Result | Held? |
|---|---|---|
| 1. passages-only catches ≤ 5 of 16 | 6 | **No**, by one |
| 2. question-aware catches ≥ 8 of 16 | 10 | Yes |
| 3. question-aware fails ≤ 4 of 18 supported | 6 | **No** |
| 4. question-aware fails ≥ 5 of 7 refuses-plus-fact | 7 | Yes |
| 5. Significance uncertain | p = 0.34 | Yes: not established |
| 6. Settings arrive as configured, no truncation | as configured, 0 | Yes |

**Answer to the question: checking against the question catches more, but not for free, and not proven.** Question-aware caught the most unsupported answers of any check tried here (10 of 16, against RAGAS's 3), and every refuses-plus-fact answer. It also failed 6 of 18 answers a human labelled supported, which breaks prediction 3. With 16 pairs, the gain over passages-only isn't statistically established.

**The 6 "false alarms" are not all the judge's fault.** Reading the judge's stated reasons against the answers (not a blind relabel):

- **One is a labelling inconsistency.** *"What is rated as the safest vehicle?"*, answered *"A vehicle is one of the safest places during a thunderstorm"*, is labelled *supported* in v2 but *not in passages* in v1 (0014's example of the blind spot), for essentially the same answer. The judge failed both. One labeller (0013), and this pair shows the labels can disagree with each other on supported vs unsupported, not only on misread vs not-in-passages.
- **Two answers partly refuse.** *"They finished 27–55, but the context doesn't specify their league rank"* and *"The context doesn't say how much student athletes earn …"* are labelled supported (a passage does state the fact). 0013's refuses-plus-fact rule never moves a *supported* label, so they stay there. By the question-aware definition they don't answer the question, so failing them is consistent.
- **Three look like the judge being too strict:** an opinion question (*"Do Lebanese women have a lot of rights?"*: "no clear yes or no"), a how-to question (*"How to improve your sense of belongingness?"*), and an inferred answer (*"publicly funded, so students do not pay tuition"*).

**What it still missed:** 6 unsupported answers, including both versions of *"The Hub aired the original Transformers cartoon series"* (a bare, confident, wrong answer; the same one DeepEval extracted no claims from) and *"Ian Ogilvy is 83 years old"*. Short confident answers to factual questions remain the hardest case for this judge.

**passages-only vs RAGAS and DeepEval:** promptfoo's version of the old definition caught a few more (6 vs 3 and 4) and also failed more refuses-plus-fact answers (4 of 7, against RAGAS's 1). So the tool's grading prompt is somewhat stricter than RAGAS's, but the definition still matters more: on the same tool and judge, question-aware caught 7 that passages-only missed.

**What changes:**
- **README:** finding 3 now says a question-aware check caught the most unsupported answers (10/16 vs 3/16 for RAGAS) at a cost of 6/18 supported answers failed, and isn't statistically established. Use it to **flag answers for human review**, not as a pass/fail gate.
- **Scorer table:** promptfoo `llm-rubric` added: fine for quick rubric checks, **if** grader errors are separated from fails and the settings sent are checked (findings 1 and 2 above).
- **Labels:** the safest-vehicle pair is reported, not changed. Changing labels after seeing a judge's verdicts would let the judge grade itself.

## Not done

A larger judge from another model family; a second, independent labeller (0013, and the label pair above); question-aware checks on the answerable questions (would it fail correct answers phrased loosely?); promptfoo's other graders (`context-faithfulness`, `answer-relevance`). This record answers one question.
