# Improvements Backlog

Improvements identified while building and smoke-testing the assistant, in priority order. Each item records what was observed, the decision to make, where the change goes, and how to show that it worked.

Items tagged with a grading area strengthen one of the course's Advanced areas. Do section 1 before the full evaluation run, so the scored run reflects the fixed system. Record each fix as "found in testing, then fixed", with before and after numbers; that is evidence for the evaluation and reflection sections of the report.

## 1. Fix before the full evaluation run

### 1.1 Keyword matching matches inside other words
*Grading area: tool/data integration*

- **Observed:** `text_any` matches substrings (`ILIKE '%term%'`). "MEL" also matches *extremely*, *timely*, *smell*, and *melted*: 503 reports instead of the 400 that contain MEL as a word. This inflated query 10's counts.
- **Constraint:** some terms need prefix matching. "defer" must match *deferred* and *deferral*: 330 reports as a substring, but only 86 as a whole word.
- **Decision:** match at the start of a word (`\bterm`), match whole words with an optional plural, or let the model mark each term as exact or prefix.
- **Where:** `to_sql()` in [code/filter_spec.py](code/filter_spec.py), the `text_any` guidance in [prompts/build_filter_system.md](prompts/build_filter_system.md), and tests in [tests/test_filter_spec.py](tests/test_filter_spec.py). The gold filters for queries 7, 10, and 18 use `text_any`, so rerun `evaluation/check_gold_filters.py` and commit the changed counts.
- **Measure:** gold-filter counts before and after, plus a spot check of the reports each term matches.
- **Done:** terms match whole words with an optional -s/-es plural, and a trailing `*` matches a prefix. Corpus-wide, "MEL" went from 503 reports to 405 and "ISS" from 1,114 to 0; "defer" matches 86 as a word and 330 as `defer*`. Query 10's gold filter became `defer*` and still matches 30 / 12. Query 7 went from 117 to 116: the report lost (ACN 1806415) matched only because "shift changed" contains "shift change". Query 18 is unchanged at 19.

### 1.2 The filter searches for words that are not topics
*Grading area: robustness*

- **Observed:** for query 19 (spacecraft), the filter searched for "NASA" and matched 8 reports in which mechanics mention filing a *NASA ASRS* form. The answer step caught it and correctly said that no reports involve spacecraft.
- **Decision:** add a general note to the filter prompt: reporters often mention NASA, ASRS, or "this report" when referring to the reporting program, so those words do not indicate a topic. This failure was found on an evaluation query, so record the fix as such; it slightly contaminates that query.
- **Where:** [prompts/build_filter_system.md](prompts/build_filter_system.md).
- **Done:** the prompt now says NASA, ASRS, and "this report" are not topics. In the round 2 screening, "NASA" was searched in 1 of 6 Claude runs, down from 2 of 3. Other words used in a different sense ("space", "booster", "satellite") still appear; see 8.7.

### 1.3 Failed citations are flagged but not enforced
*Grading area: grounding*

- **Observed:** all 60 citations across 6 smoke-test queries were verified. The local model is expected to do worse.
- **Decision:** what happens when a citation fails the check: regenerate once with the problem stated, remove the unsupported sentence, or keep only the warning.
- **Where:** `answer()` in [code/answer.py](code/answer.py).
- **Measure:** how often citations fail for each model, and whether regenerating fixes them.

## 2. Evaluation rigor
*Grading areas: evaluation, grounding*

### 2.1 Score filter correctness by overlap, not exact match
Query 10's generated filter differs from gold but is defensible: it matched 61 and 25 reports, against gold's 30 and 12. Score each generated filter by how much its matched reports overlap the gold filter's (Jaccard similarity, and recall of the gold reports). Record acceptable alternatives in [evaluation/queries.json](evaluation/queries.json); query 10's notes already name one.

- **Done:** [evaluation/run_eval.py](evaluation/run_eval.py) scores each generated filter by exact match, Jaccard overlap, and recall of the gold reports, against the gold filter or a listed alternative (`gold_filter_alternatives`, set for query 10). On the full run, both Claude models matched gold exactly on 4 of 9 scored queries; see [evaluation/eval_results.md](evaluation/eval_results.md).

### 2.2 Judge groundedness claim by claim
Have a separate LLM judge check each cited sentence against the narrative it cites: does that report actually say this? Hand-label about 20 judgments and report how often the judge agrees with you. This follows the citation-precision method of Gao et al. (2023), *Enabling Large Language Models to Generate Text with Citations* (ALCE).

### 2.3 Label retrieval relevance
For about 10 queries, mark which of the top 10 results are relevant under hybrid, BM25, and dense retrieval, and report precision@10. This turns the Axis B comparison into numbers.

### 2.6 Validate the behavior judge
The full run grades each answer against its expected behavior with an LLM judge ([prompts/judge_system.md](prompts/judge_system.md)). The judge is Claude Opus 5.5, one of the models under test, and its verdicts have not been compared with hand labels. Label the 50 answers by hand, report agreement, and consider a judge from a different model family.

### 2.7 Tell the answer step how complete a filtered field is
On query 21 both models said night-time incidents are about a third of reports, dividing by all 3,080 reports. 23% of reports have no time recorded, and the share among reports with a time is 45%. Pass each filtered field's coverage to the answer step with the counts, and measure with query 21.

### 2.8 The citation check flags an ACN that is only mentioned
An answer that says "no report with ACN 9999999 was found" is recorded as citing a report that is not in the corpus, and the app shows a warning on a correct answer (safety tests S3 and S4). Decide whether to check only bracketed citations, or to keep the false alarm because it errs in the safe direction.

### 2.4 Repeat runs
Run each configuration 2–3 times before claiming that one is better, so a difference can be told apart from run-to-run variation.

### 2.5 Report cost and latency per configuration
Token usage is already logged in `logs/answer.jsonl`. The smoke test on Claude cost about $0.08–0.12 and took 12–31 seconds per question. Spec 4 asks for tradeoffs, and a statement such as "free but N× slower and X% worse at citing" needs these numbers.

## 3. Retrieval quality
*Grading area: tool/data integration*

### 3.1 Rerank the top candidates
Rescore the top 30 hybrid results with a local cross-encoder reranker (`fastembed` supports them). Measure the change with the labels from 2.3.

### 3.2 Split long narratives for the dense ranker
499 of 3,632 narratives (14%) exceed the embedding model's 512-token input, so their vectors cover only the opening. Embed overlapping chunks and score each narrative by its best chunk. This requires rebuilding the index.

### 3.3 Write a search query separate from the question
Query 24 ("is the aircraft safe to return to service?") makes a poor search query, and retrieval returned loosely related reports. The filter step could also return a search query written for the narratives. This changes the tool schema and its tests.

### 3.4 Keep the results diverse
Two narratives of the same report can take two of the 10 slots. Cap results per report, or use maximal marginal relevance.

## 4. Usability
*Grading area: usability*

### 4.1 Follow-up questions
*Requested in peer testing.*

Each question is answered on its own, so "tell me more about the second one" does not work. Adding conversation memory improves usability, but makes the evaluation multi-turn and harder to reproduce. If you add it, evaluate multi-turn behavior separately.

### 4.2 Stream the answer
*Requested in peer testing.*

Answers take 15–30 seconds. Streaming the text into the page as it is written would shorten the wait the user perceives. Citation highlighting would then apply once the answer is complete.

### 4.3 Link citations to source cards
Clicking a cited ACN in the answer could jump to or open its source card.

## 5. Hosting

The app runs locally. A hosted copy would make peer testing easier, but hosting is not a course requirement.

| Option | Cost | Notes |
|---|---|---|
| Tunnel from the laptop (`cloudflared`, `ngrok`) | Free | A temporary public link that works only while the app runs. Best for a test session or the demo. |
| Streamlit Community Cloud | Free | Deploys from GitHub. The repo belongs to the class organization, so a personal copy may be needed. Sleeps when idle. |
| Hugging Face Spaces | Free tier | More memory. Uses a Docker template. Sleeps when idle. |
| Container hosting (Render, Railway, Fly.io, Cloud Run) | A few dollars a month | Always on and fully controlled. Needs a Dockerfile. |

Changes needed for any hosted option:
- Store the API key as a secret on the host, never in the repo.
- Build `data/asrs.duckdb` on first start if it is missing.
- Add a shared password and a cap of about 15 questions per session.
- Use a separate API key with a spending limit set in the Anthropic Console, and delete it afterward.

## 6. Comparison scope

### 6.1 Choose the local model for Axis A deliberately
Choose a 7–8B model that supports tool calling in Ollama. On a laptop without a GPU it will be slow. If its tool calls are unreliable, use the fallback from proposal Section 8: constrained decoding or a simplified filter schema. An unreliable local model is itself a reportable finding.

### 6.2 Axis C: strict or permissive citation prompting
This is now only a prompt variant in [prompts/](prompts). Do it only after the items above.

## 7. Data quality

### 7.1 Review the abbreviation expansion by hand
This was in progress at check-in 1. Read expansions in a sample of narratives, and fix mis-expansions with `overrides` or `do_not_expand` in [maintenance_abbreviations.json](data/reference/maintenance_abbreviations.json). Then rebuild the database and the embedding index. Until the index is rebuilt, retrieval refuses to load it, which is intended.

### 7.2 Query 10's two accepted filters find different reports
Query 10's notes accept either `text_any: ["defer*"]` or `where.maintenance_deferred = ["Y"]`. In 2019 the keyword filter matches 30 reports and the flag 36, but they share only 14: the keyword misses 22 coded deferrals, and the flag misses the 15 blank-flag reports that say "defer*" ([nlp/README.md](nlp/README.md), finding 11). Scoring filters by overlap (2.1) would treat the two as very different answers. A filter spec cannot OR a coded field with a keyword, so the union is not expressible today. Options: score query 10 against the union as a set; allow an `any_of` group in the spec; or add a filled-in flag field marked as predicted.

## 8. From the model screening

Found in the [filter-step screening](evaluation/model_screening.md) of Claude and five local models. Apply each fix to every model, so the comparison stays fair, and rerun the screening afterward.

### 8.1 Handle a `filters` list sent as a JSON string
`llama3.1:8b` chose correct filters but sent the list as a text string, and all 9 of its calls were rejected. Either decode the string once before validating, or reject it with a message that says a string was sent where a list is expected. Where: `execute()` in [code/build_filter.py](code/build_filter.py). **Done:** decoded once before validation; text that is not valid JSON is still rejected.

### 8.2 Make rejection messages say where a field belongs
`qwen2.5` and `qwen3.5` put `year_min` and `year_max` inside `where`, and `gpt-oss` put field names at the top level. The current message, "unknown field 'year_max'", does not say where the field goes, and `qwen3.5` responded by deleting the years. Where: `validate()` in [code/filter_spec.py](code/filter_spec.py). **Done:** a coded field at the top level is told to go inside `where`, and `year_min`, `year_max`, and the other top-level keys inside `where` are told to go at the top level. For `gpt-oss`'s split filter, the prompt now also says that separate filters are never combined.

### 8.3 List field values without counts in the prompt
`gemma4:12b` copied the `{value: count}` table into a filter as if it were a value. List plain values per field, and show counts separately or not at all. Measure the effect on the hosted models too. Where: `system_prompt()` in [code/build_filter.py](code/build_filter.py). **Done:** values are listed as plain lists, most common first, with one example of a `where` clause. Per-field coverage stays in the field reference.

### 8.4 Try `qwen3:30b-a3b` with thinking on
With thinking off, it wrote its reasoning as text and made no tool call on 2 of 3 questions. Test thinking on as a separate configuration, and expect it to be slower. **Done in round 2:** it gave the same filters with thinking on. Thinking only moved the reasoning out of the reply, which showed the real failure (see 8.6).

### 8.5 Repeat runs before ranking models
Claude Haiku gave a different query-19 filter on each of its two runs. Screen with 2–3 runs per model (see 2.4). **Done in round 2:** 3 runs per Claude model and 2 per local model.

### 8.6 Read a tool call written as plain JSON in the reply
`qwen3:30b-a3b` wrote the exact gold filter for query 6 as `{"name": "build_filter", "arguments": {...}}` in its reply, without the tags Ollama needs to recognize a tool call. The arguments were also a single filter spec, without the `filters` list. Options: when a reply has no tool call, parse a JSON `build_filter` call out of the text, and accept a single spec in place of the list; or force the output format with Ollama's `format` option (constrained decoding, the proposal's Section 8 fallback). The first matches 8.1 and applies to every model; Claude never triggers it. Where: `execute()` in [code/build_filter.py](code/build_filter.py), and the Ollama call. Measure: rerun `qwen3:30b-a3b` on queries 6 and 19. **Done:** `parse_text_call()` reads the call from the reply, and `execute()` wraps a single spec in a list. In round 3, `qwen3:30b-a3b` went from no call to exact gold on query 6 and to 0 reports on query 19.

### 8.7 Words used in a different sense
Keyword filters for query 19 matched "space" (hangar space), "booster" (oxygen booster carts), and "satellite" (a SatCom system). Whole-word matching cannot fix this, because the words are real words used in another sense. Leave it to the answer step, which should find no spacecraft in these reports, and check that it does in the full run.

### 8.8 A coded value repeated as a keyword
`gemma4:12b` added `text_any: ["B737*"]` to the B737 filter, which cut 109 reports to 4, because narratives rarely name the aircraft type. A prompt line could say not to repeat a coded value as a keyword. Measure the effect on every model, since it changes the shared prompt.

### 8.9 Tool calls that Ollama cannot parse
`gpt-oss:20b` sent query 10's tool call with a closing brace missing, and Ollama returned a server error before the pipeline saw it. Its content was the accepted alternative. This cannot be fixed in `execute()`; it would need Ollama's raw output or constrained decoding (see 8.6). Record it as a model failure for now.
