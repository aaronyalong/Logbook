# Project Check-in 2 — Individual Report

**Project:** Grounded Question Answering over Aviation Maintenance Safety Narratives
**Author:** Aaron Yalong · CMPE 259, Fall 2026 · November 20, 2026

## Project Activities Completed

Since check-in 1, the assistant works end to end: a question becomes a validated filter, the filtered narratives are searched, and the model writes an answer in which every claim cites a report.

**Filter tool call.** Connected `build_filter` as an LLM tool call. The system prompt gives the model a reference for the 23 filterable fields and every value observed in the corpus. Each call is validated before it runs. A rejected call goes back to the model with the problems listed, and it can correct itself, up to three calls. A comparison question produces one filter per side. Every call, its validation errors, and its match counts are logged, so a filter error can be told apart from a retrieval error.

**Hybrid retrieval.** BM25 and dense similarity each rank the narratives that the filter selected, and the two rankings are merged with reciprocal rank fusion. Embeddings come from a local model (`BAAI/bge-small-en-v1.5`), so retrieval needs no network or GPU. The index for all 3,632 narratives is committed, and retrieval refuses to load an index that no longer matches the database. Dense-only and BM25-only modes are built in; dense-only is the naive-RAG baseline for the retrieval comparison (Axis B).

**Cited answer and citation check.** The model answers only from the retrieved reports and cites each claim as `[ACN n]`. After generation, every cited ACN is sorted into verified (shown to the model), not shown, or not in the corpus. Narrative text is escaped and treated as untrusted data. In a smoke test on 6 evaluation queries, all 60 citations were verified; a question took 12–31 seconds and cost about $0.08–0.12.

**Streamlit interface.** The app highlights each citation, shows a source card with the ASRS synopsis and full narratives for every cited report, and has a "How this answer was built" panel with the filter, match counts, and retrieved narratives. It also switches between hybrid and dense-only retrieval and saves thumbs up/down feedback for peer testing.

**Defects found in testing and fixed.**
- *Keyword matching:* keywords matched inside other words, so "MEL" matched *extremely* and *smell*. Keywords now match whole words, with plurals, and a trailing `*` matches a prefix (`defer*`). Corpus-wide, "MEL" went from 503 reports to 405, and "ISS" from 1,114 to 0.
- *Words that are not topics:* for the spacecraft query, the filter searched "NASA" and matched reports that only mention filing a NASA ASRS form. The prompt now says so; this became rarer but was not eliminated.

**Model screening for the model comparison (Axis A).** Tested whether 2 Claude models and 5 local open-weight models (through Ollama, on a laptop CPU) can drive the filter tool, on 3 queries over 3 rounds, with pipeline fixes between rounds.
- The Claude models produced a valid call on every question (22 of 22 calls accepted). Claude Haiku matched the gold filter exactly on two of the three queries in all 3 runs.
- No local model was correct on all three queries at first. Most local failures were in the format, not the content: one model sent its filter list as text, and another wrote the correct tool call as plain JSON in its reply.
- Four fixes were applied to every model, each with before-and-after results: decoding a list sent as text, rejection messages that say where a misplaced key belongs, plain value lists in the prompt, and reading a tool call written as text. After them, `qwen3:30b-a3b` was correct on all three queries.
- Validation cannot catch a valid filter that is wrong. `gemma4:12b` added the aircraft type as a narrative keyword and matched 4 reports instead of 109.
- Chosen for the full comparison: `qwen3:30b-a3b` (strongest local model, 4–8 minutes per filter) and `gemma4:12b` (about 30 seconds per filter).

**Provider layer.** The whole pipeline now runs on Claude or on a local model, and the filter and answer steps can use different models. The prompts, tools, validation, and citation check are identical for every model, so only the model changes in the comparison. One question was run end to end on both paths: Claude took 23 seconds; `gemma4:12b` took 8 minutes, and all 10 of its citations were verified.

**NLP experiment: predicting a blank coded field.** ASRS analysts coded the "maintenance deferred" flag for only 1,183 of 3,080 reports, which weakens questions about deferred maintenance. I trained classifiers to predict the flag from the narratives and compared them on a fixed, stratified test set of 237 reports:

| Method | F1 on the Y class (95% interval) |
|---|---|
| Keyword rule (`defer*` or `MEL`) | 0.79 (0.71–0.86) |
| TF-IDF + logistic regression | 0.76 (0.68–0.84) |
| Sentence embeddings (bge-small) + logistic regression | 0.73 (0.65–0.81) |
| Claude Haiku, zero-shot from the field's definition | 0.82 (0.74–0.89) |

- A one-line rule matched every learned model within noise. Sentence embeddings did worst, because whether an item was deferred is a detail inside the story, not its topic.
- The LLM was better where reading matters ("it could have been deferred, but…"), but not significantly (McNemar exact test, p = 0.58).
- The analysts' labels set the ceiling. A sharper definition, developed on a separate dev split of training reports, scored lower, because the analysts coded the same situation both ways. It was rejected on the dev split and never run on the test set.
- Filling the blank flags doubles the reports that evaluation query 10 can search for 2019 (30 to about 60), but 7–8 of the 10 narratives the answer model reads stay the same. It was therefore not wired into the pipeline.
- This also exposed a problem in my evaluation set: query 10's two accepted gold filters share only 14 of their 30 and 36 reports.

**Testing and documentation.** The unit tests grew from 74 to 177. They cover the tool loop, retrieval, the answer step, the provider layer, the app, and the NLP experiment, with scripted model responses, so they need no API key or model server. The README was reduced to a public overview, with design notes, command-line usage, and progress moved to `docs/`. An improvements backlog records each known issue, the planned fix, and how to measure it.

## Project Activities in Progress

- **Model comparison (Axis A).** The screening and the provider layer are done. The next piece is the evaluation runner: it runs all 25 queries for a chosen model, scores each generated filter by its overlap with the gold filter, and records citation validity, cost, and latency.
- **NLP experiment.** Error analysis remains: the words the TF-IDF model weights most, and a confusion matrix.

## Project Activities Planned

- **Full model comparison:** all 25 queries on Claude, `gemma4:12b`, and `qwen3:30b-a3b`, with repeat runs on a smaller set of queries. The local runs take several hours each and will run unattended.
- **Retrieval comparison (Axis B):** hybrid against dense-only and BM25-only. I will label the relevance of the top 10 results for about 10 queries and report precision@10, then test a cross-encoder reranker with the same labels.
- **Groundedness:** an LLM judge checks each cited sentence against the report it cites, validated against about 20 of my own judgments, following Gao et al. (2023), *Enabling Large Language Models to Generate Text with Citations* (ALCE).
- **Citation enforcement:** decide what happens when a citation fails the check (regenerate or remove the sentence), and measure how often it fails for each model.
- **Safety testing:** the six tests from proposal Section 7, including the poisoned-record prompt-injection test.
- **Peer testing:** sessions with two classmates, using the app's feedback log.
- **Abbreviation review:** the manual review of expansions on sampled narratives, open since check-in 1.
- **Literature review:** Lewis et al. (2020) on retrieval-augmented generation; Gao et al. (2023) for citation evaluation; Greshake et al. (2023) on indirect prompt injection.
- **Demo recording, final report, and presentation.**

## GitHub/Google Drive links

- Project repository: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/tree/main/project
- Design notes: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/blob/main/project/docs/design.md
- Model screening results: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/blob/main/project/evaluation/model_screening.md
- NLP experiment: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/blob/main/project/nlp/README.md
- Improvements backlog: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/blob/main/project/IMPROVEMENTS.md
- Evaluation query set: https://github.com/fa26-sjsu-cmpe259/cmpe259-014480362/blob/main/project/evaluation/queries.json
