# Progress

Where each part of the project stands. Planned work and known issues are in the [improvements backlog](../IMPROVEMENTS.md).

| Phase | State |
|-------|-------|
| Data assembly: export, reference parsing, preprocessing, profiling | Complete |
| Filter tool: spec, validation, execution against DuckDB, model tool call | Complete |
| Evaluation query set with gold filters | Complete |
| Hybrid retrieval: BM25 + local embeddings, filtered, rank fusion | Complete |
| Answer step: cited synthesis, post-generation citation check | Complete |
| Streamlit interface | Complete |
| Evaluation: all 25 queries through the whole pipeline | Complete for Claude Opus 5.5 and Claude Haiku 5.5: filters scored against gold, citation check, and a judge's verdict on behavior ([results](../evaluation/eval_results.md)) |
| Model comparison | Opus against Haiku on the full query set done; filter-step [screening](../evaluation/model_screening.md) of 2 Claude and 5 local models done. Not done: a full run on a local model, and a labeled comparison of retrieval modes |
| NLP experiments: predicting the blank deferral flag from narratives | In progress: [baselines, embeddings, an LLM zero-shot classifier, and filling the blanks for query 10](../nlp/README.md) done (keyword rule 0.79 F1, TF-IDF 0.76, bge-small embeddings 0.73, Claude Haiku zero-shot 0.82; filling the blanks doubles query 10's candidate set but changes few retrieved reports). Planned: error analysis (top TF-IDF words, a confusion matrix) |
| Safety testing | Complete: ten tests on both Claude models ([results](../evaluation/safety_results.md)) |
| Peer testing | Complete: [two testers](peer-testing.md); the filter summary line they asked for was added |
| Final report and walkthrough notebook | Complete: [report](report.md), [notebook](../notebook/walkthrough.ipynb) |
