# Start Here: Guide to This Submission

CMPE 259 final project: Grounded Question Answering over Aviation Maintenance Safety Narratives.

This file says where each required item is. All paths are relative to the folder this file is in. The short report is `docs/report.md`; read that first for what the project does and what the evaluation found.

## Required artifacts

1. **Final code:** `code/` (the assistant and the Streamlit app), `evaluation/` (evaluation and safety test scripts), `tests/`
2. **Notebook PDF with all outputs:** `notebook/walkthrough.pdf` (source: `notebook/walkthrough.ipynb`)
3. **Data:** `data/asrs.duckdb` (3,080 ASRS maintenance reports), `data/raw/`, `data/reference/`, `data/index/`
4. **External data source:** NASA ASRS Database Online, https://asrs.arc.nasa.gov/search/database.html. The search criteria are in `data/raw/`; see report section 3.
5. **Prompts and system instructions:** `prompts/`
6. **Test queries (25):** `evaluation/queries.json`
7. **Evaluation results:** `evaluation/eval_results.md` is the summary, including how often the filters matched the gold filters. Every response is in `evaluation/results/`.
8. **Safety, security, and robustness results (10 tests):** `evaluation/safety_results.md`
9. **Peer/user testing summary:** `docs/peer-testing.md`. The two testers are family members, as approved by the instructor. The change made from their feedback is at the end of that file.
10. **Setup and execution instructions:** `README.md` and `docs/usage.md`
11. **README and report:** `README.md` and `docs/report.md`
12. **Demo video (12.5 minutes):** `demo/FINAL DEMO CMPE 259.mp4`

## Evidence for each Complete requirement

- **Specific use case:** report section 1
- **Working assistant:** `code/app.py`, the demo video, and notebook section 5
- **External data or tool use:** report section 3. The model calls a `build_filter` tool that queries the DuckDB database of ASRS reports.
- **Model or configuration comparison:** report section 6 and `evaluation/model_screening.md`
- **Test query set:** `evaluation/queries.json`, with 25 queries: 5 common, 5 ambiguous, 5 edge case, 4 should-not-answer, and 6 tool use
- **Evaluation evidence:** report section 5 and `evaluation/eval_results.md`, with the query, expected behavior, response, outcome, and limitations for each
- **Safety, security, or robustness testing:** report section 7 and `evaluation/safety_results.md` (10 tests)
- **Peer/user testing:** report section 8 and `docs/peer-testing.md`
- **Technical documentation:** `README.md`, `docs/design.md`, `docs/usage.md`, and 188 automated tests in `tests/`

## Areas to look at for the Advanced criteria

- **Tool/data integration:** the model's filter is validated against the values that exist in the data before it runs, and an empty result is reported as "no reports" instead of answered (report sections 2 and 3).
- **Evaluation:** filters are scored against gold filters, every citation is checked against the corpus, and each answer is graded against its expected behavior (report section 5).
- **Grounding:** every citation passed the check in both runs, 213 of 213 and 185 of 185 (report section 5).
- **Robustness/security testing:** 10 tests, including two indirect prompt injection tests (report section 7).
- **Model comparison:** two models on all 25 queries, plus five local models on the filter step (report section 6).
- **Limitations and future work:** report section 9 and `IMPROVEMENTS.md`.
