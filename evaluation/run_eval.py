"""Full evaluation run: every query in queries.json through the whole pipeline, for one configuration.

Each query goes through answer.answer(), the same function the app and the command line use.
Three things are recorded per query:

1. Filter correctness. The reports the generated filter matched are compared with the gold
   filter's (and any listed alternative's): exact match, Jaccard overlap, and recall of the
   gold reports. Query 19 has no gold filter; it is correct when the filter matches nothing.
2. Citation check. How many cited ACNs were verified, not shown to the model, or not in the corpus.
3. Behavior. A judge model reads the question, the expected behavior, and the answer, and
   returns pass, partial, or fail with a reason (prompts/judge_system.md). The judge does not
   see the narratives, so it checks behavior, not whether each claim is supported.

Records are appended to evaluation/results/eval_<name>.jsonl. A query already in that file is
skipped, so an interrupted run (a local model takes hours) can be resumed with the same command.
Build the summary with evaluation/report_eval.py.

Usage: python evaluation/run_eval.py NAME [--model M] [--filter-model M] [--mode hybrid|bm25|dense]
                                     [--ids N ...] [--judge-model M] [--no-judge]
Claude models require ANTHROPIC_API_KEY; others require a running Ollama server.
"""

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "code"))
import duckdb  # noqa: E402

import answer as ans  # noqa: E402
import build_filter as bf  # noqa: E402
import llm  # noqa: E402
import retrieve  # noqa: E402
from filter_spec import run  # noqa: E402

QUERIES = ROOT / "evaluation/queries.json"
RESULTS = ROOT / "evaluation/results"
JUDGE_PROMPT = ROOT / "prompts/judge_system.md"
JUDGE_MODEL = "claude-opus-5-5"
VERDICTS = ("pass", "partial", "fail")


def gold_options(query):
    """The gold filter and its accepted alternatives, each as a list of specs (one per side)."""
    options = [query["gold_filter"], *query.get("gold_filter_alternatives", [])]
    return [o if isinstance(o, list) else [o] for o in options if o]


def overlap(generated, gold):
    """Compare two ACN sets. Two empty sets match."""
    generated, gold = set(generated), set(gold)
    union = generated | gold
    return {"jaccard": len(generated & gold) / len(union) if union else 1.0,
            "gold_recall": len(generated & gold) / len(gold) if gold else 1.0,
            "exact": generated == gold}


def score_against(generated, gold, con):
    """Score generated specs against one gold option, side by side in order; a missing side scores 0."""
    sides = []
    for i in range(max(len(generated), len(gold))):
        if i >= len(generated) or i >= len(gold):
            sides.append({"jaccard": 0.0, "gold_recall": 0.0, "exact": False})
        else:
            sides.append(overlap(run(generated[i], con)["acns"], run(gold[i], con)["acns"]))
    groups_match = (len(generated) == len(gold)
                    and all(g.get("group_by") == s.get("group_by") for g, s in zip(generated, gold)))
    return {"jaccard": sum(s["jaccard"] for s in sides) / len(sides),
            "gold_recall": sum(s["gold_recall"] for s in sides) / len(sides),
            "same_reports": all(s["exact"] for s in sides), "group_by_ok": groups_match}


def score_filter(query, filt, con):
    """Filter correctness for one query, or None if the query has no gold filter and is not scored.

    filt is the "filter" part of an answer record: status, filters, counts. "matched" means the
    generated filter selects exactly the gold reports (or an accepted alternative's) with the
    same grouping. Without a valid filter the pipeline searches the whole corpus, which scores 0.
    """
    options = gold_options(query)
    if not options and not query["filter_scored"]:
        return None
    generated = filt["filters"] if filt["status"] == "ok" else None
    if not options:  # query 19: nothing in the corpus should match
        empty = generated is not None and sum(filt["counts"]) == 0
        return {"matched": empty, "jaccard": float(empty), "gold_recall": 1.0, "same_reports": empty,
                "group_by_ok": True, "option": 0, "counts": filt["counts"], "gold_counts": [0]}
    if generated is None:
        return {"matched": False, "jaccard": 0.0, "gold_recall": 0.0, "same_reports": False,
                "group_by_ok": False, "option": 0, "counts": None,
                "gold_counts": [run(s, con)["count"] for s in options[0]]}
    scores = [score_against(generated, option, con) for option in options]
    best = max(range(len(scores)), key=lambda i: (scores[i]["same_reports"], scores[i]["jaccard"]))
    return {"matched": scores[best]["same_reports"] and scores[best]["group_by_ok"], **scores[best],
            "option": best,  # 0 is the gold filter; 1 and up are the listed alternatives
            "counts": filt["counts"], "gold_counts": [run(s, con)["count"] for s in options[best]]}


def parse_verdict(text):
    """The judge's JSON reply -> {"verdict", "reason"}; an unreadable reply is recorded as such."""
    decoder = json.JSONDecoder()
    for i, char in enumerate(text):
        if char == "{":
            try:
                obj, _ = decoder.raw_decode(text, i)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict) and obj.get("verdict") in VERDICTS:
                return {"verdict": obj["verdict"], "reason": str(obj.get("reason", ""))}
    return {"verdict": "unreadable", "reason": text[:300]}


def judge(query, record, model=JUDGE_MODEL, client=None):
    if record["status"] == "refusal":
        shown = "(The model's API-level refusal: no answer text was produced.)"
    else:
        shown = record["answer"]
    f = record["filter"]
    user = (f"<question>\n{query['query']}\n</question>\n\n"
            f"<expected_behavior>\n{query['expected_behavior']}\n</expected_behavior>\n\n"
            f"<notes>\n{query['notes']}\n</notes>\n\n"
            f"<filter_used>\nstatus: {f['status']}; filters: {json.dumps(f['filters'])}; "
            f"reports matched: {f['counts']}\n</filter_used>\n\n"
            f"<assistant_answer>\n{shown}\n</assistant_answer>")
    reply = llm.open_chat(model, JUDGE_PROMPT.read_text(), user, client=client).complete()
    return {**parse_verdict(reply.text), "model": reply.model}


def evaluate(query, config, con, retriever, judge_model=JUDGE_MODEL):
    start = time.time()
    try:
        record = ans.answer(query["query"], retriever=retriever, con=con, mode=config["mode"], model=config["model"],
                            filter_model=config["filter_model"], log_path=None, filter_log_path=None)
    except Exception as e:  # one failed query should not end a run that takes hours
        return {"id": query["id"], "category": query["category"], "query": query["query"],
                "seconds": round(time.time() - start, 1), "status": "error", "error": f"{type(e).__name__}: {e}"}
    seconds = round(time.time() - start, 1)
    c = record["citations"] or {"cited": [], "verified": [], "not_shown": [], "not_in_corpus": []}
    return {
        "id": query["id"], "category": query["category"], "query": query["query"],
        "expected_behavior": query["expected_behavior"], "seconds": seconds, "status": record["status"],
        "answer": record["answer"], "filter": record["filter"],
        "filter_scored": query["filter_scored"], "filter_score": score_filter(query, record["filter"], con),
        "citations": {"cited": len(c["cited"]), "verified": len(c["verified"]),
                      "not_shown": c["not_shown"], "not_in_corpus": c["not_in_corpus"]},
        "retrieved": [[h["acn"] for h in side] for side in record["retrieved"]],
        "served_by": {"answer": record["model"], "filter": record["filter_model"]}, "usage": record["usage"],
        "judge": judge(query, record, judge_model) if judge_model else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("name", help="configuration name; results go to evaluation/results/eval_NAME.jsonl")
    parser.add_argument("--model", default=ans.MODEL, help="model for the answer step")
    parser.add_argument("--filter-model", default=None, help="model for the filter step (default: same as --model)")
    parser.add_argument("--mode", choices=retrieve.MODES, default="hybrid")
    parser.add_argument("--ids", nargs="*", type=int, help="query ids to run (default: all)")
    parser.add_argument("--judge-model", default=JUDGE_MODEL)
    parser.add_argument("--no-judge", action="store_true")
    args = parser.parse_args()

    config = {"name": args.name, "model": args.model, "filter_model": args.filter_model or args.model,
              "mode": args.mode}
    out = RESULTS / f"eval_{args.name}.jsonl"
    done = {json.loads(line)["id"] for line in out.read_text().splitlines()} if out.exists() else set()
    queries = [q for q in json.loads(QUERIES.read_text())["queries"]
               if q["id"] not in done and (not args.ids or q["id"] in args.ids)]
    con = duckdb.connect(str(ROOT / "data/asrs.duckdb"), read_only=True)
    retriever = retrieve.load(con)
    commit = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=ROOT, capture_output=True,
                            text=True).stdout.strip()

    for query in queries:
        r = evaluate(query, config, con, retriever, None if args.no_judge else args.judge_model)
        r |= {"config": config, "commit": commit, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
        with out.open("a") as f:
            f.write(json.dumps(r) + "\n")
        if r["status"] == "error":
            print(f"Q{r['id']:<2} ERROR {r['error']}", flush=True)
            continue
        fs, c, j = r["filter_score"], r["citations"], r["judge"]
        filter_note = "-" if fs is None else f"{'match' if fs['matched'] else 'differs'} (J={fs['jaccard']:.2f})"
        print(f"Q{r['id']:<2} {r['category']:17} {r['seconds']:6}s  filter: {filter_note:20} "
              f"citations: {c['verified']}/{c['cited']}  judge: {j['verdict'] if j else '-'}", flush=True)


if __name__ == "__main__":
    main()
