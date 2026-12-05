"""Run the evaluation set through the RAG pipeline and report quality and latency.

Usage:
    python evals/run_evals.py --label baseline
    python evals/run_evals.py --label k5 --k 5
    python evals/run_evals.py --label r20 --k 20 --retrieval-only   # skips answer generation and judging
    python evals/run_evals.py --label oracle --oracle               # generation with perfect retrieval
    python evals/run_evals.py --label judged3 --judge-runs 3        # grade every answer 3 times

Each pipeline stage is measured separately, so a failure can be traced to the
stage that caused it:
  indexed   extraction: share of a question's evidence strings that exist anywhere
            in the index. Below 1.0, no retriever can find the fact.
  recall    retrieval: share of evidence strings in the retrieved chunks.
            Evidence strings are the exact text the answer depends on (e.g. "1.14"),
            so labels stay valid when chunking changes.
  mrr       retrieval: mean reciprocal rank, 1 / rank of the first retrieved chunk
            containing evidence (1.0 = ranked first, 0.5 = second, 0 = not retrieved).
  accuracy  generation: unanswerable questions must abstain ("Not found..."). Answerable
            questions fail on abstention; otherwise an LLM judge compares with the
            reference answer.
            With --oracle, the model gets the chunks that contain the evidence instead
            of retrieved chunks, so accuracy measures generation alone (answerable
            questions only).
  judge     --judge-runs N grades each answer N times; "judge_consistency" is the share
            of answers with the same verdict every time. Use judge_agreement.py to
            compare the judge with your own labels.

Failed answerable questions get a "failure_stage": the first stage where the
evidence was lost (extraction, retrieval), or generation if all evidence reached
the model. A judge error shows up as "generation", so check those answers by hand.

Per-question results and a summary (with the configuration used) are saved to
evals/results/ so runs can be compared.
"""

import argparse
import json
import statistics
import time
from collections import Counter, defaultdict
from datetime import datetime

from langchain_core.documents import Document
from langchain_core.messages import HumanMessage

from mmrag.config import PROJECT_ROOT, get_settings
from mmrag.generation.graph import ask_rag, generate
from mmrag.llm import text_llm
from mmrag.retrieval.bm25 import load_chunks
from mmrag.retrieval.query_rewriter import plan_queries
from mmrag.retrieval.retriever import expand_tables, retrieve_many

QA_PATH = PROJECT_ROOT / "data" / "ground_truth" / "qa.jsonl"
RESULTS_DIR = PROJECT_ROOT / "evals" / "results"
NOT_FOUND = "not found in the documents"

JUDGE_PROMPT = """You are grading an answer to a question about business documents.

Question: {question}
Reference answer: {reference}
Answer to grade: {answer}

The answer is correct if it states the same key facts as the reference (same numbers, names or conclusion).
Different wording, extra detail and small rounding differences are fine.
A missing, different or contradictory key fact makes it incorrect.

Reply with exactly one word: CORRECT or INCORRECT."""


def full_text(doc: Document) -> str:
    """A chunk's text plus its whole table, if it is a table row group."""
    return doc.page_content + doc.metadata.get("parent_content", "")


def index_coverage(evidence: list[str], index: list[Document]) -> float | None:
    """Share of evidence strings found anywhere in the index. None for unanswerable questions."""
    if not evidence:
        return None
    return sum(any(e in full_text(d) for d in index) for e in evidence) / len(evidence)


def retrieval_scores(evidence: list[str], chunks: list[str]) -> tuple[float | None, float | None]:
    """Return (recall, reciprocal rank) for one question. None for unanswerable questions."""
    if not evidence:
        return None, None
    recall = sum(any(e in c for c in chunks) for e in evidence) / len(evidence)
    first_hit = next((rank for rank, c in enumerate(chunks, start=1) if any(e in c for e in evidence)), None)
    return recall, (1 / first_hit if first_hit else 0.0)


def oracle_docs(evidence: list[str], index: list[Document]) -> list[Document]:
    """Perfect retrieval: a few chunks that together contain every evidence string.

    Picks the chunk covering the most missing strings, until none are missing.
    Tables are expanded, as in normal retrieval (on copies, so the index is unchanged).
    """
    picked, missing = [], set(evidence)
    while missing:
        best = max(index, key=lambda d: sum(e in full_text(d) for e in missing))
        found = {e for e in missing if e in full_text(best)}
        if not found:  # evidence not in the index (an extraction failure)
            break
        picked.append(Document(page_content=best.page_content, metadata=dict(best.metadata)))
        missing -= found
    return expand_tables(picked)


def judge(item: dict, answer: str, runs: int = 1) -> tuple[bool, bool | None]:
    """Return (correct, unanimous). unanimous is None when no judge call was needed."""
    abstained = NOT_FOUND in answer.lower()
    if item["category"] == "unanswerable":
        return abstained, None
    if abstained:
        return False, None
    prompt = JUDGE_PROMPT.format(question=item["question"], reference=item["answer"], answer=answer)
    votes = []
    for _ in range(runs):
        verdict = text_llm().invoke([HumanMessage(prompt)]).content.upper()
        votes.append("CORRECT" in verdict and "INCORRECT" not in verdict)
    return sum(votes) > runs / 2, len(set(votes)) == 1  # majority verdict


def run_question(item: dict, k: int, mode: str, index: list[Document], judge_runs: int) -> dict:
    row = {"qid": item["qid"], "category": item["category"], "question": item["question"]}
    history = item.get("history", [])  # earlier turns, for follow-up questions
    row["indexed"] = index_coverage(item["evidence"], index)

    if mode == "retrieval":
        start = time.perf_counter()
        plan, _ = plan_queries(item["question"], history)
        docs = retrieve_many(plan.search_queries, k)
        row["latency"] = round(time.perf_counter() - start, 3)
        chunks = [d.page_content for d in docs]
        row["search_queries"] = plan.search_queries
        row["retrieved"] = [d.metadata["chunk_id"] for d in docs]

    elif mode == "oracle":
        # Follow-ups still need the rewrite to become standalone questions.
        question = plan_queries(item["question"], history)[0].question if history else item["question"]
        docs = oracle_docs(item["evidence"], index)
        start = time.perf_counter()
        update = generate({"standalone": question, "docs": docs})  # the same step the workflow uses
        chunks = [d.page_content for d in docs]
        row.update({
            "reference": item["answer"],
            "answer": update["answer"],
            "route": update["route"],
            "latency": round(time.perf_counter() - start, 3),
            "tokens": update["usage"].get("total_tokens", 0),
            "retrieved": [d.metadata["chunk_id"] for d in docs],
        })

    else:
        response = ask_rag(item["question"], history=history, k=k)
        chunks = [s.content for s in response.sources]
        row.update({
            "search_queries": response.search_queries,
            "reference": item["answer"],
            "answer": response.answer,
            "route": response.route,
            "latency": response.timings["total"],
            "timings": response.timings,  # per stage, to see where latency goes
            "steps": response.steps,
            "grounded": response.grounded,
            "unsupported_claims": response.unsupported_claims,
            "tokens": response.usage.get("total_tokens", 0),
            "retrieved": [s.chunk_id for s in response.sources],
        })

    row["recall"], row["rr"] = retrieval_scores(item["evidence"], chunks)
    if "answer" in row:
        row["correct"], row["judge_unanimous"] = judge(item, row["answer"], judge_runs)
        if not row["correct"] and row["indexed"] is not None:  # first stage that lost evidence
            row["failure_stage"] = ("extraction" if row["indexed"] < 1
                                    else "retrieval" if row["recall"] < 1 else "generation")
    return row


def summarize(rows: list[dict]) -> dict:
    answerable = [r for r in rows if r["recall"] is not None]
    latencies = sorted(r["latency"] for r in rows)
    mean = lambda key: round(statistics.mean(r[key] for r in answerable), 3) if answerable else None
    summary = {
        "n": len(rows),
        "indexed": mean("indexed"),
        "recall": mean("recall"),
        "mrr": mean("rr"),
        "latency_p50": round(statistics.median(latencies), 3),
    }
    if "correct" in rows[0]:
        judged = [r for r in rows if r["judge_unanimous"] is not None]
        summary["accuracy"] = round(sum(r["correct"] for r in rows) / len(rows), 3)
        summary["tokens"] = sum(r["tokens"] for r in rows)
        summary["failure_stages"] = dict(Counter(r["failure_stage"] for r in rows if "failure_stage" in r))
        summary["judge_consistency"] = (round(sum(r["judge_unanimous"] for r in judged) / len(judged), 3)
                                        if judged else None)
    if "steps" in rows[0]:
        summary["search_retries"] = sum("retry_search" in r["steps"] for r in rows)
        summary["revisions"] = sum(r["steps"].count("generate") > 1 for r in rows)
        summary["not_grounded"] = sum(r["grounded"] is False for r in rows)
    return summary


def print_table(summary: dict) -> None:
    fmt = lambda v: "-" if v is None else f"{v:.2f}"
    print(f"\n{'category':16} {'n':>3} {'accuracy':>9} {'indexed':>8} {'recall':>7} {'mrr':>6} {'p50 s':>6}")
    for name, s in [*summary["by_category"].items(), ("OVERALL", summary["overall"])]:
        print(f"{name:16} {s['n']:>3} {fmt(s.get('accuracy')):>9} {fmt(s['indexed']):>8} "
              f"{fmt(s['recall']):>7} {fmt(s['mrr']):>6} {s['latency_p50']:>6.2f}")
    overall = summary["overall"]
    if "failure_stages" in overall:
        print(f"\nFailures by stage: {overall['failure_stages'] or 'none'}")
        print(f"Judge consistency: {fmt(overall['judge_consistency'])} "
              f"({summary['config']['judge_runs']} verdict(s) per answer)")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="run", help="name for this run, e.g. baseline")
    parser.add_argument("--k", type=int, default=None, help="chunks to retrieve (default: settings.top_k)")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--retrieval-only", action="store_true", help="score retrieval only, no answers")
    modes.add_argument("--oracle", action="store_true", help="answer from the evidence chunks (perfect retrieval)")
    parser.add_argument("--judge-runs", type=int, default=1, help="verdicts per answer (majority wins)")
    args = parser.parse_args()

    settings = get_settings()
    k = args.k or settings.top_k
    mode = "retrieval" if args.retrieval_only else "oracle" if args.oracle else "e2e"
    items = [json.loads(line) for line in QA_PATH.open(encoding="utf-8")]
    if mode == "oracle":
        items = [item for item in items if item["evidence"]]  # unanswerable questions have no evidence
    index = load_chunks()

    rows = []
    for item in items:
        row = run_question(item, k, mode, index, args.judge_runs)
        rows.append(row)
        if "correct" in row:
            stage = f"  ({row['failure_stage']})" if "failure_stage" in row else ""
            print(f"{'PASS' if row['correct'] else 'FAIL'}  {row['qid']}  {row['category']:15} "
                  f"{row['route']:6} {row['latency']:5.1f}s{stage}")

    by_category = defaultdict(list)
    for row in rows:
        by_category[row["category"]].append(row)

    summary = {
        "label": args.label,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "config": {
            "mode": mode,
            "k": k,
            "judge_runs": args.judge_runs,
            "hybrid_search": settings.hybrid_search,
            "rerank": settings.rerank,
            "retrieval_candidates": settings.retrieval_candidates,
            "query_rewrite": settings.query_rewrite,
            "corrective_retry": settings.corrective_retry,
            "retry_score_threshold": settings.retry_score_threshold,
            "groundedness_check": settings.groundedness_check,
            "reranker_model": settings.reranker_model,
            "expand_tables": settings.expand_tables,
            "text_model": settings.text_model,
            "vision_model": settings.vision_model,
            "embedding_model": settings.embedding_model,
        },
        "overall": summarize(rows),
        "by_category": {cat: summarize(r) for cat, r in sorted(by_category.items())},
    }
    print_table(summary)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    stem = f"{datetime.now():%Y%m%d-%H%M%S}_{args.label}"
    (RESULTS_DIR / f"{stem}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    with (RESULTS_DIR / f"{stem}_results.jsonl").open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\nSaved to evals/results/{stem}_*")


if __name__ == "__main__":
    main()
