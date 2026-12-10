"""Evaluate retrieval and answer quality on a labelled question set.

Metrics
  Retrieval (no LLM needed):
    * hit@5 (reranked)   — a chunk from an expected file+page is among the 5 chunks sent to the LLM
    * hit@5 (no rerank)  — same, using raw vector-search order (ablation for the reranker)
    * hit@20             — expected chunk is among the 20 vector-search candidates (recall ceiling)
    * MRR@5 (reranked)
  Answer (needs an LLM key):
    * accuracy via LLM-as-judge for answerable questions (correct = 1, partially correct = 0.5)
    * refusal accuracy on unanswerable questions (must say "not found", no judge needed)
    * language match — reply language equals question language

Usage
  python evals/run_evals.py                    # full run (retrieval + answers + judge)
  python evals/run_evals.py --retrieval-only   # no API key needed
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from llm import LLMClient, LLMError, ask, detect_language, get_llm  # noqa: E402
from retrieval import retrieve  # noqa: E402
from vectorstore import RetrievedChunk, VectorStore, ingest_file  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parent

JUDGE_SYSTEM_PROMPT = """You are a strict grader for a document question-answering system. Compare the \
system's answer with the reference answer for the given question. Judge factual agreement only; ignore style, \
length, language (Arabic vs English) and citation markers like [1]. Extra correct detail is fine; any statement \
that contradicts the reference is not.

Respond with a single JSON object and nothing else:
{"verdict": "correct" | "partially_correct" | "incorrect", "reason": "<one short sentence>"}"""

VERDICT_SCORES = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}


@dataclass
class QuestionResult:
    id: str
    question: str
    answerable: bool
    hit_at_5: bool | None = None
    hit_at_5_no_rerank: bool | None = None
    hit_at_20: bool | None = None
    reciprocal_rank: float | None = None
    reciprocal_rank_no_rerank: float | None = None
    top_sources: list[str] = field(default_factory=list)
    answer: str | None = None
    found: bool | None = None
    verdict: str | None = None
    judge_reason: str | None = None
    score: float | None = None
    language_match: bool | None = None
    latency_s: float | None = None
    error: str | None = None


def _matches(chunk: RetrievedChunk, expected: list[dict]) -> bool:
    return any(chunk.chunk.file_name == e["file"] and chunk.chunk.page_number == e["page"] for e in expected)


def _first_hit_rank(chunks: list[RetrievedChunk], expected: list[dict]) -> int | None:
    return next((i for i, c in enumerate(chunks, start=1) if _matches(c, expected)), None)


def judge(llm: LLMClient, question: str, reference: str, answer: str) -> tuple[str, str]:
    prompt = f"Question: {question}\n\nReference answer: {reference}\n\nSystem answer: {answer}"
    raw = llm.complete(JUDGE_SYSTEM_PROMPT, [{"role": "user", "content": prompt}], max_tokens=400, effort="low")
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    try:
        data = json.loads(match.group(0) if match else raw)
        verdict = str(data.get("verdict", "")).strip().lower()
        if verdict not in VERDICT_SCORES:
            raise ValueError(verdict)
        return verdict, str(data.get("reason", ""))
    except (ValueError, json.JSONDecodeError):
        return "incorrect", f"Unparseable judge output: {raw[:200]}"


def build_store(data_dir: Path, collection: str, fresh: bool = True) -> VectorStore:
    # A separate collection keeps eval documents out of the app's document list.
    store = VectorStore(collection_name=collection)
    if fresh:
        store.clear()  # re-index from scratch so loader/chunker/OCR changes are actually measured
    for path in sorted(data_dir.iterdir()):
        if path.suffix.lower() in {".pdf", ".docx", ".txt"}:
            result = ingest_file(store, path.name, path.read_bytes())
            status = "cached" if result.already_indexed else f"{result.num_chunks} chunks, OCR pages: {result.ocr_pages}"
            print(f"  indexed {path.name}: {status}")
    return store


def run(args: argparse.Namespace) -> dict:
    questions = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    print(f"Indexing documents from {args.data_dir} …")
    store = build_store(Path(args.data_dir), args.collection, fresh=not args.keep_index)

    llm: LLMClient | None = None
    if not args.retrieval_only:
        try:
            llm = get_llm(args.provider)
        except LLMError as exc:
            print(f"! LLM unavailable ({exc}) — running retrieval metrics only.")

    results: list[QuestionResult] = []
    for q in questions:
        r = QuestionResult(id=q["id"], question=q["question"], answerable=q["answerable"])
        expected = q.get("expected_sources", [])

        # The retrieval eval uses the standalone form for follow-ups when we have it; for a pure
        # retrieval run we approximate it by prefixing the previous user turn.
        retrieval_query = q["question"]
        if q.get("history") and llm is None:
            retrieval_query = f"{q['history'][-2]['content']} {q['question']}"

        if q["answerable"] and llm is None:
            reranked = retrieve(store, retrieval_query)
            raw = retrieve(store, retrieval_query, use_reranker=False, top_n=20)
            _score_retrieval(r, reranked.chunks, raw.chunks, expected)

        if llm is not None:
            start = time.perf_counter()
            try:
                answer = ask(llm, store, q["question"], history=q.get("history"))
            except LLMError as exc:
                r.error = str(exc)
                results.append(r)
                print(f"  {r.id}: ERROR {exc}")
                continue
            r.latency_s = round(time.perf_counter() - start, 2)
            r.answer, r.found = answer.text, answer.found
            r.language_match = detect_language(answer.text) == detect_language(q["question"])

            if q["answerable"]:
                # Score retrieval on the exact query the pipeline used (after follow-up rewriting).
                raw = retrieve(store, answer.standalone_question, use_reranker=False, top_n=20)
                reranked_chunks = answer.retrieval.chunks if answer.retrieval else []
                _score_retrieval(r, reranked_chunks, raw.chunks, expected)
                if answer.found:
                    r.verdict, r.judge_reason = judge(llm, q["question"], q["expected_answer"], answer.text)
                else:
                    r.verdict, r.judge_reason = "incorrect", "System said the answer was not in the documents."
            else:
                r.verdict = "correct" if not answer.found else "incorrect"
                r.judge_reason = "Correctly refused." if not answer.found else "Answered a question with no answer in the documents."
            r.score = VERDICT_SCORES[r.verdict]

        results.append(r)
        print(f"  {r.id}: hit@5={r.hit_at_5} verdict={r.verdict}")

    return summarise(results, llm)


def _score_retrieval(
    r: QuestionResult, reranked: list[RetrievedChunk], raw: list[RetrievedChunk], expected: list[dict]
) -> None:
    rank = _first_hit_rank(reranked[:5], expected)
    r.hit_at_5 = rank is not None
    r.reciprocal_rank = 1.0 / rank if rank else 0.0
    raw_rank = _first_hit_rank(raw[:5], expected)
    r.hit_at_5_no_rerank = raw_rank is not None
    r.reciprocal_rank_no_rerank = 1.0 / raw_rank if raw_rank else 0.0
    r.hit_at_20 = _first_hit_rank(raw[:20], expected) is not None
    r.top_sources = [f"{c.chunk.file_name} p{c.chunk.page_number} ({c.rerank_score or 0:.2f})" for c in reranked[:5]]


def _mean(values: list[float]) -> float | None:
    return round(sum(values) / len(values), 3) if values else None


def summarise(results: list[QuestionResult], llm: LLMClient | None) -> dict:
    answerable = [r for r in results if r.answerable and r.hit_at_5 is not None]
    judged = [r for r in results if r.answerable and r.score is not None]
    unanswerable = [r for r in results if not r.answerable and r.score is not None]
    metrics = {
        "num_questions": len(results),
        "retrieval_hit_at_5_reranked": _mean([float(r.hit_at_5) for r in answerable]),
        "retrieval_hit_at_5_no_rerank": _mean([float(r.hit_at_5_no_rerank) for r in answerable]),
        "retrieval_hit_at_20": _mean([float(r.hit_at_20) for r in answerable]),
        "retrieval_mrr_at_5": _mean([r.reciprocal_rank or 0.0 for r in answerable]),
        "retrieval_mrr_at_5_no_rerank": _mean([r.reciprocal_rank_no_rerank or 0.0 for r in answerable]),
        "answer_accuracy_llm_judge": _mean([r.score or 0.0 for r in judged]),
        "refusal_accuracy": _mean([r.score or 0.0 for r in unanswerable]),
        "overall_accuracy": _mean([r.score or 0.0 for r in judged + unanswerable]),
        "language_match_rate": _mean([float(r.language_match) for r in results if r.language_match is not None]),
        "mean_latency_s": _mean([r.latency_s for r in results if r.latency_s is not None]),
        "errors": sum(1 for r in results if r.error),
        "llm": llm.name if llm else None,
    }
    return {"metrics": metrics, "results": [asdict(r) for r in results]}


def write_reports(report: dict, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    m = report["metrics"]
    lines = ["# Evaluation report", "", f"LLM: `{m['llm']}`", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in m.items() if k != "llm"]
    lines += ["", "| ID | Question | hit@5 | Verdict | Reason |", "|---|---|---|---|---|"]
    for r in report["results"]:
        reason = (r["judge_reason"] or r["error"] or "").replace("|", "/")
        lines.append(f"| {r['id']} | {r['question']} | {r['hit_at_5']} | {r['verdict']} | {reason} |")
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(EVAL_DIR / "questions.json"))
    parser.add_argument("--data-dir", default=str(EVAL_DIR / "data"))
    parser.add_argument("--collection", default="eval", help="Supabase collection, kept separate from the app's")
    parser.add_argument("--out-dir", default=str(EVAL_DIR / "results"))
    parser.add_argument("--provider", default=None, help="anthropic | openai (defaults to LLM_PROVIDER)")
    parser.add_argument("--keep-index", action="store_true", help="reuse the existing eval index instead of rebuilding it")
    parser.add_argument("--retrieval-only", action="store_true", help="skip answer generation and judging")
    args = parser.parse_args()

    report = run(args)
    write_reports(report, Path(args.out_dir))
    print("\n" + json.dumps(report["metrics"], ensure_ascii=False, indent=2))
    print(f"\nReports written to {args.out_dir}/report.md and report.json")


if __name__ == "__main__":
    main()
