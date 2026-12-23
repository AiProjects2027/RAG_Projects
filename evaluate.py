"""Retrieval + answer evaluation on a small labelled set.

eval/questions.jsonl, one JSON object per line:
  {"question": "...", "expected_source": "policy.pdf", "expected_keywords": ["30 days", "refund"]}

Metrics:
  hit@k        - expected source appears in the top-k retrieved chunks
  MRR          - mean reciprocal rank of the first correct chunk
  keyword_rec  - share of expected keywords present in the generated answer (cheap faithfulness proxy)

Run:  python evaluate.py eval/questions.jsonl [--no-llm]
"""
import argparse
import json

from rag.pipeline import RAGPipeline


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--no-llm", action="store_true", help="evaluate retrieval only (fast)")
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.path, encoding="utf-8") if l.strip()]
    rag = RAGPipeline()
    hits_at_k, rr, kw = 0, 0.0, []

    for row in rows:
        hits = rag.retrieve(row["question"])
        sources = [str(h.metadata.get("source", "")) for h in hits]
        rank = next((i for i, s in enumerate(sources, 1) if row["expected_source"] in s), None)
        hits_at_k += rank is not None
        rr += 1 / rank if rank else 0

        line = f"{'OK ' if rank else 'MISS'} rank={rank} | {row['question'][:70]}"
        if not args.no_llm and row.get("expected_keywords"):
            answer = rag.query(row["question"]).answer.lower()
            found = sum(k.lower() in answer for k in row["expected_keywords"])
            kw.append(found / len(row["expected_keywords"]))
            line += f" | keywords {found}/{len(row['expected_keywords'])}"
        print(line)

    n = len(rows)
    print(f"\nQuestions: {n}")
    print(f"hit@{rag.cfg.top_k_final}: {hits_at_k / n:.2%}")
    print(f"MRR:       {rr / n:.3f}")
    if kw:
        print(f"Keyword recall in answers: {sum(kw) / len(kw):.2%}")


if __name__ == "__main__":
    main()
