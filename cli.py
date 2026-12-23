"""Command line entry point.

    python cli.py ingest data/docs
    python cli.py ask "What is the refund policy?"
    python cli.py chat
"""
import argparse
import json
import logging

from rag.pipeline import RAGPipeline


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    p = argparse.ArgumentParser(description="Open-source RAG pipeline")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest").add_argument("path", help="file or folder to index")
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--json", action="store_true", help="print full JSON with sources")
    sub.add_parser("chat")
    args = p.parse_args()

    rag = RAGPipeline()

    if args.cmd == "ingest":
        print(f"Indexed {rag.ingest(args.path)} chunks.")

    elif args.cmd == "ask":
        ans = rag.query(args.question)
        if args.json:
            print(json.dumps(ans.to_dict(), indent=2))
        else:
            print(ans.answer, "\n\nSources:")
            for i, h in enumerate(ans.sources, 1):
                print(f"  [{i}] {h.metadata.get('source')} p.{h.metadata.get('page')} (score {h.score:.3f})")

    elif args.cmd == "chat":
        print("Ask questions about your documents. Ctrl+C to exit.")
        while True:
            try:
                q = input("\nYou: ").strip()
            except (KeyboardInterrupt, EOFError):
                break
            if not q:
                continue
            hits, tokens = rag.stream(q)
            print("Bot: ", end="", flush=True)
            for t in tokens:
                print(t, end="", flush=True)
            print("\n" + "  ".join(f"[{i}] {h.metadata.get('source')}" for i, h in enumerate(hits, 1)))


if __name__ == "__main__":
    main()
