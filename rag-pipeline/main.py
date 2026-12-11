import argparse

from rag.pipeline import RAGPipeline

parser = argparse.ArgumentParser(description="Minimal RAG pipeline")
parser.add_argument("command", choices=["ingest", "ask"])
parser.add_argument("text", nargs="?", help="docs folder (ingest) or question (ask)")
parser.add_argument("--embedder", default="minilm", choices=["minilm", "tfidf"])
parser.add_argument("--index", default="index")
parser.add_argument("-k", type=int, default=4)
args = parser.parse_args()

rag = RAGPipeline(args.index, args.embedder)
if args.command == "ingest":
    n = rag.ingest(args.text or "data/docs")
    print(f"Indexed {n} chunks into '{args.index}/'")
else:
    out = rag.load().ask(args.text, k=args.k)
    print(out["answer"], "\n\nSources:")
    for i, s in enumerate(out["sources"], 1):
        print(f"  [{i}] {s['source']} (score {s['score']})")
