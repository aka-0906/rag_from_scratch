"""Retrieval evaluation: Hit@k and MRR on a small hand-labelled question set."""
import argparse
import json

from rag.pipeline import RAGPipeline

parser = argparse.ArgumentParser()
parser.add_argument("--embedder", default="minilm", choices=["minilm", "tfidf"])
parser.add_argument("--index", default="index")
parser.add_argument("-k", type=int, default=3)
args = parser.parse_args()

rag = RAGPipeline(args.index, args.embedder).load()
qa = json.load(open("data/eval_questions.json"))
hits, rr = 0, 0.0
for item in qa:
    sources = [c.source for c, _ in rag.retrieve(item["question"], k=args.k)]
    if item["source"] in sources:
        hits += 1
        rr += 1 / (sources.index(item["source"]) + 1)
print(f"{args.embedder}: Hit@{args.k} = {hits / len(qa):.2f}  MRR = {rr / len(qa):.2f}  (n={len(qa)})")
