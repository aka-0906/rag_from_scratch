# RAG Pipeline

A small, modular **retrieval-augmented generation** pipeline: load documents, chunk them, embed them, retrieve the most relevant chunks for a question, and generate a grounded answer with source citations. Served as a CLI and a FastAPI endpoint, with a retrieval evaluation script and tests.

The sample knowledge base (`data/docs/`) is a set of short notes on computer-vision topics: detection, transfer learning, re-identification, tracking, adversarial attacks and multimodal learning.

## Pipeline
```
documents (.md/.txt/.pdf)
   -> sentence-aware chunking (with overlap)
   -> embeddings (MiniLM dense  |  TF-IDF sparse baseline)
   -> cosine-similarity vector store (saved to disk)
   -> top-k retrieval
   -> LLM answer grounded in retrieved context, with [n] citations
```

| Module | Role |
|---|---|
| `rag/loader.py` | Loads text, markdown and PDF files |
| `rag/chunker.py` | Packs whole sentences into chunks of up to N words, with sentence overlap |
| `rag/embedder.py` | `all-MiniLM-L6-v2` sentence embeddings, or an offline TF-IDF baseline |
| `rag/vector_store.py` | Normalised-embedding index with cosine search, save/load |
| `rag/generator.py` | Builds a grounded prompt; calls Claude or OpenAI if a key is set, else returns an extractive answer |
| `rag/pipeline.py` | Ties ingest, retrieve and answer together |

## Quickstart
```bash
pip install -r requirements.txt

python main.py ingest data/docs                 # build the index
python main.py ask "What does triplet loss do?"  # ask a question
```
Use `--embedder tfidf` to run fully offline. For LLM answers, set `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` (optional `RAG_MODEL`). Without a key the pipeline still returns the best retrieved passage.

### REST API
```bash
uvicorn api:app --reload
# POST /ask  {"question": "How does ByteTrack improve association?", "k": 4}
```

## Evaluation
`evaluate.py` measures retrieval on 12 hand-labelled questions (`data/eval_questions.json`), checking whether the correct source document is retrieved.

```bash
python evaluate.py --embedder tfidf -k 3
python evaluate.py --embedder minilm -k 3
```

| Embedder | Hit@1 | Hit@3 | MRR@3 |
|---|---|---|---|
| TF-IDF | 0.92 | 1.00 | 0.96 |
| MiniLM | run `evaluate.py` | | |

## Tests
```bash
pytest -q
```

## Possible extensions
Hybrid (dense + sparse) retrieval, cross-encoder re-ranking, FAISS for large corpora, answer-faithfulness evaluation.
