# rag-hybrid-search-pipeline

Hybrid keyword + vector search for RAG pipelines — BM25 and hashing embeddings implemented from scratch, fused with reciprocal-rank fusion, Python standard library only.

## What it does

- **Ingestion & chunking** — documents are split into overlapping word-window chunks with configurable `chunk_size` and `overlap` (`rag_hybrid_search/chunking.py`).
- **Keyword search** — a from-scratch BM25 index with configurable `k1`/`b`, smoothed IDF, length normalisation, and a small English stopword list (`bm25.py`, `text.py`).
- **Vector search** — deterministic hashing embeddings (signed token hashing into a fixed-size, L2-normalised vector) ranked by cosine similarity (`embeddings.py`).
- **Hybrid ranking** — reciprocal-rank fusion (RRF, configurable `rrf_k` and per-ranking weights) by default, or min-max-normalised weighted score fusion (`search.py`).
- **Evaluation** — recall@k and mean reciprocal rank (MRR) against a labelled question set, computed at document level after de-duplicating chunks (`evaluate.py`).
- **Sample data** — an included hand-written sample corpus (12 short documents) and 10 labelled sample questions with known relevant document ids (`sample_data.py`). All sample data is labelled as sample data in code, demo output, and here.

## Architecture

```mermaid
flowchart LR
    D[Documents] --> C[Chunking<br/>overlapping word windows]
    C --> B[BM25 index<br/>keyword ranking]
    C --> E[Hashing embedder<br/>cosine similarity]
    Q[Query] --> B
    Q --> E
    B --> F[Fusion<br/>RRF or weighted scores]
    E --> F
    F --> R[Ranked chunks]
    R --> V[Evaluation<br/>recall@k, MRR]
```

## How to run

No dependencies; Python 3.11+ standard library only. From the project root:

```bash
# Demo: ingests the sample corpus, compares keyword vs vector vs hybrid
# top results for a few sample queries, prints evaluation metrics.
python -m rag_hybrid_search.demo

# Tests (53 tests)
python -m unittest discover -s tests -v
```

## Example usage

```python
from rag_hybrid_search import Document, HybridSearchEngine

engine = HybridSearchEngine(chunk_size=40, overlap=10)
engine.add_documents([
    Document("fusion", "Reciprocal rank fusion merges keyword and vector rankings."),
    Document("baking", "Sourdough bread needs flour, water, salt and patience."),
])

for result in engine.hybrid_search("rank fusion", k=1):
    print(result.chunk_id, round(result.score, 4))
# fusion#0 0.0328
```

`keyword_search`, `vector_search`, and `hybrid_search` (with `fusion="rrf"` or `fusion="weighted"`, plus `keyword_weight`/`vector_weight`) all return ranked `SearchResult` objects with chunk id, document id, chunk text, and score.

## Demo output

Real output of `python -m rag_hybrid_search.demo` on the included sample data:

```text
Hybrid search demo (sample data)
Ingested 12 sample documents into 24 chunks.

Query: How does reciprocal rank fusion merge keyword and vector rankings?
  keyword (BM25):
    1. hybrid-fusion#0  score=13.5284
    2. evaluation-metrics#0  score=4.1604
    3. vector-embeddings#0  score=3.5485
  vector (hashing):
    1. hybrid-fusion#0  score=0.4666
    2. evaluation-metrics#0  score=0.1195
    3. git-branching#1  score=0.1010
  hybrid (RRF):
    1. hybrid-fusion#0  score=0.0328
    2. evaluation-metrics#0  score=0.0323
    3. git-branching#1  score=0.0315

Query: Why overlap chunks when splitting documents?
  keyword (BM25):
    1. chunking-strategies#0  score=4.5911
    2. chunking-strategies#1  score=2.4815
    3. bm25-keyword-search#0  score=2.0096
  vector (hashing):
    1. chunking-strategies#0  score=0.3571
    2. bm25-keyword-search#0  score=0.1826
    3. chunking-strategies#1  score=0.1213
  hybrid (RRF):
    1. chunking-strategies#0  score=0.0328
    2. bm25-keyword-search#0  score=0.0320
    3. chunking-strategies#1  score=0.0320

Query: exact error codes and product names keyword matching
  keyword (BM25):
    1. bm25-keyword-search#1  score=19.5460
    2. bm25-keyword-search#0  score=3.3254
    3. git-branching#1  score=2.0699
  vector (hashing):
    1. bm25-keyword-search#1  score=0.6236
    2. bm25-keyword-search#0  score=0.2070
    3. rag-overview#0  score=0.1404
  hybrid (RRF):
    1. bm25-keyword-search#1  score=0.0328
    2. bm25-keyword-search#0  score=0.0323
    3. git-branching#1  score=0.0315

Evaluation on the included 10-question labelled sample set:
  keyword  recall@5=0.933  MRR=1.000
  vector   recall@5=0.933  MRR=1.000
  hybrid   recall@5=0.933  MRR=1.000
Note: sample-set metrics only. Hashing embeddings are lexical, not semantic embeddings.
```

## Measured results (sample set only)

On the included **10-question labelled sample set** over the 12-document sample corpus, hybrid search measured **recall@5 = 0.933** and **MRR = 1.000** (keyword and vector each also measured recall@5 = 0.933, MRR = 1.000 on this tiny set). These numbers describe only that small hand-written sample set — they are a correctness check for the pipeline, not a benchmark, and say nothing about performance on real corpora.

## Tests

53 unit tests (`unittest`, no dependencies) cover chunking boundaries and overlap, tokenisation, hashing-embedding determinism and cosine similarity (including dimension mismatch), BM25 ranking/IDF/unknown terms, both fusion methods and their weights, end-to-end engine behaviour (empty corpus/query, duplicate documents, empty documents, `k` larger than the corpus, invalid configuration), and the recall@k/MRR evaluation maths. CI runs them on Python 3.11 and 3.12.

## Limitations

- **Hashing embeddings are not semantic embeddings.** They are a lexical bag-of-words representation: texts must share tokens to be similar, synonyms do not match, and hash collisions add noise. A real system would swap in a trained embedding model; the interface here (`embed(text) -> list[float]`) is where that would plug in.
- In-memory only, brute-force cosine search over all chunks — fine for learning and small corpora, not built for scale, persistence, or concurrent serving.
- English-oriented tokenisation and stopword list; no stemming, phrase queries, metadata filtering, or reranking.
- Chunking is word-window based; it does not respect sentence, paragraph, or document-structure boundaries.
- The sample corpus and questions are tiny and hand-labelled by the author, so the metrics above must not be read as retrieval quality claims.

## License

MIT — see [LICENSE](LICENSE).
