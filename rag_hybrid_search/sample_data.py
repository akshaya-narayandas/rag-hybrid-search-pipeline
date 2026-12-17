"""Included SAMPLE data: a small hand-written corpus and labelled questions.

Everything in this module is sample data written for demonstration and
testing. It is not a benchmark and metrics computed on it say nothing
about performance on real corpora.
"""

from __future__ import annotations

from .evaluate import LabelledQuestion
from .search import Document

SAMPLE_DOCUMENTS: list[Document] = [
    Document(
        doc_id="rag-overview",
        title="Retrieval-augmented generation overview (sample)",
        text=(
            "Retrieval augmented generation combines a retriever with a language "
            "model. Relevant passages are fetched from a document collection and "
            "placed into the prompt as grounding context, so the model can answer "
            "using facts from the collection instead of relying only on its "
            "training data. Good retrieval quality is usually the deciding factor "
            "in whether the final answer is accurate and citable."
        ),
    ),
    Document(
        doc_id="chunking-strategies",
        title="Chunking strategies (sample)",
        text=(
            "Chunking splits long documents into smaller passages before indexing. "
            "Chunk size trades precision against context: small chunks match "
            "queries sharply but may cut an idea in half, while large chunks keep "
            "context but dilute the match. Overlapping consecutive chunks helps "
            "because a sentence near a boundary still appears whole in at least "
            "one chunk."
        ),
    ),
    Document(
        doc_id="bm25-keyword-search",
        title="BM25 keyword search (sample)",
        text=(
            "BM25 is a keyword ranking function. It rewards documents that contain "
            "rare query terms, saturates the benefit of repeating a term many "
            "times, and normalises for document length so long documents do not "
            "win just by containing more words. Exact identifiers, error codes and "
            "product names are cases where keyword matching is hard to beat."
        ),
    ),
    Document(
        doc_id="vector-embeddings",
        title="Vector embeddings (sample)",
        text=(
            "Embedding models map text to dense vectors so that passages with "
            "similar meaning sit close together in vector space. Cosine similarity "
            "between a query vector and a passage vector estimates semantic "
            "relatedness even when the wording differs. Nearest neighbour indexes "
            "make searching millions of vectors fast enough for interactive use."
        ),
    ),
    Document(
        doc_id="hybrid-fusion",
        title="Hybrid search and rank fusion (sample)",
        text=(
            "Hybrid search runs keyword retrieval and vector retrieval side by "
            "side and merges the two rankings. Reciprocal rank fusion combines "
            "rankings using only positions, which avoids comparing raw scores "
            "from different systems. Weighted score fusion instead normalises "
            "each score list and blends them with configurable weights."
        ),
    ),
    Document(
        doc_id="evaluation-metrics",
        title="Retrieval evaluation metrics (sample)",
        text=(
            "Recall at k measures what fraction of the known relevant documents "
            "appear in the first k results. Mean reciprocal rank rewards putting "
            "the first relevant document as high as possible. Both metrics need a "
            "labelled question set where the relevant documents are known in "
            "advance, and both should be reported with the size of that set."
        ),
    ),
    Document(
        doc_id="postgres-indexes",
        title="Postgres indexes (sample)",
        text=(
            "A B-tree index in Postgres speeds up equality and range lookups on "
            "the indexed columns at the cost of slower writes and extra storage. "
            "Composite indexes help queries that filter on several columns "
            "together, and the column order matters. EXPLAIN ANALYZE shows "
            "whether the planner actually used an index for a given query."
        ),
    ),
    Document(
        doc_id="python-async",
        title="Python asyncio (sample)",
        text=(
            "Python asyncio runs many concurrent tasks on a single thread using "
            "an event loop. Coroutines yield control while waiting on network or "
            "disk IO, letting other tasks progress. Blocking calls inside a "
            "coroutine stall the whole loop, so CPU heavy work belongs in a "
            "separate process or thread pool."
        ),
    ),
    Document(
        doc_id="docker-containers",
        title="Docker containers (sample)",
        text=(
            "A Docker image packages an application with its dependencies into "
            "layers that can be cached and reused between builds. Containers run "
            "that image in an isolated process space with its own filesystem "
            "view. Small base images and multi stage builds keep final images "
            "lean and reduce the attack surface."
        ),
    ),
    Document(
        doc_id="http-caching",
        title="HTTP caching (sample)",
        text=(
            "HTTP caching stores responses so repeat requests can be served "
            "without contacting the origin server. Cache-Control headers declare "
            "how long a response stays fresh, and ETag validators let a client "
            "revalidate cheaply with a conditional request. Correct cache headers "
            "cut latency and origin load at the same time."
        ),
    ),
    Document(
        doc_id="git-branching",
        title="Git branching (sample)",
        text=(
            "Short lived feature branches keep work in progress separate from the "
            "main branch until it is reviewed and merged. Rebasing replays commits "
            "onto a newer base for a linear history, while merge commits preserve "
            "the exact branching structure. Either way, small frequent merges "
            "reduce painful conflicts."
        ),
    ),
    Document(
        doc_id="data-pipelines",
        title="Data pipelines (sample)",
        text=(
            "A data pipeline moves records through extraction, transformation and "
            "loading stages on a schedule or as a stream. Idempotent tasks make "
            "retries safe because running a stage twice produces the same result. "
            "Schema checks at each stage catch malformed records before they "
            "reach downstream tables and dashboards."
        ),
    ),
]

# SAMPLE labelled questions: each lists the sample document(s) considered
# relevant, decided when the sample corpus above was written.
SAMPLE_QUESTIONS: list[LabelledQuestion] = [
    LabelledQuestion(
        "How does retrieval augmented generation ground a language model?",
        frozenset({"rag-overview"}),
    ),
    LabelledQuestion(
        "Why overlap chunks when splitting documents for indexing?",
        frozenset({"chunking-strategies"}),
    ),
    LabelledQuestion(
        "How does BM25 handle rare query terms and document length?",
        frozenset({"bm25-keyword-search"}),
    ),
    LabelledQuestion(
        "What does cosine similarity between embedding vectors measure?",
        frozenset({"vector-embeddings"}),
    ),
    LabelledQuestion(
        "How does reciprocal rank fusion merge keyword and vector rankings?",
        frozenset({"hybrid-fusion"}),
    ),
    LabelledQuestion(
        "What do recall at k and mean reciprocal rank measure?",
        frozenset({"evaluation-metrics"}),
    ),
    LabelledQuestion(
        "When does a Postgres B-tree index help a query?",
        frozenset({"postgres-indexes"}),
    ),
    LabelledQuestion(
        "Why do blocking calls stall the asyncio event loop?",
        frozenset({"python-async"}),
    ),
    LabelledQuestion(
        "How do Cache-Control headers and ETag validators work?",
        frozenset({"http-caching"}),
    ),
    LabelledQuestion(
        "Which retrieval approaches can be combined for hybrid search?",
        frozenset({"hybrid-fusion", "bm25-keyword-search", "vector-embeddings"}),
    ),
]
