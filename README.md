## ⚙️ LLM & Agentic Systems Primitives

First-Principles Infrastructure Engineering in Pure Python & NumPy
Zero-wrapper, from-scratch implementations of foundational Large Language Model (LLM), speech, data-curation, and agentic infrastructure primitives written strictly in Python Standard Library and NumPy.
Every module isolates a core algorithmic bottleneck modeled after modern AI inference engines, pretraining data pipelines, and deterministic agent harnesses—mapping classical data structures directly to low-latency system components with strict asymptotic guarantees.

## Design Principles

- **Zero High-Level Frameworks:** No LangChain, LlamaIndex, or external caching wrappers. Implementations use Python Standard Library (`collections`, `heapq`, `bisect`, `asyncio`, `mmap`, etc.) and NumPy.
- **Strict Complexity Guarantees:** Every component is designed around explicit time and auxiliary-memory bounds, documented in its implementation and evaluated through invariant tests and targeted performance benchmarks.
- **Production Hygiene:** Strict static type annotations (`typing`), `@dataclass` contracts where appropriate, lazy generator streaming (`yield`), and deterministic edge-case coverage.

## System Architecture

The repository is organized into seven independent infrastructure domains. Each domain isolates a specific algorithmic responsibility and exposes reusable primitives for larger AI systems.

```mermaid
flowchart TB
    A["Raw Inputs<br/>Text · Tokens · PCM Audio · Documents · Requests"]

    subgraph CORE["LLM & Agentic Systems Primitives"]
        direction TB

        subgraph DATA["1. Data Streams"]
            DS["K-Way Stream Merger<br/>Two Pointers · Min-Heap · Generators"]
        end

        subgraph AUDIO["2. Speech / Audio"]
            AU["Ring Buffer + VAD<br/>Circular Buffer · Hysteresis"]
        end

        subgraph MEMORY["3. Context & KV Memory"]
            M1["Token-Budget Memory<br/>Sliding Window"]
            M2["RAG Chunker<br/>Windowing · Prefix Sums"]
            M3["KV Cache<br/>Hash Map · Doubly Linked List"]
        end

        subgraph TOKEN["4. Tokenization & Grammar"]
            T1["Grammar Validator<br/>Stack-Based State Validation"]
            T2["Indic BPE<br/>Pair Heap · Linked Token List"]
            T3["Trie Prefix Matcher<br/>Prefix Tree"]
        end

        subgraph SERVING["5. Inference Serving"]
            S1["Async Micro-Batcher<br/>Queue · Batch Scheduling"]
            S2["Nucleus Sampler<br/>Top-K · Top-P"]
            S3["Latency Tracker<br/>Streaming Statistics"]
            S4["Beam Decoder<br/>Pruned Search"]
        end

        subgraph AGENT["6. Agent Orchestration"]
            AG["Agent DAG Engine<br/>Cycle Detection · Topological Scheduling"]
        end

        subgraph EVAL["7. Evals & Data Curation"]
            E1["ASR WER Aligner<br/>Dynamic Programming"]
            E2["MinHash Deduplication<br/>LSH · Similarity Estimation"]
        end
    end

    subgraph OUTPUT["System-Level Applications"]
        O1["Streaming & Retrieval Pipelines"]
        O2["Speech / Audio Processing"]
        O3["Context Management & KV Eviction"]
        O4["Tokenization & Constrained Decoding"]
        O5["LLM Inference & Serving"]
        O6["Deterministic Agent Execution"]
        O7["Evaluation & Dataset Quality"]
    end

    A --> DS
    A --> AU
    A --> M2
    A --> T2
    A --> S1
    A --> AG
    A --> E2

    DS --> O1
    AU --> O2
    M1 --> O3
    M2 --> O1
    M3 --> O3
    T1 --> O4
    T2 --> O4
    T3 --> O4
    S1 --> O5
    S2 --> O5
    S3 --> O5
    S4 --> O5
    AG --> O6
    E1 --> O7
    E2 --> O7

    O5 -. "Telemetry" .-> S3
    O2 -. "Recognition output" .-> E1
    O1 -. "Corpus preparation" .-> E2

    classDef input fill:#172554,stroke:#60a5fa,color:#fff
    classDef output fill:#14532d,stroke:#4ade80,color:#fff
    class A input
    class O1,O2,O3,O4,O5,O6,O7 output
```

The architecture illustrates representative production applications and data relationships. The primitives remain independently implementable, testable, and reusable; the diagram does not imply a single mandatory execution pipeline.

---

## Architecture & Complexity Matrix

| Subsystem | Module | Core DSA Primitive | Time / Auxiliary Space | Frontier Production Application |
|---|---|---|---|---|
| Data Streams | `streams/stream_merger.py` | Two Pointers, K-Way Min-Heap & Generators | O(N log K) / O(K) | Merging sorted token and document-ID shards in hybrid retrieval and pretraining corpora |
| Speech / Audio | `audio/ring_buffer_vad.py` | Circular Ring Buffer & Hysteresis State Machine | O(1) insertion; O(F) frame scan / O(W) | Streaming 20ms PCM audio buffering and real-time energy-based Voice Activity Detection (VAD) |
| Context & KV Memory | `memory/token_budget_memory.py` | Monotonic Sliding Window (`deque`) | O(1) amortized / O(B) | System-prompt-pinned sliding context eviction under strict token budgets |
| Context & KV Memory | `memory/rag_chunker.py` | Sliding Window & Prefix Sums | O(N) total / O(C) streaming buffer; O(N) for prefix-array variant | Overlapping token-window document chunking and streaming budget-threshold guards |
| Context & KV Memory | `memory/kv_cache_lru.py` | Doubly Linked List & Hash Map (LRU) | O(1) get and eviction / O(C) | Block-level KV-cache residency management and recency-based eviction under GPU VRAM pressure |
| Tokenization & Grammar | `tokenization/grammar_validator.py` | Stack-Based State Validation | O(1) amortized per token / O(D) | Streaming JSON and schema-bracket validation for constrained structured decoding |
| Tokenization & Grammar | `tokenization/indic_bpe.py` | Doubly Linked Token List & Pair Heap | O((N + V) log V) target / O(N + V) | UTF-8 multi-byte Indic and English BPE training and encoding without splitting encoded byte sequences |
| Tokenization & Grammar | `tokenization/trie_prefix_matcher.py` | Prefix Tree (Trie) | O(L) expected lookup / O(Q) | Multi-pattern stop-sequence detection and radix-style prefix matching |
| Inference Serving | `serving/async_micro_batcher.py` | `asyncio.Queue` & Token-Bucket Window | O(1) amortized enqueue / O(Q + B) | Dynamic request micro-batching (`max_batch` / `max_wait_ms`) and concurrent rate limiting |
| Inference Serving | `serving/nucleus_sampler.py` | Binary Search, Heap & Sorting | Top-K: O(V log K) / O(K); exact Top-P: O(V log V) / O(V) | Temperature scaling, Top-K and Top-P sampling, and Top-K expert selection |
| Inference Serving | `serving/latency_tracker.py` | Two Heaps & Quantile Estimation | O(log N) insertion for exact p50 / O(N) for heap-based median tracking | Streaming p50 and p95 time-to-first-token (TTFT) and inter-token latency (ITL) telemetry |
| Inference Serving | `serving/beam_decoder.py` | Pruned N-ary Search Tree | O(B · V log B) per decoding step / O(B · T + B) | Fixed-width Beam Search sequence decoding with length-normalized log probabilities |
| Agent Orchestration | `orchestration/agent_dag_engine.py` | 3-Color Directed DFS & Kahn's Topological Sort | O(V + E) / O(V) | Cycle-safe deterministic tool-execution DAG with parallel asynchronous wave dispatch |
| Evals & Data Curation | `evaluation/asr_wer_aligner.py` | 2D Dynamic Programming (Levenshtein) | O(N · M) time / O(min(N,M)) for score-only computation | Space-optimized token-level ASR Word Error Rate (WER); traceback requires additional reconstruction logic |
| Evals & Data Curation | `evaluation/minhash_dedup.py` | Locality-Sensitive Hashing (MinHash + LSH) | O(D · L · K) / O(D · K) for signatures | Large-scale pretraining-corpus near-duplicate candidate generation through approximate Jaccard similarity |

### Complexity Notation & Assumptions

- **N:** Total number of input elements or tokens.
- **M:** Length of a second sequence in alignment operations.
- **K:** Number of streams in k-way merging or hash functions in MinHash, depending on the module.
- **V:** Vocabulary size, merge-operation count, or candidate count, depending on the algorithm.
- **B:** Batch size or beam width, depending on the module.
- **T:** Generated sequence length.
- **D:** Number of documents or maximum stack depth, depending on the module.
- **L:** Sequence length, document shingle count, or lookup-key length, depending on the module.
- **F:** Number of samples in an audio frame.
- **W:** Ring-buffer capacity.
- **C:** Chunk/window capacity.
- **Q:** Number of trie nodes or queued requests, depending on the module.

The stated bounds describe the intended algorithmic implementations under their specified assumptions. For example, two-way stream merging is O(N + M) with O(1) auxiliary space, while k-way merging uses a heap of size K. Exact p95 estimation requires a quantile estimator in addition to the two-heap exact-median structure. Full edit-script reconstruction for WER also requires more than score-only dynamic programming.

---

## Target Package Layout

```text
llm-systems-primitives/
│
├── README.md                       # Master Architecture & Complexity Matrix
├── pyproject.toml                  # Zero-dependency standard-library/NumPy config
├── .gitignore                      # Standard Python gitignore (__pycache__, .venv)
│
├── src/
│   └── primitives/
│       ├── __init__.py
│       │
│       ├── streams/
│       │   └── stream_merger.py    # Build 1A: Two-Pointer & K-Way Lazy Stream Merger
│       │
│       ├── audio/
│       │   └── ring_buffer_vad.py  # Build 1B: Circular Ring Buffer & Energy VAD
│       │
│       ├── memory/
│       │   ├── token_budget_memory.py  # Build 2A: O(1) Deque Sliding-Window Chat Evictor
│       │   ├── rag_chunker.py          # Build 2B: Overlapping Token Window & Cost Tracker
│       │   └── kv_cache_lru.py         # Build 3A: O(1) Doubly-Linked List + HashMap Prefix Cache
│       │
│       ├── tokenization/
│       │   ├── indic_bpe.py            # Build 4A: Byte-Level Indic BPE & UTF-8 Boundary Guard
│       │   ├── trie_prefix_matcher.py  # Build 4B: Trie Stop-Sequence & Prefix Cache Matcher
│       │   └── grammar_validator.py    # Build 3B: Stack-Based Streaming JSON Grammar Validator
│       │
│       ├── serving/
│       │   ├── async_micro_batcher.py # Build 5A: asyncio Dynamic Batcher & Token-Bucket Limiter
│       │   ├── nucleus_sampler.py     # Build 5B & 6A: Top-K / Top-P Bisect & MoE Top-8 Router
│       │   ├── latency_tracker.py     # Build 6B: Two-Heap Real-Time p50/p95 TTFT Tracker
│       │   └── beam_decoder.py        # Build 7A: Beam-Search Sequence Tree Pruner
│       │
│       ├── orchestration/
│       │   └── agent_dag_engine.py   # Build 7B: 3-Color DFS Cycle Guard & Async Topo Runner
│       │
│       └── evaluation/
│           ├── asr_wer_aligner.py   # Build 8A: 2D Levenshtein DP Word-Error-Rate Aligner
│           └── minhash_dedup.py     # Build 8B: Pure-NumPy Top-K Cosine & MinHash Deduplicator
│
└── tests/
    └── test_stream_merger.py        # Clean assert / pytest suites per module
```

The target package structure defines the intended architecture; individual primitives, verification suites, and benchmarks are implemented incrementally.

## Verification Standards & Execution

- **Invariant Enforcement:** Boundary conditions—including empty streams, UTF-8 multi-byte boundaries, cyclic graphs, duplicate tokens, and zero-budget eviction—are validated through explicit assertions and deterministic unit tests.
- **Memory & Latency Discipline:** Streaming components enforce lazy iteration (`yield`) or bounded ring/LRU buffers to prevent unbounded heap growth.
- **Complexity Validation:** Algorithmic bounds are documented alongside implementation assumptions. Targeted benchmarks help evaluate scaling behavior as input sizes increase.

### Run an Individual Primitive

```bash
PYTHONPATH=src python src/primitives/streams/stream_merger.py
```

### Run the Full Verification Suite

```bash
PYTHONPATH=src python -m pytest tests/ -v
```

---

## Author

**Rohidas Vishnu Vardhan** — [@Vishnu18ro](https://github.com/Vishnu18ro)

AI Systems & Foundation Model Architecture — Sole author & architect of **AHJIN (Personal Agentic AI Operating Layer)**.
