LLM & Agentic Systems Primitives

Zero-wrapper, first-principles implementations of production Large Language Model (LLM), speech, data-curation, and agentic infrastructure primitives written strictly in Python Standard Library and NumPy.
Every module isolates a critical algorithmic bottleneck in modern AI inference, pretraining data pipelines, or deterministic agent execution—mapping foundational data structures directly to low-latency system components with strict asymptotic guarantees.

Design Principles

• Zero High-Level Frameworks: No LangChain, LlamaIndex, or external caching wrappers. Pure stdlib (collections, heapq, bisect, asyncio, mmap) and numpy.
• Strict Complexity Guarantees: Every component enforces explicit time and auxiliary memory bounds documented in docstrings and verified via unit assertions.
• Production Hygiene: Strict static type annotations (typing), @dataclass contracts, lazy generator streaming (yield), and deterministic edge-case coverage.

Architecture & Complexity Matrix


Subsystem	Module	Core DSA Primitive	Time / Aux Space	Frontier Production Application	Status
Data Streams
	streams/stream_merger.py	Two Pointers & K-Way Min-Heap + Generators	O(N + M) / O(1)	Merging & deduplicating sorted token/document ID shards in hybrid retrieval & pretraining corpora	In Progress
Speech / Audio
	audio/ring_buffer_vad.py	Circular Ring Buffer & Hysteresis State Machine	O(1) per frame / O(W)	Streaming 20ms PCM audio buffering & real-time Energy Voice Activity Detection (VAD)	Planned
Context & KV Memory
	memory/token_budget_memory.py	Monotonic Sliding Window (deque)	O(1) amortized / O(N)	System-prompt-pinned sliding context eviction under strict token budgets	Planned
Context & KV Memory
	memory/rag_chunker.py	Sliding Window & Prefix Sums	O(N) / O(1) lazy	Overlapping token-window document chunking & streaming budget threshold guards	Planned
Context & KV Memory
	memory/kv_cache_lru.py	Doubly Linked List + HashMap (LRU)	O(1) get & evict / O(C)	Block-level KV-cache prefix reuse and eviction under GPU VRAM pressure	Planned
Tokenization & Grammar
	tokenization/grammar_validator.py	Monotonic / State Stack	O(1) per token / O(D)	Streaming JSON/schema bracket validation for constrained structured decoding	Planned
Tokenization & Grammar
	tokenization/indic_bpe.py	Byte Pair Frequency Map + Priority Queue	O(N log V) / O(V)	UTF-8 multi-byte Indic + English BPE training/encoding without grapheme splits	Planned
Tokenization & Grammar
	tokenization/trie_prefix_matcher.py	Prefix Tree (Trie)	O(L) lookup / O(Σ·L)	Multi-pattern stop-sequence detection & radix-style prefix cache matching	Planned
Inference Serving
	serving/async_micro_batcher.py	asyncio.Queue + Token-Bucket Window	O(1) enqueue / O(B)	Dynamic request micro-batching (max_batch / max_wait_ms) & concurrent rate limiting	Planned
Inference Serving
	serving/nucleus_sampler.py	Binary Search (bisect) & Quickselect/Heap	O(V log K) / O(K)	Temperature, Top-K, Top-P (Nucleus) logit sampling & Top-K MoE expert routing	Planned
Inference Serving
	serving/latency_tracker.py	Two Heaps (Max-Heap + Min-Heap)	O(log N) insert / O(N)	Real-time streaming p50 / p95 TTFT & ITL telemetry tracking	Planned
Inference Serving
	serving/beam_decoder.py	Pruned N-ary Search Tree	O(B · V log B) / O(B · T)	Fixed-width Beam Search sequence decoding with length-normalized log-probs	Planned
Agent Orchestration
	orchestration/agent_dag_engine.py	3-Color Directed DFS + Kahn's Topo Sort	O(V + E) / O(V)	Cycle-safe deterministic tool-execution DAG with parallel async wave dispatch	Planned
Evals & Data Curation
	evaluation/asr_wer_aligner.py	2D Dynamic Programming (Levenshtein)	O(N · M) / O(min(N,M))	Space-optimized token-level ASR Word Error Rate (WER) & insertion/deletion trace	Planned
Evals & Data Curation
	evaluation/minhash_dedup.py	Locality-Sensitive Hashing (MinHash)	O(N · K) / O(N · K)	Petabyte-scale near-duplicate corpus filtering & vectorized NumPy Top-K cosine index	Planned


Running Verification Suites

All modules run zero-dependency verification checks directly from the root directory:
bash
# Run an individual primitive's built-in assertions
PYTHONPATH=src python src/primitives/streams/stream_merger.py

# Or run the full test suite
PYTHONPATH=src pytest tests/ -v
Use code with caution.