# ZuhraDB

**Deterministic, Zero-Dependency Retrieval Engine in Rust.**

ZuhraDB is a self-contained, in-memory structural and semantic retrieval engine built on a **Dual-Space Phase & Symbolic** architecture. It eliminates neural embedding models, floating-point (`float32`) vectors, and GPU requirements—delivering real-time indexing (~30,000 docs/sec on commodity CPUs), sub-20ms query latency, and a ~350-byte per-document memory footprint.

---

## Why ZuhraDB?

Traditional retrieval pipelines force a painful trade-off:

- **Lexical Search (BM25 / SQL `LIKE`):** Fast and exact, but brittle against typos, OCR artifacts (e.g., `"Lzin"` vs `"Izin"`), Indonesian/morphological affixes, and word-order variations.
- **Neural Vector Databases (Qdrant, LanceDB, Milvus + ONNX/PyTorch):** Good at broad semantic synonyms, but painfully slow to ingest on CPUs, memory-heavy (HNSW graphs + `float32` vectors), and prone to **entity over-smoothing** (confusing specific legal clauses or SKUs like `Pasal 24A` vs `Pasal 191A`).

**ZuhraDB bridges both worlds in a single self-contained Rust binary:**

1. **Zero Neural Bottleneck:** No ONNX runtime, PyTorch, or external embedding API required. Raw text goes straight into the engine.
2. **Real-Time Single-Pass Indexing:** Documents are projected into deterministic phase signatures on `upsert`—no offline K-Means clustering or HNSW graph rebuilds.
3. **Entity & Code Precision:** Preserves exact numbers, article IDs, and technical codes without sacrificing typo tolerance.
4. **Crash-Safe Persistence:** Backed by a `CRC32`-checksummed Write-Ahead Log (WAL) with atomic compaction.

---

## Architecture Overview

Instead of dense `float32` vectors, ZuhraDB maps incoming text into two complementary discrete spaces:

```text
Raw Text / Metadata
       │
       ├──► [1] 1,024-bit Phase Bitmask (16 × u64)
       │        • Captures structural & sub-character morphology
       │        • Evaluated via CPU hardware instructions (XOR + POPCNT)
       │        • Handles typos, OCR errors, and phrasing variations
       │
       └──► [2] 65,536-Channel Sparse Phase-Lattice
                • Orthogonal high-resolution discrete channel space
                • Enforces positional proximity interference (token order)
                • Locks exact entities (e.g., "Pasal 24A", error codes, SKUs)
```
