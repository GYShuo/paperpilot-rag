# Changelog

All notable changes to PaperPilot-RAG are documented in this file.

## [0.99] - 2026-12-11

### Added
- **RAG Trace Inspector (`AskResponse.trace`)**: Per-answer collapsible trace capsule displaying translated retrieval queries, embedding/reranker settings, context token budget vs actual LLM usage, stage timings (`index_ms`, `retrieval_ms`, `generation_ms`, `total_ms`), and candidate chunk rank shifts (`Dense` / `BM25` / `Rerank`) with click-to-highlight page links.
- **Draft-then-Verify Token Streaming**: Added incremental JSON answer extraction (`_IncrementalJsonAnswerExtractor`) and `stream=True` support in `LLMClient.generate_json()` emitting SSE `event: delta` frames on `POST /ask/stream`, seamlessly finalized into verified citation cards after quote/numeric grounding.
- **Split-Pane High-DPI PDF Viewer & 4-Stage Citation Highlighting**: Added `GET /papers/{id}/pages/{page}/image` (24-page thread-safe LRU cache + `ETag`/`304`) and `GET /papers/{id}/pages/{page}/locate` (`box` -> `exact` -> `words` -> `clause` progressive alignment), replacing embedded PDF iframes with a zoomable/paginated page canvas and dual-tone amber/cobalt highlights.
- **Smart PDF Metadata Extraction & Refresh**: Combined first-page typography analysis with PDF metadata quality checks to repair concatenated LaTeX titles, strip vertical arXiv watermarks and IEEE/ACM honorifics, extract authors/year/page count/abstract, and support instant `POST /papers/{id}/refresh-metadata` plus library sorting.
- **Runtime Profile & Reranker Hot-Switching**: Added whitelisted `.env*` discovery and isolated parsing (`GET`/`PUT /model/runtime`) with in-memory model profile switching, Cross-Encoder reranker toggling/preset selection, strict zero-key exposure, and mobile top-bar responsive polish.
- **Modern Retrieval & Modular Architecture**: Split backend routers (`src/paper_rag/api/routers/`) and zero-build native ES Modules/layered CSS (`src/paper_rag/web/{js,css}/`); added 512-token English embedding support (`BAAI/bge-base-en-v1.5`, `Snowflake/snowflake-arctic-embed-m-v1.5`), index model mismatch detection, and local Cross-Encoder reranking (`Hit@1 +6.11 pp`, `MRR@10 +4.76 pp`, `Hit@10 97.17%` on QASPER Test).
- **Packaging & Operations**: Added `GET /healthz`, `paper-rag --open` CLI flag, MIT `LICENSE`, `Dockerfile`, and `compose.yaml`.
