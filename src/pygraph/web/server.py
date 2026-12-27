"""FastAPI server for the PyGraph interactive web demo."""

from __future__ import annotations

import asyncio
import json
import re
import time
from collections.abc import AsyncGenerator
from dataclasses import replace as dc_replace
from pathlib import Path
from typing import Any

import httpx
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from pygraph.config import get_settings
from pygraph.generation.answerer import (
    _LLM_REFUSAL_PATTERNS,
    AnswerCategory,
    AnswerGenerator,
    evaluate_abstention_gate,
    sanitize_invalid_citations,
    strip_thinking_blocks,
    validate_citations,
)
from pygraph.generation.prompt import build_generation_prompt
from pygraph.indexing.embedder import EmbeddingService
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.indexing.vector_store import VectorStore
from pygraph.retrieval.b1_vector_rag import VectorRetriever
from pygraph.retrieval.b2_hybrid_rag import HybridRetriever
from pygraph.retrieval.b3_ego_graphrag import BasicGraphRetriever
from pygraph.retrieval.b4_hipporag_ppr import PPRGraphRetriever
from pygraph.retrieval.base import RetrievalResult
from pygraph.retrieval.p1_relation_aware import RelationAwareGraphRetriever
from pygraph.retrieval.query_intent import QueryIntentClassifier
from pygraph.web.graph_serializer import (
    generate_starter_questions,
    get_node_detail,
    list_repo_files,
    search_symbols,
    serialize_graph,
    serialize_query_subgraph,
)
from pygraph.web.repo_manager import RepoManager, parse_github_url, validate_repo_name

STATIC_DIR = Path(__file__).parent / "static"


class IndexRepoRequest(BaseModel):
    github_url: str = Field(..., min_length=10, description="Public GitHub repository URL")
    reset: bool = Field(default=False, description="Force fresh clone and re-indexing")
    repo_name: str | None = Field(default=None, description="Optional custom repo key")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=2, description="Natural-language code question")
    strategy: str = Field(
        default="P1",
        description="Retrieval strategy: P1, B1, B2, B3, B4",
    )
    top_k: int = Field(default=10, ge=1, le=20)
    retrieval_only: bool = Field(
        default=False,
        description="Skip LLM generation for instant retrieval & graph-trace inspection",
    )


async def _check_ollama_health() -> dict[str, Any]:
    cfg = get_settings()
    base = cfg.ollama.base_url.rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=2.5) as client:
            resp = await client.get(f"{base}/api/tags")
            if resp.status_code == 200:
                models = [m.get("name", "") for m in resp.json().get("models", [])]
                return {
                    "online": True,
                    "base_url": base,
                    "llm_model": cfg.llm.model,
                    "embedding_model": cfg.embedding.model,
                    "available_models": models,
                }
    except Exception:
        pass
    return {
        "online": False,
        "base_url": base,
        "llm_model": cfg.llm.model,
        "embedding_model": cfg.embedding.model,
        "available_models": [],
    }


_WEB_GROUNDING_ADDENDUM = (
    "\n\nSTRICT GROUNDING RULES:\n"
    "- Mention ONLY file paths, classes, functions, and callers explicitly shown in the Evidence above.\n"
    "- NEVER invent or guess unseen filenames, modules, or callers from prior memory.\n"
    "- When asked which internal modules or symbols a file imports, list ONLY repository-internal "
    "modules/symbols from Verified Static Graph Relations and Evidence; NEVER list Python "
    "standard-library or third-party packages (e.g., math, typing, enum, os, sys, torch, numpy) "
    "as internal modules.\n"
    "- Cite every factual statement with an exact [file_path:Lstart-Lend] tag."
)

_BARE_FILE_REF_RE = re.compile(
    r"(?<![\[/\w.-])([A-Za-z0-9_.\-/\\]+\.(?:py|ipynb))(?![\]\w])"
)


def _sanitize_unverified_file_mentions(
    text: str,
    repo_files: set[str],
    repo_basenames: set[str],
) -> str:
    """Flag hallucinated `.py`/`.ipynb` filenames mentioned outside brackets that do not exist in the repo."""
    if not text or not repo_files:
        return text

    def _replace(match: re.Match[str]) -> str:
        raw = match.group(1)
        norm = raw.replace("\\", "/").lstrip("./").lower()
        base = norm.rsplit("/", 1)[-1]
        if norm in repo_files or any(rf.endswith(f"/{norm}") for rf in repo_files):
            return raw
        if "/" not in norm and base in repo_basenames:
            return raw
        return "[unverified file removed]"

    return _BARE_FILE_REF_RE.sub(_replace, text)


_STRUCTURAL_WEB_INTENTS = frozenset(
    {
        "CALLS_OUT",
        "CALLED_BY",
        "INHERITS_FROM",
        "SUBCLASSES",
        "IMPORTS_OUT",
        "IMPORTED_BY",
        "CONTAINS",
        "CONTAINER_OF",
    }
)


def _prune_structural_evidence_for_web(res: RetrievalResult) -> RetrievalResult:
    """
    For structural intents in the web UI:
    1. Drop unrelated `vector_seed` padding chunks when graph traversal already found
       direct AST neighbors.
    2. For `IMPORTS_OUT` when resolved internal imports exist, filter external
       `UNRESOLVED` stdlib/third-party edges from `traversed_edges` so 3B local models
       do not recency-bias onto `math`/`typing`/`torch` caveats instead of internal modules.

    Never modifies core benchmark retrieval (`p1_relation_aware.py` / `prompt.py`).
    """
    plan = res.query_plan
    if plan is None or plan.intent.value not in _STRUCTURAL_WEB_INTENTS:
        return res

    updated = res

    if plan.intent.value == "IMPORTS_OUT" and updated.traversed_edges:
        resolved_edges = [
            e
            for e in updated.traversed_edges
            if str(e.get("resolution_status", "")).lower() in ("resolved", "ambiguous")
        ]
        if resolved_edges:
            updated = dc_replace(updated, traversed_edges=resolved_edges)

    has_graph_neighbor = any(ev.hop_distance >= 1 for ev in updated.evidence)
    if not has_graph_neighbor:
        return updated

    graph_ids = set(updated.traversed_nodes) | set(updated.seed_entities)
    pruned = [
        ev
        for ev in updated.evidence
        if ev.hop_distance >= 1
        or (
            ev.reached_via != "vector_seed"
            and (ev.reached_via == "symbol_seed" or ev.chunk.entity_id in graph_ids)
        )
    ]
    if not pruned:
        return updated
    return dc_replace(updated, evidence=pruned)


def _deduplicate_repeated_lines(text: str) -> str:
    """Remove duplicate prose/bullet lines caused by small-LLM repetition loops."""
    lines = text.splitlines()
    out: list[str] = []
    seen_prose: set[str] = set()
    in_code_block = False

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_block = not in_code_block
            out.append(line)
            continue
        if in_code_block or len(stripped) < 24:
            out.append(line)
            continue
        norm = " ".join(stripped.split()).lower()
        if norm in seen_prose:
            continue
        seen_prose.add(norm)
        out.append(line)

    return "\n".join(out).strip()


def _detect_repetition_loop(accumulated_text: str) -> bool:
    """Return True if the streaming LLM has started repeating prose lines."""
    seen: set[str] = set()
    dup_count = 0
    in_code = False
    # Inspect all completed lines (exclude the currently incomplete trailing line)
    lines = accumulated_text.splitlines()
    completed = lines if accumulated_text.endswith("\n") else lines[:-1]
    for line in completed:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code = not in_code
            continue
        if in_code or len(stripped) < 24:
            continue
        norm = " ".join(stripped.split()).lower()
        if norm in seen:
            dup_count += 1
            if dup_count >= 2:
                return True
        else:
            seen.add(norm)
    return False


def _serialize_retrieval_payload(res: RetrievalResult) -> dict[str, Any]:
    plan_dict: dict[str, Any] | None = None
    if res.query_plan is not None:
        p = res.query_plan
        plan_dict = {
            "intent": p.intent.value,
            "relation_types": list(p.relation_types),
            "directions": list(p.directions),
            "max_hops": p.max_hops,
            "target_symbol": p.target_symbol,
            "target_symbols": list(p.target_symbols),
            "confidence": round(p.confidence, 3),
        }

    evidence_list = []
    for ev in res.evidence:
        ch = ev.chunk
        evidence_list.append(
            {
                "chunk_id": ch.id,
                "entity_id": ch.entity_id,
                "symbol": ch.metadata.get("qualified_name") or ch.entity_id.split("::")[-1],
                "file_path": ch.file_path.replace("\\", "/"),
                "line_start": ch.line_start,
                "line_end": ch.line_end,
                "cell_index": ch.cell_index,
                "score": round(ev.score, 4),
                "vector_score": round(ev.vector_score, 4),
                "hop_distance": ev.hop_distance,
                "reached_via": ev.reached_via,
                "content": ch.content,
            }
        )

    return {
        "strategy": res.strategy,
        "query_plan": plan_dict,
        "nodes_visited": len(res.traversed_nodes),
        "edges_traversed": len(res.traversed_edges),
        "total_tokens": res.total_tokens,
        "fallback_reason": res.fallback_reason,
        "evidence": evidence_list,
    }


def create_app(
    *,
    repo_manager: RepoManager | None = None,
    embedder: EmbeddingService | None = None,
    answer_generator: AnswerGenerator | None = None,
) -> FastAPI:
    """Create and configure the PyGraph FastAPI application."""
    app = FastAPI(
        title="PyGraph Interactive Demo",
        description="Local Relation-Aware Code GraphRAG Visualizer & Q&A",
        version="0.1.0",
    )

    manager = repo_manager or RepoManager()
    # Serialize GPU calls on 4 GB VRAM hardware so embedding & LLM never collide
    gpu_lock = asyncio.Lock()

    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    async def index_page() -> FileResponse:
        index_html = STATIC_DIR / "index.html"
        if not index_html.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_html))

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        ollama = await _check_ollama_health()
        return {"status": "ok", "ollama": ollama}

    @app.get("/api/repos")
    async def list_repos() -> dict[str, Any]:
        repos = await asyncio.to_thread(manager.list_repos)
        return {"repos": [r.to_dict() for r in repos]}

    @app.delete("/api/repos/{repo_name}")
    async def delete_repo(
        repo_name: str,
        delete_source: bool = Query(default=True),
    ) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        async with gpu_lock:
            try:
                return await asyncio.to_thread(
                    manager.delete_repo, safe_name, delete_source=delete_source
                )
            except PermissionError as exc:
                raise HTTPException(status_code=403, detail=str(exc)) from exc
            except FileNotFoundError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.post("/api/repos/index")
    async def index_repo(req: IndexRepoRequest) -> dict[str, Any]:
        try:
            parse_github_url(req.github_url)
            job = manager.start_github_index_job(
                req.github_url,
                reset=req.reset,
                custom_name=req.repo_name,
            )
            return job.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.get("/api/jobs/{job_id}")
    async def get_job_status(job_id: str) -> dict[str, Any]:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return job.to_dict()

    @app.get("/api/jobs/{job_id}/stream")
    async def stream_job_events(job_id: str) -> StreamingResponse:
        job = manager.get_job(job_id)
        if job is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")

        async def _event_gen() -> AsyncGenerator[str]:
            idx = 0
            while True:
                while idx < len(job.events):
                    payload = job.events[idx]
                    idx += 1
                    yield f"data: {json.dumps(payload)}\n\n"
                    if payload.get("status") in ("done", "error"):
                        return
                if job.status in ("done", "error"):
                    return
                try:
                    await asyncio.wait_for(job._notify.wait(), timeout=15.0)
                except TimeoutError:
                    # Keep-alive heartbeat
                    yield ": keepalive\n\n"

        return StreamingResponse(
            _event_gen(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @app.get("/api/repos/{repo_name}/graph")
    async def get_repo_graph(
        repo_name: str,
        max_nodes: int = Query(default=220, ge=0, le=50000),
        entity_types: str | None = Query(default=None),
        relation_types: str | None = Query(default=None),
        focus_id: str | None = Query(default=None),
        hops: int = Query(default=1, ge=1, le=2),
    ) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        def _parse_filter_param(raw: str | None) -> set[str] | None:
            if raw is None:
                return None
            if raw.strip() in ("", "__none__"):
                return set()
            return {x.strip() for x in raw.split(",") if x.strip()}

        etypes = _parse_filter_param(entity_types)
        rtypes = _parse_filter_param(relation_types)
        return await asyncio.to_thread(
            serialize_graph,
            graph,
            max_nodes=max_nodes,
            entity_types=etypes,
            relation_types=rtypes,
            focus_node_id=focus_id,
            focus_hops=hops,
        )

    @app.get("/api/repos/{repo_name}/search")
    async def search_repo_symbols(
        repo_name: str,
        q: str = Query(default="", min_length=1),
        limit: int = Query(default=20, ge=1, le=50),
    ) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        hits = await asyncio.to_thread(search_symbols, graph, q, limit=limit)
        return {"results": hits}

    @app.get("/api/repos/{repo_name}/node/{entity_id:path}")
    async def get_repo_node(repo_name: str, entity_id: str) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        cfg = get_settings()

        def _fetch() -> dict[str, Any] | None:
            with MetadataStore(db_path=cfg.index.sqlite_path) as store:
                return get_node_detail(graph, store, safe_name, entity_id)

        detail = await asyncio.to_thread(_fetch)
        if detail is None:
            raise HTTPException(status_code=404, detail=f"Entity not found: {entity_id}")
        return detail

    @app.get("/api/repos/{repo_name}/suggestions")
    async def get_repo_suggestions(repo_name: str) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        items = await asyncio.to_thread(generate_starter_questions, graph, safe_name)
        return {"suggestions": items}

    @app.get("/api/repos/{repo_name}/files")
    async def get_repo_files(repo_name: str) -> dict[str, Any]:
        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        files = await asyncio.to_thread(list_repo_files, graph)
        return {"files": files, "total_files": len(files)}

    @app.post("/api/repos/{repo_name}/ask")
    async def ask_repo(repo_name: str, req: AskRequest) -> dict[str, Any]:
        strat = req.strategy.strip().upper()
        if strat not in ("P1", "B1", "B2", "B3", "B4"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported strategy {strat!r}. Choose one of: P1, B1, B2, B3, B4.",
            )

        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        cfg = get_settings()
        vec = VectorStore(
            repo_name=safe_name,
            path=cfg.index.chroma_path,
            embedding_model=cfg.embedding.model,
        )
        if vec.count() == 0:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Repository '{safe_name}' has a Knowledge Graph but 0 vector embeddings yet. "
                    "Wait for embedding to finish or run `pygraph index`."
                ),
            )

        eff_embedder = embedder or EmbeddingService()
        classifier = QueryIntentClassifier()
        plan = classifier.classify(req.question, graph=graph)

        async with gpu_lock:
            t0 = time.perf_counter()
            with MetadataStore(db_path=cfg.index.sqlite_path) as store:
                b1 = VectorRetriever(
                    repo_name=safe_name,
                    vec=vec,
                    store=store,
                    embedder=eff_embedder,
                )
                seeds = await b1.retrieve_seeds(req.question, top_k=req.top_k)

                if strat == "B1":
                    res = await b1.retrieve(
                        req.question, top_k=req.top_k, seed_chunks=seeds
                    )
                elif strat == "B2":
                    b2 = HybridRetriever(
                        repo_name=safe_name, store=store, vector_retriever=b1
                    )
                    res = await b2.retrieve(
                        req.question, seed_chunks=seeds, top_k=req.top_k
                    )
                elif strat == "B3":
                    b3 = BasicGraphRetriever(
                        repo_name=safe_name,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    res = await b3.retrieve(
                        req.question, seed_chunks=seeds, max_hops=1, top_k=req.top_k
                    )
                elif strat == "B4":
                    b4 = PPRGraphRetriever(
                        repo_name=safe_name,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    res = await b4.retrieve(
                        req.question, seed_chunks=seeds, top_k=req.top_k
                    )
                else:
                    p1 = RelationAwareGraphRetriever(
                        repo_name=safe_name,
                        graph=graph,
                        store=store,
                        vector_retriever=b1,
                    )
                    res = await p1.retrieve(
                        req.question,
                        seed_chunks=seeds,
                        plan=plan,
                        top_k=req.top_k,
                    )

            retrieval_ms = (time.perf_counter() - t0) * 1000.0
            generator = answer_generator or AnswerGenerator()

            # Check Abstention Gate BEFORE unloading embedder or calling the LLM!
            # Saves VRAM reload latency and prevents showing noisy irrelevant chunks/subgraph on OOD inputs.
            gate_cat, gate_reason = evaluate_abstention_gate(
                req.question,
                res,
                graph=graph,
                config=generator._config,
            )
            if gate_cat != AnswerCategory.ANSWERED:
                total_ms = (time.perf_counter() - t0) * 1000.0
                abstain_ret = _serialize_retrieval_payload(res)
                abstain_ret["evidence"] = []
                abstain_ret["nodes_visited"] = 0
                abstain_ret["edges_traversed"] = 0
                return {
                    "question": req.question,
                    "repo_name": safe_name,
                    "strategy": strat,
                    "category": gate_cat.value,
                    "answer": gate_reason,
                    "abstention_reason": gate_reason,
                    "citations": [],
                    "citation_validity_rate": None,
                    "citation_valid_count": 0,
                    "citation_total_count": 0,
                    "model": "",
                    "llm_skipped": True,
                    "retrieval_ms": round(retrieval_ms, 1),
                    "total_ms": round(total_ms, 1),
                    "retrieval": abstain_ret,
                    "query_subgraph": None,
                }

            subgraph = serialize_query_subgraph(graph, res)
            ret_payload = _serialize_retrieval_payload(res)

            if req.retrieval_only:
                return {
                    "question": req.question,
                    "repo_name": safe_name,
                    "strategy": strat,
                    "category": "RETRIEVAL_ONLY",
                    "answer": "",
                    "abstention_reason": "",
                    "citations": [],
                    "citation_validity_rate": None,
                    "citation_valid_count": 0,
                    "citation_total_count": 0,
                    "model": "",
                    "llm_skipped": True,
                    "retrieval_ms": round(retrieval_ms, 1),
                    "total_ms": round(retrieval_ms, 1),
                    "retrieval": ret_payload,
                    "query_subgraph": subgraph,
                }

            # Free 4 GB VRAM before loading LLM (only when gate approved generation!)
            await eff_embedder.unload()
            ans = await generator.generate(
                req.question, res, graph=graph, repo_name=safe_name
            )
            total_ms = (time.perf_counter() - t0) * 1000.0

            citations_out = [
                {
                    "raw_text": c.raw_text,
                    "file_path": c.file_path.replace("\\", "/"),
                    "start_line": c.start_line,
                    "end_line": c.end_line,
                    "cell_index": c.cell_index,
                    "valid": c.valid,
                    "reason": c.reason,
                    "matched_chunk_id": c.matched_chunk_id,
                }
                for c in ans.citations
            ]

            return {
                "question": req.question,
                "repo_name": safe_name,
                "strategy": strat,
                "category": ans.category.value,
                "answer": ans.answer,
                "abstention_reason": ans.abstention_reason,
                "citations": citations_out,
                "citation_validity_rate": (
                    round(ans.citation_report.validity_rate, 4)
                    if ans.citation_report.citations
                    else None
                ),
                "citation_valid_count": ans.citation_report.valid_count,
                "citation_total_count": len(ans.citation_report.citations),
                "model": ans.model,
                "retrieval_ms": round(retrieval_ms, 1),
                "total_ms": round(total_ms, 1),
                "retrieval": ret_payload,
                "query_subgraph": subgraph,
            }

    @app.post("/api/repos/{repo_name}/ask/stream")
    async def ask_repo_stream(repo_name: str, req: AskRequest) -> StreamingResponse:
        """Stream retrieval trace, Query Subgraph, real-time LLM tokens, and verified citations via SSE."""
        strat = req.strategy.strip().upper()
        if strat not in ("P1", "B1", "B2", "B3", "B4"):
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported strategy {strat!r}. Choose one of: P1, B1, B2, B3, B4.",
            )

        try:
            safe_name = validate_repo_name(repo_name)
            graph, _ = await asyncio.to_thread(manager.get_graph_and_chunks, safe_name)
        except (ValueError, FileNotFoundError) as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        cfg = get_settings()
        vec = VectorStore(
            repo_name=safe_name,
            path=cfg.index.chroma_path,
            embedding_model=cfg.embedding.model,
        )
        if vec.count() == 0:
            raise HTTPException(
                status_code=409,
                detail=(
                    f"Repository '{safe_name}' has a Knowledge Graph but 0 vector embeddings yet. "
                    "Wait for embedding to finish or run `pygraph index`."
                ),
            )

        eff_embedder = embedder or EmbeddingService()
        generator = answer_generator or AnswerGenerator()
        classifier = QueryIntentClassifier()
        plan = classifier.classify(req.question, graph=graph)

        def _sse(payload: dict[str, Any]) -> str:
            return f"data: {json.dumps(payload)}\n\n"

        async def _stream() -> AsyncGenerator[str]:
            try:
                yield _sse(
                    {
                        "event": "stage",
                        "stage": "retrieving",
                        "message": "Analyzing query intent & traversing Code Knowledge Graph…",
                    }
                )
                async with gpu_lock:
                    t0 = time.perf_counter()
                    with MetadataStore(db_path=cfg.index.sqlite_path) as store:
                        b1 = VectorRetriever(
                            repo_name=safe_name,
                            vec=vec,
                            store=store,
                            embedder=eff_embedder,
                        )
                        seeds = await b1.retrieve_seeds(req.question, top_k=req.top_k)

                        if strat == "B1":
                            res = await b1.retrieve(
                                req.question, top_k=req.top_k, seed_chunks=seeds
                            )
                        elif strat == "B2":
                            b2 = HybridRetriever(
                                repo_name=safe_name, store=store, vector_retriever=b1
                            )
                            res = await b2.retrieve(
                                req.question, seed_chunks=seeds, top_k=req.top_k
                            )
                        elif strat == "B3":
                            b3 = BasicGraphRetriever(
                                repo_name=safe_name,
                                graph=graph,
                                store=store,
                                vector_retriever=b1,
                            )
                            res = await b3.retrieve(
                                req.question,
                                seed_chunks=seeds,
                                max_hops=1,
                                top_k=req.top_k,
                            )
                        elif strat == "B4":
                            b4 = PPRGraphRetriever(
                                repo_name=safe_name,
                                graph=graph,
                                store=store,
                                vector_retriever=b1,
                            )
                            res = await b4.retrieve(
                                req.question, seed_chunks=seeds, top_k=req.top_k
                            )
                        else:
                            p1 = RelationAwareGraphRetriever(
                                repo_name=safe_name,
                                graph=graph,
                                store=store,
                                vector_retriever=b1,
                            )
                            res = await p1.retrieve(
                                req.question,
                                seed_chunks=seeds,
                                plan=plan,
                                top_k=req.top_k,
                            )

                    retrieval_ms = (time.perf_counter() - t0) * 1000.0

                    # Pre-generation Abstention Gate BEFORE unloading embedder or calling LLM
                    gate_cat, gate_reason = evaluate_abstention_gate(
                        req.question,
                        res,
                        graph=graph,
                        config=generator._config,
                    )
                    if gate_cat != AnswerCategory.ANSWERED:
                        total_ms = (time.perf_counter() - t0) * 1000.0
                        abstain_ret = _serialize_retrieval_payload(res)
                        abstain_ret["evidence"] = []
                        abstain_ret["nodes_visited"] = 0
                        abstain_ret["edges_traversed"] = 0
                        yield _sse(
                            {
                                "event": "done",
                                "question": req.question,
                                "repo_name": safe_name,
                                "strategy": strat,
                                "category": gate_cat.value,
                                "answer": gate_reason,
                                "abstention_reason": gate_reason,
                                "citations": [],
                                "citation_validity_rate": None,
                                "citation_valid_count": 0,
                                "citation_total_count": 0,
                                "model": "",
                                "llm_skipped": True,
                                "retrieval_ms": round(retrieval_ms, 1),
                                "total_ms": round(total_ms, 1),
                                "retrieval": abstain_ret,
                                "query_subgraph": None,
                            }
                        )
                        return

                    web_res = _prune_structural_evidence_for_web(res)
                    subgraph = serialize_query_subgraph(graph, web_res)
                    ret_payload = _serialize_retrieval_payload(web_res)

                    # Emit retrieval + subgraph immediately so the UI highlights the graph now!
                    yield _sse(
                        {
                            "event": "retrieval",
                            "question": req.question,
                            "repo_name": safe_name,
                            "strategy": strat,
                            "retrieval_ms": round(retrieval_ms, 1),
                            "retrieval": ret_payload,
                            "query_subgraph": subgraph,
                        }
                    )

                    if req.retrieval_only:
                        yield _sse(
                            {
                                "event": "done",
                                "question": req.question,
                                "repo_name": safe_name,
                                "strategy": strat,
                                "category": "RETRIEVAL_ONLY",
                                "answer": "",
                                "abstention_reason": "",
                                "citations": [],
                                "citation_validity_rate": None,
                                "citation_valid_count": 0,
                                "citation_total_count": 0,
                                "model": "",
                                "llm_skipped": True,
                                "retrieval_ms": round(retrieval_ms, 1),
                                "total_ms": round(retrieval_ms, 1),
                                "retrieval": ret_payload,
                                "query_subgraph": subgraph,
                            }
                        )
                        return

                    llm_model = getattr(generator._llm, "model", cfg.llm.model)
                    yield _sse(
                        {
                            "event": "stage",
                            "stage": "generating",
                            "message": f"Streaming grounded answer from {llm_model}…",
                        }
                    )

                    # Free 4 GB VRAM before loading LLM
                    await eff_embedder.unload()

                    system_prompt, user_prompt = build_generation_prompt(
                        req.question, web_res, repo_name=safe_name
                    )
                    web_system_prompt = system_prompt + _WEB_GROUNDING_ADDENDUM

                    raw_parts: list[str] = []
                    stream_fn = getattr(generator._llm, "stream_complete", None)
                    if callable(stream_fn):
                        async for delta in stream_fn(
                            user_prompt, system=web_system_prompt
                        ):
                            raw_parts.append(delta)
                            if "\n" in delta and _detect_repetition_loop(
                                "".join(raw_parts)
                            ):
                                break
                            yield _sse({"event": "token", "delta": delta})
                    else:
                        full = await generator._llm.complete(
                            user_prompt, system=web_system_prompt
                        )
                        raw_parts.append(full)
                        yield _sse({"event": "token", "delta": full})

                    raw_output = "".join(raw_parts)
                    cleaned_answer = _deduplicate_repeated_lines(
                        strip_thinking_blocks(raw_output)
                    )

                    report = validate_citations(
                        cleaned_answer, web_res.evidence, graph=graph
                    )
                    if generator._strip_invalid and report.invalid_count > 0:
                        cleaned_answer = sanitize_invalid_citations(
                            cleaned_answer, report
                        )

                    final_category = AnswerCategory.ANSWERED
                    abstention_reason = ""
                    # Only flip to INSUFFICIENT_EVIDENCE if the model refused WITHOUT providing
                    # any verified grounded citations (prevents polite closing disclaimers like
                    # "Insufficient evidence for any other callers" from hiding a valid answer).
                    if (
                        report.valid_count == 0
                        and generator._config.enable_llm_refusal_detection
                        and any(p.search(cleaned_answer) for p in _LLM_REFUSAL_PATTERNS)
                    ):
                        final_category = AnswerCategory.INSUFFICIENT_EVIDENCE
                        abstention_reason = (
                            "Model determined retrieved evidence is insufficient."
                        )

                    repo_files = {
                        ent.file_path.replace("\\", "/").lstrip("./").lower()
                        for ent in graph.entities.values()
                        if ent.file_path
                    }
                    repo_basenames = {fp.rsplit("/", 1)[-1] for fp in repo_files}
                    cleaned_answer = _sanitize_unverified_file_mentions(
                        cleaned_answer, repo_files, repo_basenames
                    )

                    total_ms = (time.perf_counter() - t0) * 1000.0
                    citations_out = [
                        {
                            "raw_text": c.raw_text,
                            "file_path": c.file_path.replace("\\", "/"),
                            "start_line": c.start_line,
                            "end_line": c.end_line,
                            "cell_index": c.cell_index,
                            "valid": c.valid,
                            "reason": c.reason,
                            "matched_chunk_id": c.matched_chunk_id,
                        }
                        for c in report.citations
                    ]

                    yield _sse(
                        {
                            "event": "done",
                            "question": req.question,
                            "repo_name": safe_name,
                            "strategy": strat,
                            "category": final_category.value,
                            "answer": cleaned_answer,
                            "abstention_reason": abstention_reason,
                            "citations": citations_out,
                            "citation_validity_rate": (
                                round(report.validity_rate, 4)
                                if report.citations
                                else None
                            ),
                            "citation_valid_count": report.valid_count,
                            "citation_total_count": len(report.citations),
                            "model": llm_model,
                            "retrieval_ms": round(retrieval_ms, 1),
                            "total_ms": round(total_ms, 1),
                            "retrieval": ret_payload,
                            "query_subgraph": subgraph,
                        }
                    )
            except asyncio.CancelledError:
                return
            except Exception as exc:
                yield _sse({"event": "error", "detail": str(exc)})

        return StreamingResponse(
            _stream(),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    return app
