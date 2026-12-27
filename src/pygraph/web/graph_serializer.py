"""Serialize KnowledgeGraph, query subgraphs, node details, and starter questions for Cytoscape.js."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Any

from pygraph.graph.schema import KnowledgeGraph
from pygraph.indexing.metadata_store import MetadataStore
from pygraph.models import Entity, EntityType, RelationType, ResolutionStatus
from pygraph.retrieval.base import RetrievalResult

# Nexus-inspired luminous jewel palette (crisp on midnight dark canvas & light mode)
ENTITY_STYLE_COLORS: dict[str, str] = {
    EntityType.MODULE.value: "#38BDF8",
    EntityType.CLASS.value: "#F472B6",
    EntityType.FUNCTION.value: "#22C55E",
    EntityType.METHOD.value: "#2DD4BF",
    EntityType.NOTEBOOK.value: "#FBBF24",
    EntityType.CELL.value: "#94A3B8",
    "import": "#64748B",
}

ENTITY_BASE_SIZES: dict[str, float] = {
    EntityType.MODULE.value: 14.0,
    EntityType.CLASS.value: 12.0,
    EntityType.FUNCTION.value: 9.0,
    EntityType.METHOD.value: 8.0,
    EntityType.NOTEBOOK.value: 13.0,
    EntityType.CELL.value: 7.0,
    "import": 4.2,
}

RELATION_STYLE_COLORS: dict[str, str] = {
    RelationType.CALLS.value: "#38BDF8",
    RelationType.INHERITS.value: "#F472B6",
    RelationType.IMPORTS.value: "#A855F7",
    RelationType.CONTAINS.value: "#475569",
}

# Architectural priority for overview truncation on large repositories
_TYPE_PRIORITY: dict[str, int] = {
    EntityType.MODULE.value: 0,
    EntityType.NOTEBOOK.value: 1,
    EntityType.CLASS.value: 2,
    EntityType.FUNCTION.value: 3,
    EntityType.METHOD.value: 4,
    EntityType.CELL.value: 5,
}


def _compute_file_ring_positions(
    entities_subset: list[Entity],
) -> dict[str, tuple[float, float]]:
    """Deterministic file-clustered concentric ring coordinates (matching `graph_html.py`)."""
    by_file: dict[str, list[Entity]] = defaultdict(list)
    for ent in entities_subset:
        by_file[ent.file_path].append(ent)

    sorted_files = sorted(by_file.keys())
    n_files = max(1, len(sorted_files))
    cols = max(1, math.ceil(math.sqrt(n_files)))
    cell_spacing = 520.0

    pos: dict[str, tuple[float, float]] = {}
    for idx, fp in enumerate(sorted_files):
        row = idx // cols
        col = idx % cols
        cx = (col - cols / 2.0) * cell_spacing
        cy = (row - (n_files / cols) / 2.0) * cell_spacing

        ents = by_file[fp]
        modules = [
            e for e in ents if e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)
        ]
        others = [
            e for e in ents if e.entity_type not in (EntityType.MODULE, EntityType.NOTEBOOK)
        ]

        for m in modules:
            pos[m.id] = (round(cx, 1), round(cy, 1))

        ring_cap = 10
        for i, ent in enumerate(others):
            ring = i // ring_cap
            slot = i % ring_cap
            count_in_ring = min(ring_cap, len(others) - ring * ring_cap)
            radius = 105.0 + ring * 78.0
            angle = (2.0 * math.pi * slot) / max(1, count_in_ring) + (ring * 0.35)
            pos[ent.id] = (
                round(cx + radius * math.cos(angle), 1),
                round(cy + radius * math.sin(angle), 1),
            )
    return pos


def _entity_node_dict(
    ent: Entity,
    *,
    degree: int,
    role: str = "normal",
    hop: int | None = None,
    score: float | None = None,
    pos: tuple[float, float] | None = None,
) -> dict[str, Any]:
    base_size = ENTITY_BASE_SIZES.get(ent.entity_type.value, 14.0)
    node_size = round(base_size + math.log1p(max(0, degree)) * 2.0, 1)
    data: dict[str, Any] = {
        "id": ent.id,
        "label": (
            ent.qualified_name
            if ent.entity_type == EntityType.METHOD and ent.qualified_name
            else ent.name
        ),
        "qualified_name": ent.qualified_name or ent.name,
        "entity_type": ent.entity_type.value,
        "file_path": ent.file_path,
        "line_start": ent.line_start,
        "line_end": ent.line_end,
        "cell_index": ent.cell_index,
        "degree": degree,
        "size": node_size,
        "role": role,
        "hop": hop,
        "score": round(score, 4) if score is not None else None,
        "color": ENTITY_STYLE_COLORS.get(ent.entity_type.value, "#64748B"),
    }
    if pos is not None:
        data["x"] = pos[0]
        data["y"] = pos[1]
    return {"data": data}


def _disambiguate_node_labels(nodes: list[dict[str, Any]]) -> None:
    """Append `<file>::` prefix whenever 2+ visible nodes share the same short label."""
    counts = Counter(str(n["data"].get("label", "")) for n in nodes)
    for n in nodes:
        d = n["data"]
        lbl = str(d.get("label", ""))
        if counts[lbl] > 1:
            fp = str(d.get("file_path", "")).replace("\\", "/")
            parts = [p for p in fp.split("/") if p]
            file_tag = "/".join(parts[-2:]) if len(parts) >= 2 and parts[-1] in ("run.py", "__init__.py", "main.py") else (parts[-1] if parts else "")
            if file_tag:
                d["label"] = f"{file_tag}::{lbl}"


def serialize_graph(
    graph: KnowledgeGraph,
    *,
    max_nodes: int = 220,
    entity_types: set[str] | None = None,
    relation_types: set[str] | None = None,
    focus_node_id: str | None = None,
    focus_hops: int = 1,
) -> dict[str, Any]:
    """Build a smooth Cytoscape.js graph payload (full overview or focused neighborhood)."""
    nx_g = graph.nx_graph
    entities = graph.entities

    allowed_etypes = (
        entity_types if entity_types is not None else {t.value for t in EntityType}
    )
    allowed_rtypes = (
        relation_types if relation_types is not None else {r.value for r in RelationType}
    )

    # Global stats across all internal resolved entities/edges
    etype_counts = Counter(e.entity_type.value for e in entities.values())
    rtype_counts: Counter[str] = Counter()
    for u, v, d in nx_g.edges(data=True):
        if u in entities and v in entities and d.get("resolution_status") == ResolutionStatus.RESOLVED.value:
            rtype_counts[str(d.get("relation_type", ""))] += 1

    # Decide which entity IDs to include
    if focus_node_id and focus_node_id in entities:
        # Local ego neighborhood around focus node
        selected_ids: set[str] = {focus_node_id}
        frontier = {focus_node_id}
        for _ in range(max(1, min(focus_hops, 2))):
            next_frontier: set[str] = set()
            for nid in frontier:
                for _, tgt, d in nx_g.out_edges(nid, data=True):
                    if (
                        tgt in entities
                        and d.get("resolution_status") == ResolutionStatus.RESOLVED.value
                        and str(d.get("relation_type", "")) in allowed_rtypes
                        and entities[tgt].entity_type.value in allowed_etypes
                    ):
                        next_frontier.add(tgt)
                for src, _, d in nx_g.in_edges(nid, data=True):
                    if (
                        src in entities
                        and d.get("resolution_status") == ResolutionStatus.RESOLVED.value
                        and str(d.get("relation_type", "")) in allowed_rtypes
                        and entities[src].entity_type.value in allowed_etypes
                    ):
                        next_frontier.add(src)
            selected_ids.update(next_frontier)
            frontier = next_frontier
            if max_nodes > 0 and len(selected_ids) >= max_nodes:
                break
        if max_nodes > 0 and len(selected_ids) > max_nodes:
            ranked = sorted(
                selected_ids,
                key=lambda eid: (
                    0 if eid == focus_node_id else 1,
                    -nx_g.degree(eid),
                    eid,
                ),
            )[:max_nodes]
            selected_ids = set(ranked)
        truncated = False
    else:
        # Exclude truly isolated 0-edge entities (e.g. empty `__init__.py` package markers)
        # from the Overview Graph so Barnes-Hut physics never flings empty dots off-screen.
        # Full file listings remain accessible in the File Explorer sidebar.
        candidates = [
            eid
            for eid, ent in entities.items()
            if ent.entity_type.value in allowed_etypes
            and (eid in nx_g and nx_g.degree(eid) > 0)
        ]
        truncated = max_nodes > 0 and len(candidates) > max_nodes
        if truncated:
            # Rank by resolved degree over the active relation types so the overview
            # graph is richly connected across Modules, Classes, and key Functions/Methods.
            active_deg: Counter[str] = Counter()
            for u, v, d in nx_g.edges(data=True):
                if (
                    u != v
                    and u in entities
                    and v in entities
                    and d.get("resolution_status") == ResolutionStatus.RESOLVED.value
                    and str(d.get("relation_type", "")) in allowed_rtypes
                    and entities[u].entity_type.value in allowed_etypes
                    and entities[v].entity_type.value in allowed_etypes
                ):
                    active_deg[u] += 1
                    active_deg[v] += 1

            candidates.sort(
                key=lambda eid: (
                    -active_deg.get(eid, 0),
                    _TYPE_PRIORITY.get(entities[eid].entity_type.value, 9),
                    -nx_g.degree(eid),
                    eid,
                )
            )
            candidates = candidates[:max_nodes]
        selected_ids = set(candidates)

    selected_entities = [entities[eid] for eid in sorted(selected_ids)]
    pre_pos = _compute_file_ring_positions(selected_entities)

    nodes = [
        _entity_node_dict(
            ent,
            degree=int(nx_g.degree(ent.id)) if ent.id in nx_g else 0,
            role="focus" if ent.id == focus_node_id else "normal",
            pos=pre_pos.get(ent.id),
        )
        for ent in selected_entities
    ]
    _disambiguate_node_labels(nodes)
    internal_shown_count = len(nodes)

    edges: list[dict[str, Any]] = []
    seen_edges: set[tuple[str, str, str]] = set()
    for u, v, d in nx_g.edges(data=True):
        if u not in selected_ids or v not in selected_ids or u == v:
            continue
        if d.get("resolution_status") != ResolutionStatus.RESOLVED.value:
            continue
        rtype = str(d.get("relation_type", ""))
        if rtype not in allowed_rtypes:
            continue
        ekey = (u, v, rtype)
        if ekey in seen_edges:
            continue
        seen_edges.add(ekey)
        edges.append(
            {
                "data": {
                    "id": f"e::{u}::{rtype}::{v}",
                    "source": u,
                    "target": v,
                    "relation_type": rtype,
                    "role": "normal",
                    "color": RELATION_STYLE_COLORS.get(rtype, "#94A3B8"),
                }
            }
        )

    # Nexus-style Outer Orbital Import Ring: place external/imported targets neatly
    # in concentric circular halos around the internal core galaxy (never cluttering center).
    import_ring_count = 0
    if RelationType.IMPORTS.value in allowed_rtypes and focus_node_id is None:
        ext_edges_raw: list[tuple[str, str, str]] = []
        ext_targets: dict[str, str] = {}
        for u in selected_ids:
            for _, v, d in nx_g.out_edges(u, data=True):
                if v not in entities and str(d.get("relation_type", "")) == RelationType.IMPORTS.value:
                    raw_t = str(d.get("raw_target", v))
                    ext_targets.setdefault(v, raw_t)
                    ext_edges_raw.append((u, v, raw_t))

        # Cap outer ring to keep rendering crisp while forming a full luminous halo
        max_ext = 480 if max_nodes <= 0 else 260
        ordered_ext = sorted(ext_targets.keys())[:max_ext]
        ext_set = set(ordered_ext)

        if ordered_ext:
            max_r = max(
                (math.hypot(x, y) for x, y in pre_pos.values()),
                default=360.0,
            )
            base_r = max(460.0, max_r + 220.0)
            n_ext = len(ordered_ext)
            for idx, ext_id in enumerate(ordered_ext):
                # 2 staggered concentric halo rings like Nexus Graph
                ring = idx % 2
                radius = base_r + ring * 58.0
                angle = (2.0 * math.pi * idx) / max(1, n_ext)
                raw_lbl = ext_targets[ext_id]
                short_lbl = raw_lbl if len(raw_lbl) <= 28 else raw_lbl.rsplit(".", 1)[-1]
                nodes.append(
                    {
                        "data": {
                            "id": ext_id,
                            "label": short_lbl,
                            "qualified_name": raw_lbl,
                            "entity_type": "import",
                            "file_path": "external import",
                            "line_start": 0,
                            "line_end": 0,
                            "cell_index": None,
                            "degree": 1,
                            "size": 4.2,
                            "role": "import_ring",
                            "is_external": True,
                            "hop": None,
                            "score": None,
                            "color": "#64748B",
                            "x": round(radius * math.cos(angle), 1),
                            "y": round(radius * math.sin(angle), 1),
                        }
                    }
                )
            import_ring_count = len(ordered_ext)

            seen_imp: set[tuple[str, str]] = set()
            for u, v, _raw_t in ext_edges_raw:
                if v not in ext_set or (u, v) in seen_imp:
                    continue
                seen_imp.add((u, v))
                edges.append(
                    {
                        "data": {
                            "id": f"imp::{u}::{v}",
                            "source": u,
                            "target": v,
                            "relation_type": RelationType.IMPORTS.value,
                            "role": "import_edge",
                            "color": "#A855F7",
                        }
                    }
                )

    total_files = len({e.file_path for e in entities.values() if e.file_path})
    return {
        "nodes": nodes,
        "edges": edges,
        "stats": {
            "total_files": total_files,
            "total_entities": len(entities),
            "total_edges": sum(rtype_counts.values()),
            "shown_nodes": internal_shown_count,
            "shown_import_nodes": import_ring_count,
            "shown_edges": len(edges),
            "truncated": truncated,
            "entity_counts": dict(etype_counts),
            "relation_counts": dict(rtype_counts),
        },
    }


def serialize_query_subgraph(
    graph: KnowledgeGraph,
    result: RetrievalResult,
) -> dict[str, Any]:
    """Serialize the exact Seeds + Traversed BFS Edges + Ranked Evidence nodes for live highlighting."""
    entities = graph.entities
    nx_g = graph.nx_graph

    seed_set = {eid for eid in result.seed_entities if eid in entities}
    ev_scores: dict[str, float] = {}
    for ev in result.evidence:
        if ev.entity_id in entities:
            ev_scores[ev.entity_id] = max(ev_scores.get(ev.entity_id, 0.0), ev.score)

    node_ids: set[str] = set(seed_set) | set(ev_scores.keys())
    for nid in result.traversed_nodes[:40]:
        if nid in entities:
            node_ids.add(nid)

    traversed_edge_keys: set[tuple[str, str, str]] = set()
    edges: list[dict[str, Any]] = []

    for e in result.traversed_edges:
        src = str(e.get("source_id") or e.get("source", ""))
        tgt = str(e.get("target_id") or e.get("target", ""))
        rtype = str(e.get("relation_type", "")).upper()
        if src in entities and tgt in entities and src != tgt:
            node_ids.add(src)
            node_ids.add(tgt)
            key = (src, tgt, rtype)
            if key not in traversed_edge_keys:
                traversed_edge_keys.add(key)
                edges.append(
                    {
                        "data": {
                            "id": f"q::{src}::{rtype}::{tgt}",
                            "source": src,
                            "target": tgt,
                            "relation_type": rtype,
                            "role": "traversed",
                            "color": RELATION_STYLE_COLORS.get(rtype, "#0B5582"),
                        }
                    }
                )

    # Also include connecting resolved edges among selected nodes for visual context
    for u, v, d in nx_g.edges(data=True):
        if u not in node_ids or v not in node_ids or u == v:
            continue
        if d.get("resolution_status") != ResolutionStatus.RESOLVED.value:
            continue
        rtype = str(d.get("relation_type", "")).upper()
        key = (u, v, rtype)
        if key in traversed_edge_keys:
            continue
        traversed_edge_keys.add(key)
        edges.append(
            {
                "data": {
                    "id": f"ctx::{u}::{rtype}::{v}",
                    "source": u,
                    "target": v,
                    "relation_type": rtype,
                    "role": "context",
                    "color": "#CBD5E1",
                }
            }
        )

    # Place seeds near center and hop>=1 nodes on concentric rings to guarantee zero overlap
    ring_groups: dict[int, list[str]] = defaultdict(list)
    for eid in sorted(node_ids):
        if eid in seed_set:
            ring_groups[0].append(eid)
        else:
            hop_val = result.hop_distances.get(eid, 1)
            ring_groups[max(1, min(2, hop_val))].append(eid)

    sub_pos: dict[str, tuple[float, float]] = {}
    for ring_idx, ring_ids in ring_groups.items():
        cnt = len(ring_ids)
        if ring_idx == 0 and cnt == 1:
            sub_pos[ring_ids[0]] = (0.0, 0.0)
        else:
            radius = 95.0 if ring_idx == 0 else (240.0 if ring_idx == 1 else 430.0)
            for idx, eid in enumerate(ring_ids):
                angle = (2.0 * math.pi * idx) / max(1, cnt) + ring_idx * 0.4
                sub_pos[eid] = (
                    round(radius * math.cos(angle), 1),
                    round(radius * math.sin(angle), 1),
                )

    nodes: list[dict[str, Any]] = []
    for eid in sorted(node_ids):
        if eid in seed_set and eid in ev_scores:
            role = "seed_evidence"
        elif eid in seed_set:
            role = "seed"
        elif eid in ev_scores:
            role = "evidence"
        else:
            role = "traversed"
        nodes.append(
            _entity_node_dict(
                entities[eid],
                degree=int(nx_g.degree(eid)) if eid in nx_g else 0,
                role=role,
                hop=result.hop_distances.get(eid),
                score=ev_scores.get(eid),
                pos=sub_pos.get(eid),
            )
        )
    _disambiguate_node_labels(nodes)

    return {
        "nodes": nodes,
        "edges": edges,
        "seed_ids": sorted(seed_set),
        "evidence_ids": sorted(ev_scores.keys()),
        "traversed_edge_count": len(result.traversed_edges),
    }


def search_symbols(graph: KnowledgeGraph, query: str, *, limit: int = 20) -> list[dict[str, Any]]:
    """Fast substring/prefix symbol lookup across entities in *graph*."""
    q = query.strip().lower()
    if not q:
        return []

    scored: list[tuple[int, int, Entity]] = []
    for ent in graph.entities.values():
        name_l = ent.name.lower()
        qname_l = (ent.qualified_name or "").lower()
        fp_l = ent.file_path.replace("\\", "/").lower()
        rank: int | None = None
        if name_l == q or qname_l == q:
            rank = 0
        elif name_l.startswith(q):
            rank = 1
        elif q in name_l:
            rank = 2
        elif q in qname_l:
            rank = 3
        elif q in fp_l:
            rank = 4
        if rank is not None:
            deg = int(graph.nx_graph.degree(ent.id)) if ent.id in graph.nx_graph else 0
            scored.append((rank, -deg, ent))

    scored.sort(key=lambda item: (item[0], item[1], item[2].id))
    return [
        {
            "id": ent.id,
            "name": ent.name,
            "qualified_name": ent.qualified_name or ent.name,
            "entity_type": ent.entity_type.value,
            "file_path": ent.file_path,
            "line_start": ent.line_start,
            "line_end": ent.line_end,
        }
        for _, _, ent in scored[:limit]
    ]


def get_node_detail(
    graph: KnowledgeGraph,
    store: MetadataStore,
    repo_name: str,
    entity_id: str,
) -> dict[str, Any] | None:
    """Return full entity metadata, source code, and resolved incoming/outgoing relations."""
    ent = graph.get_entity(entity_id)
    if ent is None:
        return None

    chunks = store.get_chunks_by_entity_ids(repo_name, [entity_id])
    source_code = ""
    if chunks:
        source_code = "\n\n".join(c.content for c in chunks)
    elif ent.source_code:
        source_code = ent.source_code

    nx_g = graph.nx_graph
    entities = graph.entities

    outgoing: list[dict[str, Any]] = []
    seen_out: set[tuple[str, str]] = set()
    for _, tgt, d in nx_g.out_edges(entity_id, data=True):
        if tgt in entities and d.get("resolution_status") == ResolutionStatus.RESOLVED.value:
            rt = str(d.get("relation_type", ""))
            if (rt, tgt) not in seen_out:
                seen_out.add((rt, tgt))
                te = entities[tgt]
                outgoing.append(
                    {
                        "id": te.id,
                        "name": te.qualified_name or te.name,
                        "entity_type": te.entity_type.value,
                        "relation_type": rt,
                        "file_path": te.file_path,
                    }
                )

    incoming: list[dict[str, Any]] = []
    seen_in: set[tuple[str, str]] = set()
    for src, _, d in nx_g.in_edges(entity_id, data=True):
        if src in entities and d.get("resolution_status") == ResolutionStatus.RESOLVED.value:
            rt = str(d.get("relation_type", ""))
            if (rt, src) not in seen_in:
                seen_in.add((rt, src))
                se = entities[src]
                incoming.append(
                    {
                        "id": se.id,
                        "name": se.qualified_name or se.name,
                        "entity_type": se.entity_type.value,
                        "relation_type": rt,
                        "file_path": se.file_path,
                    }
                )

    return {
        "id": ent.id,
        "name": ent.name,
        "qualified_name": ent.qualified_name or ent.name,
        "entity_type": ent.entity_type.value,
        "file_path": ent.file_path,
        "line_start": ent.line_start,
        "line_end": ent.line_end,
        "cell_index": ent.cell_index,
        "docstring": ent.docstring,
        "source_code": source_code,
        "outgoing": outgoing[:30],
        "incoming": incoming[:30],
    }


def generate_starter_questions(graph: KnowledgeGraph, repo_name: str) -> list[dict[str, str]]:
    """Auto-generate 5 grounded starter questions directly from *graph* for live demos."""
    nx_g = graph.nx_graph
    entities = graph.entities
    suggestions: list[dict[str, str]] = []

    def _resolved_degree(eid: str, rel: str, direction: str) -> int:
        if direction == "out":
            return sum(
                1
                for _, tgt, d in nx_g.out_edges(eid, data=True)
                if tgt in entities
                and tgt != eid
                and d.get("resolution_status") == ResolutionStatus.RESOLVED.value
                and d.get("relation_type") == rel
            )
        return sum(
            1
            for src, _, d in nx_g.in_edges(eid, data=True)
            if src in entities
            and src != eid
            and d.get("resolution_status") == ResolutionStatus.RESOLVED.value
            and d.get("relation_type") == rel
        )

    generic_names = {"main", "run", "forward", "setup", "init", "parse_args", "cli", "app"}

    def _is_unique_sym(ent: Entity) -> bool:
        sym = ent.qualified_name or ent.name
        return len(graph.get_entity_by_name(sym)) == 1

    def _format_sym_ref(ent: Entity) -> str:
        sym = ent.qualified_name or ent.name
        if _is_unique_sym(ent):
            return f"`{sym}`"
        fp = ent.file_path.replace("\\", "/")
        return f"`{sym}` in `{fp}`"

    # 1. CALLS_OUT: prefer unique, descriptive non-generic functions/methods calling 2..7 internals
    calls_out_cands = [
        (
            0 if (_is_unique_sym(ent) and ent.name.lower() not in generic_names) else 1,
            -deg,
            len(ent.qualified_name or ent.name),
            ent.id,
            ent,
        )
        for ent in entities.values()
        if ent.entity_type in (EntityType.FUNCTION, EntityType.METHOD)
        and not ent.name.startswith("_")
        and 2 <= (deg := _resolved_degree(ent.id, RelationType.CALLS.value, "out")) <= 7
    ]
    calls_out_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    if calls_out_cands:
        ent = calls_out_cands[0][4]
        suggestions.append(
            {
                "type": "CALLS_OUT",
                "question": f"Which internal functions or methods does {_format_sym_ref(ent)} call?",
            }
        )

    # 2. CALLED_BY: prefer unique, descriptive non-generic functions/methods called by 2..8 callers
    called_by_cands = [
        (
            0 if (_is_unique_sym(ent) and ent.name.lower() not in generic_names) else 1,
            -deg,
            len(ent.qualified_name or ent.name),
            ent.id,
            ent,
        )
        for ent in entities.values()
        if ent.entity_type in (EntityType.FUNCTION, EntityType.METHOD)
        and not ent.name.startswith("_")
        and 2 <= (deg := _resolved_degree(ent.id, RelationType.CALLS.value, "in")) <= 8
    ]
    called_by_cands.sort(key=lambda x: (x[0], x[1], x[2], x[3]))
    if called_by_cands:
        ent = called_by_cands[0][4]
        suggestions.append(
            {
                "type": "CALLED_BY",
                "question": f"Which functions or methods call {_format_sym_ref(ent)}?",
            }
        )

    # 3. INHERITS: a base class with >=1 internal subclass
    sub_cands = [
        (deg, ent)
        for ent in entities.values()
        if ent.entity_type == EntityType.CLASS
        and not ent.name.startswith("_")
        and (deg := _resolved_degree(ent.id, RelationType.INHERITS.value, "in")) >= 1
    ]
    sub_cands.sort(key=lambda x: (-x[0], len(x[1].name), x[1].id))
    if sub_cands:
        ent = sub_cands[0][1]
        suggestions.append(
            {
                "type": "INHERITS",
                "question": f"Which classes inherit from `{ent.name}`?",
            }
        )

    # 4. IMPORTS: a module importing 2..8 internal modules
    imp_cands = [
        (deg, ent)
        for ent in entities.values()
        if ent.entity_type == EntityType.MODULE
        and not ent.file_path.endswith("__init__.py")
        and 2 <= (deg := _resolved_degree(ent.id, RelationType.IMPORTS.value, "out")) <= 8
    ]
    imp_cands.sort(key=lambda x: (-x[0], len(x[1].file_path), x[1].id))
    if imp_cands:
        ent = imp_cands[0][1]
        fp = ent.file_path.replace("\\", "/")
        suggestions.append(
            {
                "type": "IMPORTS",
                "question": f"Which internal modules does `{fp}` import?",
            }
        )

    # 5. Unanswerable OOD question to showcase the Abstention Gate
    suggestions.append(
        {
            "type": "UNANSWERABLE",
            "question": f"How does `QuantumHyperRouter.warp_tensors` work in `{repo_name}`?",
        }
    )

    return suggestions[:5]


def list_repo_files(graph: KnowledgeGraph) -> list[dict[str, Any]]:
    """Return sorted file entries with entity counts and primary node IDs for the File Explorer."""
    by_file: dict[str, list[Entity]] = defaultdict(list)
    for ent in graph.entities.values():
        fp = ent.file_path.replace("\\", "/")
        by_file[fp].append(ent)

    nx_g = graph.nx_graph
    items: list[dict[str, Any]] = []
    for fp in sorted(by_file.keys()):
        ents = by_file[fp]
        mod = next(
            (e for e in ents if e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)),
            None,
        )
        if mod is not None:
            primary_id = mod.id
            primary_type = mod.entity_type.value
        else:
            best = max(ents, key=lambda e: int(nx_g.degree(e.id)) if e.id in nx_g else 0)
            primary_id = best.id
            primary_type = best.entity_type.value

        type_counts = Counter(e.entity_type.value for e in ents)
        items.append(
            {
                "file_path": fp,
                "name": fp.rsplit("/", 1)[-1],
                "is_notebook": fp.endswith(".ipynb"),
                "primary_id": primary_id,
                "primary_type": primary_type,
                "entity_count": len(ents),
                "classes": type_counts.get(EntityType.CLASS.value, 0),
                "functions": type_counts.get(EntityType.FUNCTION.value, 0)
                + type_counts.get(EntityType.METHOD.value, 0),
                "entity_ids": [e.id for e in ents],
            }
        )
    return items
