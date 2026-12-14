"""
Visualize the KnowledgeGraph as an interactive HTML file using pyvis.

Usage:
    uv run python scripts/visualize_graph.py [repo_name] [--no-physics] [--include-external]

Examples:
    uv run python scripts/visualize_graph.py minGPT
    uv run python scripts/visualize_graph.py litgpt
    uv run python scripts/visualize_graph.py litgpt --no-physics
    uv run python scripts/visualize_graph.py dinov2 --no-physics

Outputs:
    visualize/graph_{repo_name}.html
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT / "src"))

from pygraph.graph.builder import GraphBuilder  # noqa: E402
from pygraph.models import EntityType, RelationType, ResolutionStatus  # noqa: E402

# Node colors by entity type
ENTITY_COLORS = {
    EntityType.MODULE.value: "#4A90D9",
    EntityType.CLASS.value: "#E67E22",
    EntityType.FUNCTION.value: "#2ECC71",
    EntityType.METHOD.value: "#1ABC9C",
    EntityType.VARIABLE.value: "#9B59B6",
    EntityType.NOTEBOOK.value: "#F1C40F",
    EntityType.CELL.value: "#BDC3C7",
}

# Node base sizes
ENTITY_SIZES = {
    EntityType.MODULE.value: 34,
    EntityType.CLASS.value: 26,
    EntityType.FUNCTION.value: 18,
    EntityType.METHOD.value: 15,
    EntityType.VARIABLE.value: 10,
    EntityType.NOTEBOOK.value: 28,
    EntityType.CELL.value: 12,
}

# Edge colors
RELATION_COLORS = {
    RelationType.CONTAINS.value: "#484f58",
    RelationType.INHERITS.value: "#E74C3C",
    RelationType.CALLS.value: "#3498DB",
    RelationType.IMPORTS.value: "#F39C12",
}


def _color(hex_bg: str) -> dict:
    """Return pyvis color dict."""
    return {
        "background": hex_bg,
        "border": hex_bg,
        "highlight": {"background": hex_bg, "border": "#ffffff"},
        "hover": {"background": hex_bg, "border": "#ffffff"},
    }


def load_or_build_graph(repo_name: str):
    cache_file = _ROOT / "data" / "cache" / f"graph_{repo_name}.pkl"
    if cache_file.exists():
        print(f"Loading cached graph from {cache_file}...")
        with open(cache_file, "rb") as fh:
            graph, chunks = pickle.load(fh)
        print(f"  Entities : {len(graph.entities)}")
        print(f"  Edges    : {graph.nx_graph.number_of_edges()}")
        print(f"  Chunks   : {len(chunks)}")
        return graph, chunks

    repo_path = _ROOT / "repos" / repo_name
    print(f"Building KnowledgeGraph from {repo_path}...")
    builder = GraphBuilder(repo_name=repo_name)
    graph, chunks = builder.build(repo_path)
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "wb") as fh:
        pickle.dump((graph, chunks), fh)
    return graph, chunks


def _compute_clustered_layout(graph) -> dict[str, tuple[float, float]]:
    """
    Fast, deterministic, zero-dependency 2D layout for large code graphs.

    Groups entities by `file_path` (sorted by directory/package) and places each
    file cluster on a well-spaced grid, with module at center and classes/functions/
    methods arranged in concentric rings around it.
    """
    from collections import defaultdict

    by_file: dict[str, list] = defaultdict(list)
    for entity in graph.entities.values():
        by_file[entity.file_path].append(entity)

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
            e
            for e in ents
            if e.entity_type in (EntityType.MODULE, EntityType.NOTEBOOK)
        ]
        others = [
            e
            for e in ents
            if e.entity_type not in (EntityType.MODULE, EntityType.NOTEBOOK)
        ]

        for m in modules:
            pos[m.id] = (cx, cy)

        # Place classes/functions/methods in neat concentric rings around the module center
        ring_cap = 10
        for i, ent in enumerate(others):
            ring = i // ring_cap
            slot = i % ring_cap
            count_in_ring = min(ring_cap, len(others) - ring * ring_cap)
            radius = 95.0 + ring * 68.0
            angle = (2.0 * math.pi * slot) / max(1, count_in_ring) + (ring * 0.35)
            pos[ent.id] = (cx + radius * math.cos(angle), cy + radius * math.sin(angle))

    return pos


def visualize_html(
    graph,
    repo_name: str,
    *,
    physics: bool = True,
    include_external: bool = True,
) -> None:
    try:
        from pyvis.network import Network
    except ImportError:
        print("[!] pyvis not installed — run: uv add pyvis")
        return

    entity_ids = set(graph.entities.keys())
    is_large = len(entity_ids) > 300

    degree = dict(graph.nx_graph.degree())

    net = Network(
        height="100vh",
        width="100%",
        bgcolor="#f6f8fa",
        directed=True,
        notebook=False,
    )

    precomputed_pos: dict[str, tuple[float, float]] = {}
    if not physics:
        print(
            f"  Static layout (--no-physics) for {len(entity_ids)} entities — "
            "computing clustered module layout..."
        )
        precomputed_pos = _compute_clustered_layout(graph)
        net.set_options(
            json.dumps(
                {
                    "physics": {"enabled": False},
                    "edges": {
                        "smooth": False,
                        "arrows": {"to": {"enabled": True, "scaleFactor": 0.5}},
                    },
                    "interaction": {
                        "hover": True,
                        "hideEdgesOnDrag": True,
                        "hideEdgesOnZoom": True,
                    },
                }
            )
        )
    elif is_large:
        # Keep physics simulation enabled, but seed initial coordinates and tune
        # Barnes-Hut stabilization + straight edges so large graphs converge cleanly.
        print(
            f"  Large graph ({len(entity_ids)} entities) — physics enabled "
            "(seeded layout, 200 stabilization iterations; pass --no-physics for instant static view)"
        )
        precomputed_pos = _compute_clustered_layout(graph)
        net.set_options(
            json.dumps(
                {
                    "physics": {
                        "enabled": True,
                        "solver": "barnesHut",
                        "barnesHut": {
                            "gravitationalConstant": -80000,
                            "centralGravity": 0.001,
                            "springLength": 350,
                            "springConstant": 0.0015,
                            "damping": 0.4,
                            "avoidOverlap": 1.0,
                        },
                        "maxVelocity": 50,
                        "minVelocity": 0.75,
                        "stabilization": {
                            "enabled": True,
                            "iterations": 200,
                            "updateInterval": 25,
                            "fit": True,
                        },
                        "adaptiveTimestep": True,
                    },
                    "edges": {
                        "smooth": False,
                        "arrows": {"to": {"enabled": True, "scaleFactor": 0.5}},
                    },
                    "interaction": {
                        "hover": True,
                        "hideEdgesOnDrag": True,
                        "hideEdgesOnZoom": True,
                    },
                }
            )
        )
    else:
        net.set_options(
            json.dumps(
                {
                    "physics": {
                        "enabled": True,
                        "solver": "barnesHut",
                        "barnesHut": {
                            "gravitationalConstant": -12000,
                            "centralGravity": 0.03,
                            "springLength": 200,
                            "springConstant": 0.015,
                            "damping": 0.25,
                            "avoidOverlap": 0.6,
                        },
                        "minVelocity": 0.75,
                        "stabilization": {
                            "enabled": True,
                            "iterations": 200,
                            "updateInterval": 25,
                            "fit": True,
                        },
                        "adaptiveTimestep": True,
                    },
                    "edges": {
                        "smooth": False,
                        "arrows": {"to": {"enabled": True, "scaleFactor": 0.5}},
                    },
                    "interaction": {
                        "hover": True,
                        "hideEdgesOnDrag": True,
                        "hideEdgesOnZoom": True,
                    },
                }
            )
        )

    # Metadata dictionary passed to client-side JS inspector
    node_meta_js: dict[str, dict] = {}

    # ── Entity nodes ──────────────────────────────────────────────────────────
    for eid, entity in graph.entities.items():
        etype = entity.entity_type.value
        bg = ENTITY_COLORS.get(etype, "#aaaaaa")
        base = ENTITY_SIZES.get(etype, 12)
        deg = degree.get(eid, 1)
        size = base + math.log1p(deg) * 2

        display_label = (
            entity.qualified_name
            if etype == EntityType.METHOD.value and entity.qualified_name
            else entity.name
        )
        cell_str = f" (cell {entity.cell_index})" if entity.cell_index is not None else ""
        loc_str = f"{entity.file_path}{cell_str}:L{entity.line_start}–{entity.line_end}"

        doc = (
            entity.docstring[:160].replace("<", "&lt;").replace(">", "&gt;")
            if entity.docstring
            else "(no docstring)"
        )
        tip = (
            f"<b>{display_label}</b><br>"
            f"ID: {eid}<br>"
            f"Type: {etype}<br>"
            f"Location: {loc_str}<br>"
            f"<br>{doc}"
        )

        node_meta_js[eid] = {
            "id": eid,
            "label": display_label,
            "name": entity.name,
            "qualified_name": entity.qualified_name or entity.name,
            "type": etype,
            "location": loc_str,
            "is_external": False,
        }

        node_kwargs: dict = {
            "label": display_label,
            "title": tip,
            "color": _color(bg),
            "size": size,
            "font": {"size": 12, "color": "#1f2328", "face": "Arial"},
        }
        if eid in precomputed_pos:
            node_kwargs["x"], node_kwargs["y"] = precomputed_pos[eid]
            if not physics:
                node_kwargs["physics"] = False

        net.add_node(eid, **node_kwargs)

    # ── Edges + external stub nodes ───────────────────────────────────────────
    added_external: set[str] = set()
    resolved_count = 0
    unresolved_count = 0
    edge_records_js: list[dict] = []

    # Place external stubs on a neat outer ring with physics disabled so super-hubs
    # (torch, nn.Module, len, print, super) never collapse the internal repo layout
    # into a single ball (even while external nodes are hidden).
    static_external = True
    ext_ring_radius = 950.0
    if precomputed_pos:
        max_r = max(math.hypot(x, y) for x, y in precomputed_pos.values())
        ext_ring_radius = max_r + 650.0
    ext_targets_ordered: list[str] = []
    if static_external and include_external:
        seen_ext: set[str] = set()
        for u, v, _key, _data in graph.nx_graph.edges(keys=True, data=True):
            if u in entity_ids and v not in entity_ids and v not in seen_ext:
                seen_ext.add(v)
                ext_targets_ordered.append(v)
    ext_pos_map: dict[str, tuple[float, float]] = {}
    if ext_targets_ordered:
        n_ext = len(ext_targets_ordered)
        for i, ext_id in enumerate(ext_targets_ordered):
            ring = i // 180
            slot = i % 180
            count_in_ring = min(180, n_ext - ring * 180)
            r = ext_ring_radius + ring * 260.0
            angle = (2.0 * math.pi * slot) / max(1, count_in_ring) + (ring * 0.15)
            ext_pos_map[ext_id] = (r * math.cos(angle), r * math.sin(angle))

    for idx, (u, v, _key, data) in enumerate(graph.nx_graph.edges(keys=True, data=True)):
        rtype = data.get("relation_type", "unknown")
        rstatus = data.get("resolution_status", ResolutionStatus.UNRESOLVED.value)
        raw_target = data.get("raw_target", v)
        lineno = data.get("lineno", "")
        if u not in entity_ids:
            continue

        is_external = v not in entity_ids
        if is_external and not include_external:
            continue
        if is_external:
            unresolved_count += 1
        else:
            resolved_count += 1

        ecolor = RELATION_COLORS.get(rtype, "#555555")
        width = 2.2 if (not is_external and rtype != RelationType.CONTAINS.value) else 1.0
        dashes = rtype == RelationType.CONTAINS.value or is_external

        if is_external and v not in added_external:
            ext_label = str(raw_target) if len(str(raw_target)) <= 28 else str(v)
            node_meta_js[v] = {
                "id": v,
                "label": ext_label,
                "name": str(v),
                "qualified_name": str(raw_target),
                "type": "external/unresolved",
                "location": f"Unresolved target ({rstatus})",
                "is_external": True,
            }
            ext_node_kwargs: dict = {
                "label": ext_label,
                "color": _color("#2C3E50"),
                "size": 7,
                "title": f"External / Unresolved: {raw_target} ({rstatus})",
                "shape": "square",
                "hidden": True,  # Hidden by default to keep internal repo graph clean!
                "font": {"size": 9, "color": "#57606a", "face": "Arial"},
            }
            if v in ext_pos_map:
                ext_node_kwargs["x"], ext_node_kwargs["y"] = ext_pos_map[v]
                ext_node_kwargs["physics"] = False
            net.add_node(v, **ext_node_kwargs)
            added_external.add(v)

        edge_id = f"e_{idx}"
        line_info = f" (line {lineno})" if lineno else ""
        edge_title = f"{rtype.upper()} [{rstatus}]{line_info}: {raw_target}"
        edge_kwargs: dict = {
            "id": edge_id,
            "title": edge_title,
            "color": ecolor,
            "arrows": "to",
            "width": width,
            "dashes": dashes,
            "hidden": is_external,
        }
        if is_external and static_external:
            edge_kwargs["physics"] = False
        net.add_edge(u, v, **edge_kwargs)
        edge_records_js.append(
            {
                "id": edge_id,
                "from": u,
                "to": v,
                "rtype": rtype,
                "rstatus": rstatus,
                "raw": str(raw_target),
                "lineno": lineno,
                "is_external": is_external,
            }
        )

    print(
        f"  Nodes: {len(graph.entities)} internal entities + {len(added_external)} external stubs"
    )
    print(f"  Edges: {resolved_count} resolved internal + {unresolved_count} unresolved/external")

    # ── UI Panels (Legend + Relation Filters + Search + Node Neighborhood Inspector)
    def dot(c: str) -> str:
        return f'<svg width=12 height=12 style="vertical-align:middle"><circle cx=6 cy=6 r=5 fill="{c}"/></svg>'

    def bar(c: str) -> str:
        return f'<svg width=18 height=4 style="vertical-align:middle"><rect width=18 height=4 fill="{c}"/></svg>'

    def dbar() -> str:
        return '<svg width=18 height=6 style="vertical-align:middle"><line x1=0 y1=3 x2=18 y2=3 stroke="#8b949e" stroke-width=2 stroke-dasharray="4,3"/></svg>'

    panel_style = (
        "position:fixed;z-index:9999;"
        "background:rgba(255,255,255,0.96);border:1px solid #d0d7de;"
        "border-radius:10px;box-shadow:0 4px 16px rgba(31,35,40,.12);"
        "font-family:Arial,sans-serif;font-size:12px;color:#1f2328"
    )

    legend = (
        f'<div id="pgLegend" data-panel="1" style="{panel_style};top:10px;left:10px;padding:12px 14px;min-width:210px">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:10px">'
        f'<div style="font-weight:700;font-size:14px;color:#0969da">PyGraph — {repo_name}</div>'
        '<button id="legendToggleBtn" onclick="toggleLegend()" title="Collapse/Expand panel" '
        'style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:5px;'
        'color:#1f2328;padding:1px 7px;cursor:pointer;font-size:13px;line-height:1.2">−</button>'
        "</div>"
        '<div id="legendBody">'
        f'<div style="font-size:11px;color:#57606a;margin:4px 0 10px">'
        f"{len(graph.entities)} entities | {resolved_count} resolved edges</div>"
        '<div style="font-size:10px;color:#0969da;font-weight:700;margin:6px 0 4px">ENTITIES</div>'
        + "".join(
            f'<div style="margin:3px 0;display:flex;align-items:center;gap:7px">{dot(c)} {lbl}</div>'
            for c, lbl in [
                (ENTITY_COLORS["module"], "Module (.py)"),
                (ENTITY_COLORS["class"], "Class"),
                (ENTITY_COLORS["function"], "Function"),
                (ENTITY_COLORS["method"], "Method (Class.method)"),
                (ENTITY_COLORS["notebook"], "Notebook (.ipynb)"),
                (ENTITY_COLORS["cell"], "Notebook Cell"),
                ("#2C3E50", "External / Unresolved"),
            ]
        )
        + '<div style="font-size:10px;color:#0969da;font-weight:700;margin:10px 0 4px">FILTER RELATIONS</div>'
        + "".join(
            f'<label style="margin:4px 0;display:flex;align-items:center;gap:6px;cursor:pointer">'
            f'<input type="checkbox" id="flt_{rt}" checked onchange="applyFilters()"/> {icon} {lbl}</label>'
            for rt, icon, lbl in [
                ("calls", bar(RELATION_COLORS["calls"]), "CALLS"),
                ("inherits", bar(RELATION_COLORS["inherits"]), "INHERITS"),
                ("imports", bar(RELATION_COLORS["imports"]), "IMPORTS"),
                ("contains", dbar(), "CONTAINS"),
            ]
        )
        + '<label style="margin:6px 0 2px;display:flex;align-items:center;gap:6px;cursor:pointer;color:#57606a">'
        '<input type="checkbox" id="flt_ext" onchange="applyFilters()"/> Show External / Unresolved</label>'
        '<div style="margin-top:8px;font-size:10px;color:#6e7781;line-height:1.5">'
        "Click any node to inspect 1-hop incoming/outgoing edges (compare B0/B1/B2/P1)</div>"
        "</div>"
        "</div>"
    )

    phys_label = "⏸ Physics" if physics else "▶ Physics"
    searchbar = (
        f'<div data-panel="1" style="{panel_style};top:10px;right:10px;padding:8px 12px;display:flex;gap:6px;align-items:center">'
        '<button id="themeBtn" onclick="toggleTheme()" title="Toggle dark/light" '
        'style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;'
        'color:#1f2328;padding:5px 10px;cursor:pointer;font-size:15px;line-height:1">☀️</button>'
        f'<button id="physBtn" onclick="togglePhysics()" title="Pause/Resume physics simulation" '
        'style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;'
        f'color:#1f2328;padding:5px 8px;cursor:pointer;font-size:12px">{phys_label}</button>'
        '<input id="pgq" type="text" placeholder="Search: Trainer.run, GPT.forward, model.py…" '
        'style="background:#ffffff;border:1px solid #d0d7de;border-radius:6px;'
        'color:#1f2328;padding:5px 10px;font-size:13px;width:250px;outline:none"/>'
        '<button onclick="pgf(0)" style="background:#0969da;border:none;border-radius:6px;'
        'color:white;padding:5px 12px;cursor:pointer;font-size:12px;font-weight:700">Find</button>'
        '<button id="nextBtn" onclick="pgf(1)" title="Next match" style="background:#f6f8fa;border:1px solid #d0d7de;border-radius:6px;'
        'color:#1f2328;padding:5px 8px;cursor:pointer;font-size:12px">▶</button>'
        '<span id="pgr" style="font-size:11px;color:#57606a;min-width:130px"></span>'
        "</div>"
    )

    inspector = (
        f'<div id="pgInspector" data-panel="1" style="{panel_style};bottom:14px;right:14px;width:360px;'
        'max-height:52vh;overflow-y:auto;padding:12px 14px;display:none">'
        '<div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:6px">'
        '<span id="inspTitle" style="font-weight:700;font-size:13px;color:#58a6ff"></span>'
        '<button onclick="document.getElementById(\'pgInspector\').style.display=\'none\'" '
        'style="background:none;border:none;color:#8b949e;cursor:pointer;font-size:14px">✕</button>'
        "</div>"
        '<div id="inspMeta" style="font-size:11px;color:#8b949e;margin-bottom:8px;word-break:break-all"></div>'
        '<div id="inspBody" style="font-size:11px;line-height:1.5"></div>'
        "</div>"
    )

    script = (
        "<script>"
        f"var PG_NODES = {json.dumps(node_meta_js)};"
        f"var PG_EDGES = {json.dumps(edge_records_js)};"
        "var _matches = []; var _matchIdx = 0;"
        "var _legendCollapsed = false;"
        "function toggleLegend(){"
        "  _legendCollapsed = !_legendCollapsed;"
        '  var body = document.getElementById("legendBody");'
        '  var btn = document.getElementById("legendToggleBtn");'
        '  if(body){ body.style.display = _legendCollapsed ? "none" : "block"; }'
        '  if(btn){ btn.textContent = _legendCollapsed ? "+" : "−"; }'
        "}"
        "function layoutExternalRing(){"
        "  var intIds = []; var extIds = [];"
        "  Object.keys(PG_NODES).forEach(function(nid){"
        "    if(PG_NODES[nid].is_external){ extIds.push(nid); } else { intIds.push(nid); }"
        "  });"
        "  if(extIds.length === 0 || intIds.length === 0) return;"
        "  var pos = network.getPositions(intIds);"
        "  var minX=Infinity, maxX=-Infinity, minY=Infinity, maxY=-Infinity;"
        "  intIds.forEach(function(id){"
        "    var p = pos[id]; if(!p) return;"
        "    if(p.x < minX) minX = p.x; if(p.x > maxX) maxX = p.x;"
        "    if(p.y < minY) minY = p.y; if(p.y > maxY) maxY = p.y;"
        "  });"
        "  if(!isFinite(minX)) return;"
        "  var cx = (minX + maxX) / 2.0; var cy = (minY + maxY) / 2.0;"
        "  var maxR = 0;"
        "  intIds.forEach(function(id){"
        "    var p = pos[id]; if(!p) return;"
        "    var r = Math.hypot(p.x - cx, p.y - cy);"
        "    if(r > maxR) maxR = r;"
        "  });"
        "  var baseR = maxR + 360;"
        "  var perRing = Math.max(80, Math.floor((2 * Math.PI * baseR) / 48));"
        "  var updates = [];"
        "  extIds.forEach(function(nid, i){"
        "    var ring = Math.floor(i / perRing);"
        "    var slot = i % perRing;"
        "    var cnt = Math.min(perRing, extIds.length - ring * perRing);"
        "    var r = baseR + ring * 180;"
        "    var ang = (2 * Math.PI * slot) / Math.max(1, cnt) + ring * 0.12;"
        "    updates.push({id: nid, x: cx + r * Math.cos(ang), y: cy + r * Math.sin(ang), physics: false});"
        "  });"
        "  network.body.data.nodes.update(updates);"
        "}"
        "network.once('stabilizationIterationsDone', function(){ layoutExternalRing(); });"
        "function applyFilters(){"
        '  var showExt = document.getElementById("flt_ext").checked;'
        "  if(showExt){ layoutExternalRing(); }"
        "  var rtypes = {"
        '    calls: document.getElementById("flt_calls").checked,'
        '    inherits: document.getElementById("flt_inherits").checked,'
        '    imports: document.getElementById("flt_imports").checked,'
        '    contains: document.getElementById("flt_contains").checked'
        "  };"
        "  var nodeUpdates = [];"
        "  Object.keys(PG_NODES).forEach(function(nid){"
        "    var m = PG_NODES[nid];"
        "    if(m.is_external){ nodeUpdates.push({id: nid, hidden: !showExt}); }"
        "  });"
        "  network.body.data.nodes.update(nodeUpdates);"
        "  var edgeUpdates = PG_EDGES.map(function(e){"
        "    var hide = (e.is_external && !showExt) || !rtypes[e.rtype];"
        "    return {id: e.id, hidden: hide};"
        "  });"
        "  network.body.data.edges.update(edgeUpdates);"
        "}"
        "function focusNodeById(nid){"
        "  if(!PG_NODES[nid]) return;"
        "  if(PG_NODES[nid].is_external && !document.getElementById('flt_ext').checked){"
        "    document.getElementById('flt_ext').checked = true; applyFilters();"
        "  }"
        "  network.focus(nid, {scale: 1.8, animation: {duration: 400}});"
        "  network.selectNodes([nid]);"
        "  renderInspector(nid);"
        "}"
        "function pgf(step){"
        '  var q = document.getElementById("pgq").value.toLowerCase().trim();'
        "  if(!q) return;"
        '  var showExt = document.getElementById("flt_ext").checked;'
        "  var all = Object.values(PG_NODES).filter(function(n){"
        "    if(n.is_external && !showExt) return false;"
        "    return n.label.toLowerCase().includes(q) || n.qualified_name.toLowerCase().includes(q) || n.id.toLowerCase().includes(q) || n.location.toLowerCase().includes(q);"
        "  });"
        "  all.sort(function(a,b){"
        "    var aExact = (a.label.toLowerCase()===q || a.qualified_name.toLowerCase()===q) ? 0 : 1;"
        "    var bExact = (b.label.toLowerCase()===q || b.qualified_name.toLowerCase()===q) ? 0 : 1;"
        "    return aExact - bExact;"
        "  });"
        '  var r = document.getElementById("pgr");'
        "  if(all.length === 0){"
        '    r.textContent = "Not found"; r.style.color = "#f85149"; return;'
        "  }"
        "  if(step === 0){ _matches = all; _matchIdx = 0; }"
        "  else { _matches = all; _matchIdx = (_matchIdx + 1) % _matches.length; }"
        "  var hit = _matches[_matchIdx];"
        "  focusNodeById(hit.id);"
        '  r.textContent = (_matchIdx+1) + "/" + _matches.length + ": " + hit.label;'
        '  r.style.color = "#3fb950";'
        "}"
        'document.getElementById("pgq").addEventListener("keydown", function(e){ if(e.key==="Enter") pgf(0); });'
        "function renderInspector(nid){"
        "  var m = PG_NODES[nid]; if(!m) return;"
        '  var box = document.getElementById("pgInspector");'
        '  box.style.display = "block";'
        '  document.getElementById("inspTitle").textContent = m.label + " (" + m.type + ")";'
        '  document.getElementById("inspMeta").innerHTML = "<b>ID:</b> " + m.id + "<br><b>File:</b> " + m.location;'
        '  var showExt = document.getElementById("flt_ext").checked;'
        "  var outEdges = PG_EDGES.filter(function(e){ return e.from === nid && (showExt || !e.is_external); });"
        "  var inEdges  = PG_EDGES.filter(function(e){ return e.to === nid && (showExt || !e.is_external); });"
        "  var html = '<div style=\"color:#58a6ff;font-weight:700;margin:4px 0\">Outgoing 1-hop (' + outEdges.length + ') — P1 Direction: out</div>';"
        "  if(outEdges.length === 0){ html += '<div style=\"color:#6e7681\">None</div>'; }"
        "  outEdges.forEach(function(e){"
        "    var t = PG_NODES[e.to] ? PG_NODES[e.to].label : e.to;"
        "    html += '<div style=\"margin:2px 0\">• <b>' + e.rtype.toUpperCase() + '</b> → '"
        "      + '<a href=\"#\" onclick=\"focusNodeById(\\'' + e.to.replace(/\\\\/g,'\\\\\\\\') + '\\');return false;\" style=\"color:#3fb950;text-decoration:none\">' + t + '</a>'"
        "      + ' <span style=\"color:#6e7681\">[' + e.rstatus + ']</span></div>';"
        "  });"
        "  html += '<div style=\"color:#f39c12;font-weight:700;margin:8px 0 4px\">Incoming 1-hop (' + inEdges.length + ') — P1 Direction: in</div>';"
        "  if(inEdges.length === 0){ html += '<div style=\"color:#6e7681\">None</div>'; }"
        "  inEdges.forEach(function(e){"
        "    var s = PG_NODES[e.from] ? PG_NODES[e.from].label : e.from;"
        "    html += '<div style=\"margin:2px 0\">• <b>' + e.rtype.toUpperCase() + '</b> ← '"
        "      + '<a href=\"#\" onclick=\"focusNodeById(\\'' + e.from.replace(/\\\\/g,'\\\\\\\\') + '\\');return false;\" style=\"color:#58a6ff;text-decoration:none\">' + s + '</a>'"
        "      + ' <span style=\"color:#6e7681\">[' + e.rstatus + ']</span></div>';"
        "  });"
        '  document.getElementById("inspBody").innerHTML = html;'
        "}"
        "network.on('click', function(params){"
        "  if(params.nodes && params.nodes.length > 0){ renderInspector(params.nodes[0]); }"
        "});"
        f"var _physOn={'true' if physics else 'false'};"
        "function togglePhysics(){"
        "  _physOn=!_physOn;"
        "  network.setOptions({physics:{enabled:_physOn}});"
        '  var pb=document.getElementById("physBtn"); if(pb){pb.textContent=_physOn?"⏸ Physics":"▶ Physics";}'
        "}"
        "var _dark=false;"
        "function toggleTheme(){"
        "  _dark=!_dark;"
        '  var bg=_dark?"#0d1117":"#f6f8fa";'
        '  var fontC=_dark?"#e6edf3":"#1f2328";'
        '  var panelBg=_dark?"rgba(10,14,20,0.95)":"rgba(255,255,255,0.96)";'
        '  var panelBor=_dark?"#30363d":"#d0d7de";'
        '  var panelTxt=_dark?"#c9d1d9":"#1f2328";'
        '  var inputBg=_dark?"#010409":"#ffffff";'
        '  var btnBg=_dark?"#21262d":"#f6f8fa";'
        '  document.getElementById("mynetwork").style.backgroundColor=bg;'
        "  document.body.style.backgroundColor=bg;"
        "  var updates=network.body.data.nodes.get().map(function(n){"
        '    return{id:n.id,font:{color:fontC,face:"Arial",size:n.font?n.font.size||12:12}};'
        "  });"
        "  network.body.data.nodes.update(updates);"
        "  network.setOptions({nodes:{font:{color:fontC}}});"
        '  document.querySelectorAll("[data-panel]").forEach(function(el){'
        "    el.style.background=panelBg;el.style.borderColor=panelBor;el.style.color=panelTxt;"
        "  });"
        '  var inp=document.getElementById("pgq"); if(inp){inp.style.background=inputBg;inp.style.color=fontC;inp.style.borderColor=panelBor;}'
        '  var tb=document.getElementById("themeBtn"); if(tb){tb.style.background=btnBg;tb.style.color=panelTxt;tb.style.borderColor=panelBor;tb.textContent=_dark?"🌙":"☀️";}'
        '  var nb=document.getElementById("nextBtn"); if(nb){nb.style.background=btnBg;nb.style.color=panelTxt;nb.style.borderColor=panelBor;}'
        '  var pb=document.getElementById("physBtn"); if(pb){pb.style.background=btnBg;pb.style.color=panelTxt;pb.style.borderColor=panelBor;}'
        '  var lb=document.getElementById("legendToggleBtn"); if(lb){lb.style.background=btnBg;lb.style.color=panelTxt;lb.style.borderColor=panelBor;}'
        "}"
        "</script>"
    )

    html = net.generate_html()
    for tag in (
        "<center>\n<h1></h1>\n</center>",
        "<center>\n          <h1></h1>\n        </center>",
        "<h1></h1>",
    ):
        html = html.replace(tag, "")
    html = html.replace(
        "<body>",
        '<body style="background-color:#f6f8fa;margin:0">',
    )
    html = html.replace(
        "</body>",
        legend + "\n" + searchbar + "\n" + inspector + "\n" + script + "\n</body>",
    )

    out_dir = _ROOT / "visualize"
    out_dir.mkdir(parents=True, exist_ok=True)
    repo_html = out_dir / f"graph_{repo_name}.html"
    repo_html.write_text(html, encoding="utf-8")
    print(f"\nSaved: {repo_html}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "repo_name",
        nargs="?",
        default="minGPT",
        help="Repository name to visualize (default: minGPT)",
    )
    parser.add_argument(
        "--no-physics",
        action="store_true",
        help="Disable physics simulation and export a fast static clustered layout",
    )
    parser.add_argument(
        "--no-external",
        action="store_true",
        help="Omit external/unresolved stub nodes from the exported HTML",
    )
    args = parser.parse_args()

    graph, _ = load_or_build_graph(args.repo_name)
    visualize_html(
        graph,
        args.repo_name,
        physics=not args.no_physics,
        include_external=not args.no_external,
    )


if __name__ == "__main__":
    main()
