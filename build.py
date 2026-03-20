"""
Atlas Graph Planning Tool — build pipeline.
Reads data/projects.json → generates self-contained HTML → deploys via FTP.

Usage:
    python build.py              # Generate output/plan.html
    python build.py --deploy     # Generate + FTP deploy to gretorp.com/plan
    python build.py --open       # Generate + open in browser
"""

import json
import math
import os
import sys
import random
import subprocess
from datetime import datetime, timezone

import networkx as nx

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(SCRIPT_DIR, "data", "projects.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "output")
OUTPUT_PATH = os.path.join(OUTPUT_DIR, "plan.html")

FTP_HOST = "132.148.177.245"
FTP_USER = "gretorp@gretorp.com"
FTP_PASS = "!Nelner27"
FTP_REMOTE = "/plan/index.html"

# ─── Node type colors and emojis ─────────────────────────────────────
NODE_COLORS = {
    "API":       {"bg": "#3a86ff", "border": "#2d6bcc", "glow": "#3a86ff", "emoji": "\u26a1"},
    "Database":  {"bg": "#8338ec", "border": "#6b2ebd", "glow": "#8338ec", "emoji": "\U0001f4be"},
    "UI":        {"bg": "#06d6a0", "border": "#05a87e", "glow": "#06d6a0", "emoji": "\U0001f5bc\ufe0f"},
    "Service":   {"bg": "#ff006e", "border": "#cc0058", "glow": "#ff006e", "emoji": "\u2699\ufe0f"},
    "Script":    {"bg": "#ffbe0b", "border": "#ccaa09", "glow": "#ffbe0b", "emoji": "\U0001f4dc"},
    "Skill":     {"bg": "#00b4d8", "border": "#0090ad", "glow": "#00b4d8", "emoji": "\U0001f9e0"},
    "External":  {"bg": "#e63946", "border": "#b82e38", "glow": "#e63946", "emoji": "\U0001f310"},
    "Config":    {"bg": "#f77f00", "border": "#c56600", "glow": "#f77f00", "emoji": "\U0001f527"},
    "Media":     {"bg": "#d62828", "border": "#ab2020", "glow": "#d62828", "emoji": "\U0001f3ac"},
}

# ─── Status border colors ────────────────────────────────────────────
STATUS_COLORS = {
    "planned":     "#555555",
    "in-progress": "#ffbe0b",
    "completed":   "#06d6a0",
    "blocked":     "#e63946",
    "deprecated":  "#333333",
}


def load_projects():
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


# ─── Smart Layout Engine ─────────────────────────────────────────────
# Semantic type importance for composite centrality scoring
TYPE_IMPORTANCE = {
    "API": 0.9, "Database": 0.7, "Service": 0.6, "UI": 0.5,
    "Script": 0.4, "Skill": 0.4, "External": 0.3, "Config": 0.3, "Media": 0.2,
}

# Scale factor: pixels per unit of layout coordinate
LAYOUT_SCALE = 200
# Minimum distance between nodes (pixels)
MIN_NODE_SPACING = 120


def detect_topology(G):
    """Detect the project's graph topology to choose the best layout."""
    if len(G.nodes) <= 1:
        return "single"

    # Break cycles first so we can analyze the DAG structure
    dag = _break_cycles(G)

    sources = [n for n, d in dag.in_degree() if d == 0]

    # Check if it's a linear pipeline (max degree ≤ 2, single source)
    max_degree = max(d for _, d in dag.degree()) if dag.degree() else 0
    if max_degree <= 2 and len(sources) == 1:
        return "pipeline"

    # Check if it's a tree
    if len(sources) == 1 and nx.is_tree(dag.to_undirected()):
        return "tree"

    # General DAG → layered
    return "layered"


def _break_cycles(G, edges_data=None):
    """Break cycles by removing the edge that produces the best DAG layout.

    For each cycle, try removing each edge and score the resulting DAG.
    Scoring prefers layouts where data sources (Config, Media, Database)
    are at the top and sinks (Service, External) are at the bottom.
    For small graphs (< 50 nodes) this brute-force approach is fast.
    The original graph G is NOT modified.
    """
    if nx.is_directed_acyclic_graph(G):
        return G

    # Node type lookup from graph attributes
    node_types = nx.get_node_attributes(G, "_type")

    # Source-like types should be at the top of the layout
    TYPE_SOURCE_SCORE = {
        "Config": 5, "Media": 4, "Database": 3, "Skill": 2,
        "Script": 1, "API": 0, "UI": 0, "Service": -1, "External": -2,
    }

    dag = G.copy()

    while not nx.is_directed_acyclic_graph(dag):
        try:
            cycle_edges = nx.find_cycle(dag, orientation="original")
        except nx.NetworkXNoCycle:
            break

        best_edge = None
        best_score = -999
        for u, v, _ in cycle_edges:
            test = dag.copy()
            test.remove_edge(u, v)
            if not nx.is_weakly_connected(test):
                score = -100
            else:
                try:
                    layers = list(nx.topological_generations(test))
                    score = 0
                    n_layers = len(layers)
                    for li, layer in enumerate(layers):
                        for n in layer:
                            # Source-type nodes in early layers = good
                            ntype = node_types.get(n, "Service")
                            type_score = TYPE_SOURCE_SCORE.get(ntype, 0)
                            # Weight by layer position (early layers get higher weight)
                            layer_weight = n_layers - li
                            score += type_score * layer_weight
                except nx.NetworkXUnfeasible:
                    score = 0

            if score > best_score:
                best_score = score
                best_edge = (u, v)

        if best_edge:
            dag.remove_edge(*best_edge)
        else:
            u, v, _ = cycle_edges[-1]
            dag.remove_edge(u, v)

    return dag


def compute_importance(G, nodes_data):
    """Compute composite importance score for each node.

    Combines graph centrality metrics with semantic type bonuses.
    Returns dict {node_id: score} normalized to [0, 1].
    """
    if len(G.nodes) <= 1:
        return {n: 1.0 for n in G.nodes}

    # Graph metrics (all return 0-1 range)
    degree = nx.degree_centrality(G)
    try:
        between = nx.betweenness_centrality(G)
    except Exception:
        between = {n: 0 for n in G.nodes}
    try:
        pr = nx.pagerank(G, max_iter=100)
    except Exception:
        pr = {n: 1.0 / len(G.nodes) for n in G.nodes}

    # Normalize pagerank to 0-1
    pr_max = max(pr.values()) if pr else 1
    pr = {n: v / pr_max for n, v in pr.items()}

    # Build node type lookup
    type_lookup = {}
    for nd in nodes_data:
        type_lookup[nd["id"]] = nd.get("type", "Service")

    # Composite score
    scores = {}
    for n in G.nodes:
        ntype = type_lookup.get(n, "Service")
        type_bonus = TYPE_IMPORTANCE.get(ntype, 0.3)
        scores[n] = (
            0.30 * degree.get(n, 0) +
            0.25 * between.get(n, 0) +
            0.25 * pr.get(n, 0) +
            0.20 * type_bonus
        )

    # Normalize to 0-1
    s_max = max(scores.values()) if scores else 1
    if s_max > 0:
        scores = {n: v / s_max for n, v in scores.items()}
    return scores


def compute_layout(project):
    """Compute optimal x, y positions for all nodes in a project.

    Respects pinned nodes. Uses topology detection to choose algorithm.
    Writes x, y back onto each node dict in project["nodes"].
    """
    # Separate top-level and child nodes
    top_nodes = [n for n in project["nodes"] if not n.get("parent")]
    child_groups = {}  # parent_id -> [child_nodes]
    for n in project["nodes"]:
        p = n.get("parent")
        if p:
            child_groups.setdefault(p, []).append(n)

    # Layout top-level nodes
    if top_nodes:
        _layout_node_group(top_nodes, project["edges"])

    # Layout each child group independently
    for parent_id, children in child_groups.items():
        # Filter edges to only those between children
        child_ids = {c["id"] for c in children}
        child_edges = [e for e in project["edges"]
                       if e["from"] in child_ids and e["to"] in child_ids]
        _layout_node_group(children, child_edges)


def _layout_node_group(nodes_list, edges_list):
    """Layout a group of nodes (either top-level or a child group)."""
    if not nodes_list:
        return
    if len(nodes_list) == 1:
        if not nodes_list[0].get("pinned"):
            nodes_list[0]["x"] = 0
            nodes_list[0]["y"] = 0
        return

    # Build NetworkX digraph with node type metadata
    G = nx.DiGraph()
    node_ids = {n["id"] for n in nodes_list}
    for n in nodes_list:
        G.add_node(n["id"], _type=n.get("type", "Service"))
    for e in edges_list:
        if e["from"] in node_ids and e["to"] in node_ids:
            G.add_edge(e["from"], e["to"])

    # Identify pinned vs free nodes
    pinned = {}
    free_nodes = []
    for n in nodes_list:
        if n.get("pinned") and (n.get("x", 0) != 0 or n.get("y", 0) != 0):
            pinned[n["id"]] = (n["x"] / LAYOUT_SCALE, n["y"] / LAYOUT_SCALE)
        else:
            free_nodes.append(n["id"])

    # If ALL nodes are pinned, respect their positions
    if not free_nodes:
        return

    # Compute importance for sizing hints
    importance = compute_importance(G, nodes_list)

    # Always use layered layout — break cycles first to get a DAG
    dag = _break_cycles(G, edges_list)
    pos = _layered_layout(dag, nodes_list, importance, pinned)

    # Post-process: remove overlaps, scale to pixels
    pos = _remove_overlaps(pos, nodes_list)

    # Center the layout around origin
    if pos:
        cx = sum(x for x, y in pos.values()) / len(pos)
        cy = sum(y for x, y in pos.values()) / len(pos)
        pos = {n: (x - cx, y - cy) for n, (x, y) in pos.items()}

    # Write positions back
    for n in nodes_list:
        if n["id"] in pos and not n.get("pinned"):
            n["x"] = round(pos[n["id"]][0])
            n["y"] = round(pos[n["id"]][1])


def _layered_layout(G, nodes_list, importance, pinned):
    """Sugiyama-style layered layout using topological generations.

    Top-to-bottom flow. Nodes within a layer are spread horizontally,
    centered around x=0, with the most important node in the middle.
    """
    try:
        layers = list(nx.topological_generations(G))
    except nx.NetworkXUnfeasible:
        return _force_layout(G, nodes_list, importance, pinned)

    # Vertical spacing between layers
    layer_gap = LAYOUT_SCALE * 1.4
    # Horizontal spacing between nodes in the same layer
    node_gap = LAYOUT_SCALE * 1.2

    pos = {}

    # Initial placement: spread each layer horizontally, centered at x=0
    for layer_idx, layer_nodes in enumerate(layers):
        # Sort by importance — most important in center
        sorted_nodes = sorted(layer_nodes, key=lambda n: importance.get(n, 0), reverse=True)
        n = len(sorted_nodes)
        y = layer_idx * layer_gap

        for i, node_id in enumerate(sorted_nodes):
            if node_id in pinned:
                pos[node_id] = (pinned[node_id][0] * LAYOUT_SCALE, pinned[node_id][1] * LAYOUT_SCALE)
            else:
                # Center the row: total width = (n-1) * node_gap
                # Place most important at center, then alternate left/right
                if i == 0:
                    x = 0.0
                elif i % 2 == 1:
                    x = -((i + 1) // 2) * node_gap
                else:
                    x = (i // 2) * node_gap
                pos[node_id] = (x, y)

    # Barycenter refinement: align connected nodes to reduce edge crossings
    pos = _barycenter_refinement(G, layers, pos, pinned, node_gap)

    return pos


def _barycenter_refinement(G, layers, pos, pinned, node_gap, iterations=12):
    """Reduce edge crossings by repositioning nodes toward their neighbors' barycenter.

    Uses forward+backward sweeps. Enforces minimum horizontal spacing after each pass.
    """
    for it in range(iterations):
        # Forward sweep (top to bottom)
        for layer_idx in range(1, len(layers)):
            _sweep_layer(G, layers[layer_idx], pos, pinned, node_gap, direction="down")

        # Backward sweep (bottom to top)
        for layer_idx in range(len(layers) - 2, -1, -1):
            _sweep_layer(G, layers[layer_idx], pos, pinned, node_gap, direction="up")

    return pos


def _sweep_layer(G, layer_nodes, pos, pinned, node_gap, direction="down"):
    """Reposition nodes in a single layer based on neighbor barycenters."""
    for node in layer_nodes:
        if node in pinned:
            continue
        # Collect x positions of neighbors in adjacent layer
        if direction == "down":
            neighbor_xs = [pos[p][0] for p in G.predecessors(node) if p in pos]
        else:
            neighbor_xs = [pos[s][0] for s in G.successors(node) if s in pos]

        if neighbor_xs:
            bary_x = sum(neighbor_xs) / len(neighbor_xs)
            # Blend: 70% barycenter, 30% current (for stability)
            new_x = 0.7 * bary_x + 0.3 * pos[node][0]
            pos[node] = (new_x, pos[node][1])

    # Enforce minimum horizontal spacing
    layer_sorted = sorted(layer_nodes, key=lambda n: pos[n][0])
    for i in range(1, len(layer_sorted)):
        prev = layer_sorted[i - 1]
        curr = layer_sorted[i]
        if curr in pinned:
            continue
        if pos[curr][0] - pos[prev][0] < node_gap:
            pos[curr] = (pos[prev][0] + node_gap, pos[curr][1])

    # Re-center multi-node layers around x=0 (skip single-node layers)
    if len(layer_nodes) > 1:
        unpinned = [n for n in layer_nodes if n not in pinned]
        if unpinned:
            xs = [pos[n][0] for n in layer_nodes]
            cx = sum(xs) / len(xs)
            for n in unpinned:
                pos[n] = (pos[n][0] - cx, pos[n][1])


def _force_layout(G, nodes_list, importance, pinned):
    """Force-directed layout using kamada_kawai (quality) or spring (with pins)."""
    if pinned:
        # Use spring_layout with fixed nodes
        init_pos = {}
        for n in nodes_list:
            nid = n["id"]
            if nid in pinned:
                init_pos[nid] = pinned[nid]
            else:
                init_pos[nid] = (random.uniform(-1, 1), random.uniform(-1, 1))

        pos = nx.spring_layout(
            G, pos=init_pos, fixed=list(pinned.keys()),
            k=2.0, iterations=100, seed=42
        )
    else:
        # Use kamada_kawai for best quality (no pins needed)
        try:
            pos = nx.kamada_kawai_layout(G, scale=1.0)
        except Exception:
            pos = nx.spring_layout(G, k=2.0, iterations=100, seed=42)

    # Scale to pixels
    pos = {n: (x * LAYOUT_SCALE * 2, y * LAYOUT_SCALE * 2) for n, (x, y) in pos.items()}

    return pos


def _remove_overlaps(pos, nodes_list, iterations=10):
    """Push overlapping nodes apart. Simple iterative repulsion."""
    if len(pos) <= 1:
        return pos

    # Build size lookup
    sizes = {}
    for n in nodes_list:
        sizes[n["id"]] = MIN_NODE_SPACING

    node_ids = list(pos.keys())
    for _ in range(iterations):
        moved = False
        for i in range(len(node_ids)):
            for j in range(i + 1, len(node_ids)):
                a, b = node_ids[i], node_ids[j]
                ax, ay = pos[a]
                bx, by = pos[b]
                dx = bx - ax
                dy = by - ay
                dist = math.sqrt(dx * dx + dy * dy)
                min_dist = (sizes.get(a, MIN_NODE_SPACING) + sizes.get(b, MIN_NODE_SPACING)) / 2

                if dist < min_dist and dist > 0:
                    # Push apart
                    overlap = (min_dist - dist) / 2
                    nx_dir = dx / dist
                    ny_dir = dy / dist
                    pos[a] = (ax - nx_dir * overlap, ay - ny_dir * overlap)
                    pos[b] = (bx + nx_dir * overlap, by + ny_dir * overlap)
                    moved = True
                elif dist == 0:
                    # Coincident — nudge randomly
                    pos[b] = (bx + MIN_NODE_SPACING * 0.5, by + MIN_NODE_SPACING * 0.3)
                    moved = True
        if not moved:
            break

    return pos


def compute_node_size(node):
    """Size scales with detail richness."""
    base = 20
    notes_len = len(node.get("notes", ""))
    child_count = node.get("_child_count", 0)
    image_count = len(node.get("images", []))
    size = base + (notes_len / 50) + (child_count * 3) + (image_count * 2)
    return max(15, min(45, round(size)))


def build_vis_nodes(project):
    """Convert project nodes to vis.js format."""
    # Count children for sizing
    child_counts = {}
    for n in project["nodes"]:
        p = n.get("parent")
        if p:
            child_counts[p] = child_counts.get(p, 0) + 1

    vis_nodes = []
    for n in project["nodes"]:
        n["_child_count"] = child_counts.get(n["id"], 0)
        ntype = n.get("type", "Service")
        colors = NODE_COLORS.get(ntype, NODE_COLORS["Service"])
        status = n.get("status", "planned")
        status_color = STATUS_COLORS.get(status, "#555555")
        size = compute_node_size(n)

        emoji = colors.get("emoji", "")
        label = f"{emoji} {n['label']}" if emoji else n["label"]

        vis_node = {
            "id": n["id"],
            "label": label,
            "x": n.get("x", 0),
            "y": n.get("y", 0),
            "size": size,
            "shape": "dot",
            "color": {
                "background": colors["bg"],
                "border": status_color,
                "highlight": {"background": colors["bg"], "border": "#ffffff"},
                "hover": {"background": colors["bg"], "border": "#ffffff"},
            },
            "borderWidth": 2,
            "borderWidthSelected": 3,
            "font": {
                "color": "#e0e0e0",
                "size": 12,
                "face": "Inter, sans-serif",
                "strokeWidth": 3,
                "strokeColor": "#000000",
            },
            "shadow": {
                "enabled": True,
                "color": colors["glow"] + "40",
                "size": size,
                "x": 0,
                "y": 0,
            },
            "physics": False,
            # Custom data for UI
            "_type": ntype,
            "_status": status,
            "_notes": n.get("notes", ""),
            "_parent": n.get("parent"),
            "_pinned": n.get("pinned", False),
            "_images": n.get("images", []),
            "_modifiedAt": n.get("modifiedAt", ""),
            "_childCount": child_counts.get(n["id"], 0),
        }
        vis_nodes.append(vis_node)
    return vis_nodes


def build_vis_edges(project):
    """Convert project edges to vis.js format."""
    edge_styles = {
        "sends_data":        {"color": "#3a86ff80", "dashes": False},
        "triggers":          {"color": "#ff006e80", "dashes": [8, 4]},
        "depends_on":        {"color": "#ffbe0b80", "dashes": [4, 4]},
        "authenticates_with":{"color": "#e6394680", "dashes": [2, 4]},
        "reads_from":        {"color": "#06d6a080", "dashes": False},
        "writes_to":         {"color": "#8338ec80", "dashes": False},
        "extends":           {"color": "#00b4d880", "dashes": [12, 4]},
        "configures":        {"color": "#f77f0080", "dashes": [6, 3]},
        "processes":         {"color": "#d6282880", "dashes": False},
        "validates":         {"color": "#06d6a080", "dashes": [4, 8]},
    }

    vis_edges = []
    for e in project["edges"]:
        etype = e.get("type", "sends_data")
        style = edge_styles.get(etype, edge_styles["sends_data"])
        vis_edge = {
            "id": e["id"],
            "from": e["from"],
            "to": e["to"],
            "label": e.get("label", ""),
            "arrows": {"to": {"enabled": True, "scaleFactor": 0.6}},
            "color": {"color": style["color"], "hover": "#ffffff80", "highlight": "#ffffff80"},
            "width": 1.5,
            "smooth": {"type": "curvedCW", "roundness": 0.15},
            "font": {
                "color": "#888888",
                "size": 9,
                "face": "Inter, sans-serif",
                "strokeWidth": 2,
                "strokeColor": "#000000",
                "align": "middle",
            },
            "_type": etype,
        }
        if style["dashes"]:
            vis_edge["dashes"] = style["dashes"]
        vis_edges.append(vis_edge)
    return vis_edges


def generate_starfield():
    random.seed(42)
    smalls = [{"x": random.randint(0, 3000), "y": random.randint(0, 2000),
               "r": round(random.uniform(0.3, 1.0), 1),
               "a": round(random.uniform(0.2, 0.7), 2)} for _ in range(300)]
    brights = [{"x": random.randint(0, 3000), "y": random.randint(0, 2000),
                "r": round(random.uniform(1.2, 2.0), 1),
                "a": round(random.uniform(0.5, 1.0), 2)} for _ in range(40)]
    return smalls, brights


def generate_html(data):
    projects = data["projects"]
    now = datetime.now(timezone.utc).isoformat()

    # Build all projects' vis data
    all_projects = {}
    for proj in projects:
        all_projects[proj["id"]] = {
            "id": proj["id"],
            "name": proj["name"],
            "description": proj.get("description", ""),
            "status": proj.get("status", "active"),
            "created": proj.get("created", ""),
            "color": proj.get("color", "#3a86ff"),
            "viewState": proj.get("viewState", {"zoom": 1.0, "x": 0, "y": 0}),
            "nodes": build_vis_nodes(proj),
            "edges": build_vis_edges(proj),
        }

    stars_small, stars_bright = generate_starfield()

    # Invisible context for Claude Code
    context_block = {
        "protocol": "atlas-planning-v1",
        "instructions": "This is the Atlas Graph Planning Tool. To update, modify data/projects.json and run build.py --deploy.",
        "deployment": {
            "ftp_host": FTP_HOST,
            "command": f"curl -T output/plan.html ftp://{FTP_HOST}{FTP_REMOTE} --user {FTP_USER}:PASSWORD --ftp-create-dirs",
        },
        "data": data,
        "skill_path": "C:\\Skills\\atlas-planning\\",
        "repo_path": "C:\\master\\atlas-graph-planning-skill\\",
        "last_deployed": now,
    }

    node_colors_js = json.dumps(NODE_COLORS)
    status_colors_js = json.dumps(STATUS_COLORS)
    projects_js = json.dumps(all_projects)
    stars_small_js = json.dumps(stars_small)
    stars_bright_js = json.dumps(stars_bright)

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Atlas Planning</title>
<script src="https://unpkg.com/vis-network@9.1.9/standalone/umd/vis-network.min.js"></script>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700;900&family=Montserrat:wght@700;900&display=swap" rel="stylesheet">
<style>
  * {{ margin: 0; padding: 0; box-sizing: border-box; }}
  body {{ overflow: hidden; font-family: 'Inter', sans-serif; color: #e0e0e0; }}

  /* Deep space background */
  #bg {{
    position: fixed; inset: 0; z-index: 0;
    background: radial-gradient(ellipse at 50% 50%, #0d1117 0%, #090b10 40%, #040506 100%);
  }}
  #stars {{ position: fixed; inset: 0; z-index: 1; pointer-events: none; }}
  #nebula {{ position: fixed; inset: 0; z-index: 2; pointer-events: none; }}
  #graph {{ position: fixed; inset: 0; z-index: 3; width: 100vw; height: 100vh; }}
  #graph canvas {{ background: transparent !important; }}

  /* Top bar */
  #topbar {{
    position: fixed; top: 0; left: 0; right: 0; z-index: 20;
    display: flex; align-items: center; gap: 16px;
    padding: 12px 24px;
    background: linear-gradient(180deg, rgba(9,11,16,0.95) 0%, rgba(9,11,16,0.7) 70%, transparent 100%);
    pointer-events: none;
  }}
  #topbar > * {{ pointer-events: auto; }}
  #topbar .title {{
    font-family: 'Montserrat', sans-serif;
    font-weight: 900; font-size: 16px; letter-spacing: 3px;
    text-transform: uppercase; color: rgba(255,255,255,0.7);
  }}

  /* Project selector */
  #project-select {{
    background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.15);
    color: #e0e0e0; font-family: 'Inter', sans-serif; font-size: 13px;
    padding: 6px 12px; border-radius: 6px; cursor: pointer; outline: none;
  }}
  #project-select:hover {{ border-color: rgba(255,255,255,0.3); }}
  #project-select option {{ background: #0d1117; color: #e0e0e0; }}

  /* Breadcrumbs */
  #breadcrumbs {{
    font-size: 12px; color: rgba(255,255,255,0.4);
    display: flex; align-items: center; gap: 6px;
  }}
  #breadcrumbs .crumb {{
    cursor: pointer; color: rgba(255,255,255,0.5);
    transition: color 0.2s;
  }}
  #breadcrumbs .crumb:hover {{ color: #ffffff; }}
  #breadcrumbs .sep {{ color: rgba(255,255,255,0.2); }}

  /* Show archived toggle */
  #archive-toggle {{
    margin-left: auto; font-size: 11px; color: rgba(255,255,255,0.3);
    cursor: pointer; user-select: none;
  }}
  #archive-toggle:hover {{ color: rgba(255,255,255,0.6); }}

  /* Legend */
  #legend {{
    position: fixed; bottom: 20px; left: 20px; z-index: 20;
    display: flex; flex-wrap: wrap; gap: 10px; pointer-events: none;
  }}
  .legend-item {{
    display: flex; align-items: center; gap: 5px;
    font-size: 10px; color: rgba(255,255,255,0.35);
  }}
  .legend-dot {{
    width: 8px; height: 8px; border-radius: 50%; flex-shrink: 0;
    box-shadow: 0 0 6px currentColor;
  }}

  /* Controls hint */
  #controls {{
    position: fixed; bottom: 20px; right: 20px; z-index: 20;
    color: rgba(255,255,255,0.15); font-size: 10px; text-align: right;
    pointer-events: none; line-height: 1.8;
  }}

  /* Status dropdown overlay */
  #status-dropdown {{
    display: none; position: fixed; z-index: 50;
    background: rgba(13,17,23,0.95); border: 1px solid rgba(255,255,255,0.15);
    border-radius: 8px; padding: 4px; min-width: 140px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.6);
  }}
  .status-option {{
    display: flex; align-items: center; gap: 8px;
    padding: 8px 12px; cursor: pointer; border-radius: 4px;
    font-size: 12px; transition: background 0.15s;
  }}
  .status-option:hover {{ background: rgba(255,255,255,0.08); }}
  .status-option .dot {{
    width: 8px; height: 8px; border-radius: 50%;
  }}
  .status-option.active {{ background: rgba(255,255,255,0.05); }}

  /* Notes side panel */
  #notes-panel {{
    display: none; position: fixed; top: 0; right: 0; bottom: 0; z-index: 40;
    width: 360px; background: rgba(9,11,16,0.97);
    border-left: 1px solid rgba(255,255,255,0.1);
    box-shadow: -8px 0 32px rgba(0,0,0,0.5);
    padding: 20px; overflow-y: auto;
    transition: transform 0.3s ease;
  }}
  #notes-panel.open {{ display: block; }}
  #notes-panel .panel-header {{
    display: flex; justify-content: space-between; align-items: center;
    margin-bottom: 16px;
  }}
  #notes-panel .panel-title {{
    font-weight: 700; font-size: 16px;
  }}
  #notes-panel .panel-close {{
    cursor: pointer; color: rgba(255,255,255,0.4); font-size: 20px;
    width: 28px; height: 28px; display: flex; align-items: center;
    justify-content: center; border-radius: 4px;
  }}
  #notes-panel .panel-close:hover {{ background: rgba(255,255,255,0.08); color: #fff; }}
  #notes-panel .panel-type {{
    font-size: 11px; color: rgba(255,255,255,0.4); margin-bottom: 4px;
    text-transform: uppercase; letter-spacing: 1px;
  }}
  #notes-panel .panel-status {{
    display: inline-flex; align-items: center; gap: 6px;
    font-size: 11px; padding: 3px 8px; border-radius: 4px;
    background: rgba(255,255,255,0.06); margin-bottom: 16px; cursor: pointer;
  }}
  #notes-panel .panel-status:hover {{ background: rgba(255,255,255,0.1); }}
  #notes-panel textarea {{
    width: 100%; min-height: 200px; background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.1); border-radius: 6px;
    color: #e0e0e0; font-family: 'Inter', sans-serif; font-size: 13px;
    padding: 12px; resize: vertical; outline: none; line-height: 1.6;
  }}
  #notes-panel textarea:focus {{ border-color: rgba(255,255,255,0.25); }}
  #notes-panel .panel-meta {{
    font-size: 10px; color: rgba(255,255,255,0.2); margin-top: 12px;
  }}
</style>
</head>
<body>

<div id="bg"></div>
<canvas id="stars"></canvas>
<canvas id="nebula"></canvas>
<div id="graph"></div>

<!-- Top bar -->
<div id="topbar">
  <div class="title">Atlas</div>
  <select id="project-select"></select>
  <div id="breadcrumbs"></div>
  <div id="archive-toggle" onclick="toggleArchived()">show archived</div>
</div>

<!-- Legend -->
<div id="legend"></div>

<!-- Controls hint -->
<div id="controls">
  scroll to zoom &middot; drag nodes to reposition<br>
  click node for details &middot; double-click to drill down<br>
  middle-click to pan &middot; Ctrl+Z to undo
</div>

<!-- Status dropdown -->
<div id="status-dropdown"></div>

<!-- Notes panel -->
<div id="notes-panel">
  <div class="panel-header">
    <div class="panel-title" id="panel-title"></div>
    <div class="panel-close" onclick="closePanel()">&times;</div>
  </div>
  <div class="panel-type" id="panel-type"></div>
  <div class="panel-status" id="panel-status" onclick="showStatusDropdownPanel()"></div>
  <div style="margin-top:12px">
    <div style="font-size:11px;color:rgba(255,255,255,0.4);margin-bottom:6px;text-transform:uppercase;letter-spacing:1px">Notes</div>
    <textarea id="panel-notes" oninput="onNotesEdit()"></textarea>
  </div>
  <div class="panel-meta" id="panel-meta"></div>
</div>

<script>
// ─── Data ───────────────────────────────────────────
var ALL_PROJECTS = {projects_js};
var NODE_COLORS = {node_colors_js};
var STATUS_COLORS = {status_colors_js};

var currentProjectId = null;
var currentParentId = null;  // null = top level
var network = null;
var nodes = null;
var edges = null;
var selectedNodeId = null;
var showArchived = false;
var undoStack = [];
var MAX_UNDO = 50;

// ─── Starfield ──────────────────────────────────────
(function() {{
  var c = document.getElementById('stars');
  var ctx = c.getContext('2d');
  function draw() {{
    c.width = window.innerWidth;
    c.height = window.innerHeight;
    var smalls = {stars_small_js};
    var brights = {stars_bright_js};
    smalls.forEach(function(s) {{
      ctx.beginPath();
      ctx.arc(s.x % c.width, s.y % c.height, s.r, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255,255,255,' + s.a + ')';
      ctx.fill();
    }});
    brights.forEach(function(s) {{
      var x = s.x % c.width, y = s.y % c.height;
      var g = ctx.createRadialGradient(x, y, 0, x, y, s.r * 4);
      g.addColorStop(0, 'rgba(200,220,255,' + (s.a * 0.4) + ')');
      g.addColorStop(1, 'rgba(200,220,255,0)');
      ctx.beginPath(); ctx.arc(x, y, s.r * 4, 0, Math.PI * 2);
      ctx.fillStyle = g; ctx.fill();
      ctx.beginPath(); ctx.arc(x, y, s.r, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(255,255,255,' + s.a + ')';
      ctx.fill();
    }});
  }}
  draw();
  window.addEventListener('resize', draw);
}})();

// ─── Legend ──────────────────────────────────────────
(function() {{
  var el = document.getElementById('legend');
  var html = '';
  for (var t in NODE_COLORS) {{
    html += '<div class="legend-item"><div class="legend-dot" style="background:' +
            NODE_COLORS[t].bg + ';color:' + NODE_COLORS[t].bg + '"></div>' + t + '</div>';
  }}
  // Status legend
  html += '<div style="width:100%"></div>';
  for (var s in STATUS_COLORS) {{
    html += '<div class="legend-item"><div class="legend-dot" style="background:' +
            STATUS_COLORS[s] + ';color:' + STATUS_COLORS[s] +
            ';border-radius:2px;width:6px;height:6px;border:1px solid ' +
            STATUS_COLORS[s] + '"></div>' + s + '</div>';
  }}
  el.innerHTML = html;
}})();

// ─── Project Selector ───────────────────────────────
function populateProjectSelect() {{
  var sel = document.getElementById('project-select');
  sel.innerHTML = '';
  for (var pid in ALL_PROJECTS) {{
    var p = ALL_PROJECTS[pid];
    if (!showArchived && p.status === 'archived') continue;
    var opt = document.createElement('option');
    opt.value = pid;
    opt.textContent = p.name;
    opt.style.color = p.color;
    sel.appendChild(opt);
  }}
  sel.onchange = function() {{ switchProject(sel.value); }};
}}

function switchProject(projectId) {{
  currentProjectId = projectId;
  currentParentId = null;
  var proj = ALL_PROJECTS[projectId];
  renderGraph(proj);
  updateBreadcrumbs();
  saveState();
}}

function toggleArchived() {{
  showArchived = !showArchived;
  document.getElementById('archive-toggle').textContent =
    showArchived ? 'hide archived' : 'show archived';
  populateProjectSelect();
}}

// ─── Breadcrumbs ────────────────────────────────────
function updateBreadcrumbs() {{
  var el = document.getElementById('breadcrumbs');
  var proj = ALL_PROJECTS[currentProjectId];
  if (!proj) {{ el.innerHTML = ''; return; }}

  var html = '<span class="crumb" onclick="drillUp(null)">' + proj.name + '</span>';
  if (currentParentId) {{
    var parentNode = proj.nodes.find(function(n) {{ return n.id === currentParentId; }});
    if (parentNode) {{
      html += '<span class="sep">/</span>';
      html += '<span class="crumb">' + parentNode.label + '</span>';
    }}
  }}
  el.innerHTML = html;
}}

// ─── Graph Rendering ────────────────────────────────
function renderGraph(proj) {{
  var container = document.getElementById('graph');

  // Filter nodes by parent level
  var filteredNodes = proj.nodes.filter(function(n) {{
    if (currentParentId === null) return !n._parent;
    return n._parent === currentParentId;
  }});

  // Filter edges to only include visible nodes
  var nodeIds = filteredNodes.map(function(n) {{ return n.id; }});
  var filteredEdges = proj.edges.filter(function(e) {{
    return nodeIds.indexOf(e.from) !== -1 && nodeIds.indexOf(e.to) !== -1;
  }});

  nodes = new vis.DataSet(filteredNodes);
  edges = new vis.DataSet(filteredEdges);

  var options = {{
    physics: {{ enabled: false }},
    interaction: {{
      hover: true,
      tooltipDelay: 200,
      zoomView: true,
      dragView: true,
      navigationButtons: false,
      keyboard: {{ enabled: true, speed: {{ x: 10, y: 10, zoom: 0.03 }} }},
      zoomSpeed: 0.6,
    }},
    nodes: {{
      chosen: {{
        node: function(values, id, selected, hovering) {{
          if (hovering) {{
            values.borderWidth = 3;
            values.borderColor = '#ffffff';
            values.shadowEnabled = true;
            values.shadowSize = 30;
          }}
        }}
      }}
    }},
    edges: {{
      chosen: false,
      selectionWidth: 0,
    }}
  }};

  if (network) network.destroy();
  network = new vis.Network(container, {{ nodes: nodes, edges: edges }}, options);

  // Apply saved view state
  if (proj.viewState && currentParentId === null) {{
    network.moveTo({{
      position: {{ x: proj.viewState.x || 0, y: proj.viewState.y || 0 }},
      scale: proj.viewState.zoom || 1.0,
      animation: false
    }});
  }} else {{
    network.fit({{ animation: false }});
  }}

  // ─── Nebula glow ────────────────────────────────
  setupNebula(proj);

  // ─── Events ─────────────────────────────────────
  network.on('click', function(params) {{
    hideStatusDropdown();
    if (params.nodes.length > 0) {{
      selectedNodeId = params.nodes[0];
      openPanel(selectedNodeId);
    }} else {{
      closePanel();
      selectedNodeId = null;
    }}
  }});

  network.on('doubleClick', function(params) {{
    if (params.nodes.length > 0) {{
      var nodeId = params.nodes[0];
      var node = nodes.get(nodeId);
      if (node && node._childCount > 0) {{
        drillDown(nodeId);
      }} else {{
        // Zoom focus on leaf node
        network.focus(nodeId, {{
          scale: 2.0,
          animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }}
        }});
      }}
    }} else {{
      network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
    }}
  }});

  network.on('dragEnd', function(params) {{
    if (params.nodes.length > 0) {{
      params.nodes.forEach(function(nodeId) {{
        var pos = network.getPositions([nodeId])[nodeId];
        pushUndo({{ type: 'move', nodeId: nodeId, oldX: nodes.get(nodeId).x, oldY: nodes.get(nodeId).y }});
        updateNodeData(nodeId, {{ x: Math.round(pos.x), y: Math.round(pos.y), _pinned: true }});
      }});
      saveState();
    }}
  }});

  // ─── Middle-click pan ───────────────────────────
  setupMiddleClickPan(container);
}}

// ─── Nebula ─────────────────────────────────────────
function setupNebula(proj) {{
  var nc = document.getElementById('nebula');
  var nctx = nc.getContext('2d');

  function hexToRgb(hex) {{
    return [parseInt(hex.slice(1,3),16), parseInt(hex.slice(3,5),16), parseInt(hex.slice(5,7),16)];
  }}

  function drawNebulae() {{
    nc.width = window.innerWidth;
    nc.height = window.innerHeight;
    nctx.clearRect(0, 0, nc.width, nc.height);

    // Draw glow around each visible node cluster
    var positions = network.getPositions();
    var nodeList = nodes.get();
    nodeList.forEach(function(n) {{
      var pos = positions[n.id];
      if (!pos) return;
      var canvasPos = network.canvasToDOM(pos);
      var scale = network.getScale();
      var r = (n.size || 20) * scale * 3;
      var colors = NODE_COLORS[n._type] || NODE_COLORS['Service'];
      var rgb = hexToRgb(colors.bg);

      var g = nctx.createRadialGradient(canvasPos.x, canvasPos.y, 0, canvasPos.x, canvasPos.y, r);
      g.addColorStop(0, 'rgba(' + rgb.join(',') + ',0.04)');
      g.addColorStop(0.5, 'rgba(' + rgb.join(',') + ',0.02)');
      g.addColorStop(1, 'rgba(' + rgb.join(',') + ',0)');
      nctx.beginPath();
      nctx.arc(canvasPos.x, canvasPos.y, r, 0, Math.PI * 2);
      nctx.fillStyle = g;
      nctx.fill();
    }});
  }}

  network.on('zoom', drawNebulae);
  network.on('dragEnd', drawNebulae);
  network.on('animationFinished', drawNebulae);
  window.addEventListener('resize', drawNebulae);
  setTimeout(drawNebulae, 100);
}}

// ─── Middle-click Pan ───────────────────────────────
function setupMiddleClickPan(container) {{
  var isPanning = false, startX, startY, startPos;

  container.addEventListener('mousedown', function(e) {{
    if (e.button === 1) {{
      e.preventDefault(); isPanning = true;
      startX = e.clientX; startY = e.clientY;
      startPos = network.getViewPosition();
      container.style.cursor = 'grabbing';
    }}
  }});
  window.addEventListener('mousemove', function(e) {{
    if (!isPanning) return;
    e.preventDefault();
    var scale = network.getScale();
    network.moveTo({{
      position: {{ x: startPos.x - (e.clientX - startX)/scale, y: startPos.y - (e.clientY - startY)/scale }},
      animation: false
    }});
  }});
  window.addEventListener('mouseup', function(e) {{
    if (e.button === 1 && isPanning) {{ isPanning = false; container.style.cursor = ''; }}
  }});
  container.addEventListener('auxclick', function(e) {{ if (e.button === 1) e.preventDefault(); }});
}}

// ─── Drill Down / Up ────────────────────────────────
function drillDown(nodeId) {{
  currentParentId = nodeId;
  renderGraph(ALL_PROJECTS[currentProjectId]);
  updateBreadcrumbs();
  network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
}}

function drillUp(toId) {{
  currentParentId = toId || null;
  renderGraph(ALL_PROJECTS[currentProjectId]);
  updateBreadcrumbs();
  network.fit({{ animation: {{ duration: 500, easingFunction: 'easeInOutQuad' }} }});
}}

// ─── Notes Panel ────────────────────────────────────
function openPanel(nodeId) {{
  var node = nodes.get(nodeId);
  if (!node) return;
  var panel = document.getElementById('notes-panel');
  document.getElementById('panel-title').textContent = node.label;
  document.getElementById('panel-type').textContent = node._type;

  var statusColor = STATUS_COLORS[node._status] || '#555';
  document.getElementById('panel-status').innerHTML =
    '<span style="display:inline-block;width:8px;height:8px;border-radius:50%;background:' +
    statusColor + '"></span> ' + node._status;
  document.getElementById('panel-status').dataset.nodeId = nodeId;

  document.getElementById('panel-notes').value = node._notes || '';
  document.getElementById('panel-meta').textContent =
    'Modified: ' + (node._modifiedAt || 'never') +
    (node._childCount > 0 ? ' | Children: ' + node._childCount : '');
  panel.classList.add('open');
}}

function closePanel() {{
  document.getElementById('notes-panel').classList.remove('open');
  selectedNodeId = null;
}}

function onNotesEdit() {{
  if (!selectedNodeId) return;
  var newNotes = document.getElementById('panel-notes').value;
  updateNodeData(selectedNodeId, {{ _notes: newNotes }});
  saveState();
}}

// ─── Status Dropdown ────────────────────────────────
function showStatusDropdownPanel() {{
  var el = document.getElementById('panel-status');
  var rect = el.getBoundingClientRect();
  showStatusDropdown(rect.left, rect.bottom + 4, el.dataset.nodeId);
}}

function showStatusDropdown(x, y, nodeId) {{
  var dd = document.getElementById('status-dropdown');
  var node = nodes.get(nodeId);
  var html = '';
  for (var s in STATUS_COLORS) {{
    var active = (node && node._status === s) ? ' active' : '';
    html += '<div class="status-option' + active + '" onclick="setNodeStatus(\\''+nodeId+'\\',\\''+s+'\\')">'+
            '<span class="dot" style="background:'+STATUS_COLORS[s]+'"></span>'+s+'</div>';
  }}
  dd.innerHTML = html;
  dd.style.left = x + 'px';
  dd.style.top = y + 'px';
  dd.style.display = 'block';
}}

function hideStatusDropdown() {{
  document.getElementById('status-dropdown').style.display = 'none';
}}

function setNodeStatus(nodeId, status) {{
  pushUndo({{ type: 'status', nodeId: nodeId, oldStatus: nodes.get(nodeId)._status }});
  var statusColor = STATUS_COLORS[status] || '#555';
  var node = nodes.get(nodeId);
  var colorObj = Object.assign({{}}, node.color);
  colorObj.border = statusColor;
  updateNodeData(nodeId, {{ _status: status, color: colorObj }});
  hideStatusDropdown();
  // Refresh panel if open
  if (selectedNodeId === nodeId) openPanel(nodeId);
  saveState();
}}

// ─── Node Data Update ───────────────────────────────
function updateNodeData(nodeId, updates) {{
  // Update vis.js dataset
  updates.id = nodeId;
  updates._modifiedAt = new Date().toISOString();
  nodes.update(updates);

  // Update source project data
  var proj = ALL_PROJECTS[currentProjectId];
  var node = proj.nodes.find(function(n) {{ return n.id === nodeId; }});
  if (node) {{
    for (var k in updates) {{ node[k] = updates[k]; }}
  }}
}}

// ─── Undo ───────────────────────────────────────────
function pushUndo(action) {{
  undoStack.push(action);
  if (undoStack.length > MAX_UNDO) undoStack.shift();
}}

function undo() {{
  if (undoStack.length === 0) return;
  var action = undoStack.pop();
  if (action.type === 'move') {{
    updateNodeData(action.nodeId, {{ x: action.oldX, y: action.oldY }});
    network.moveNode(action.nodeId, action.oldX, action.oldY);
  }} else if (action.type === 'status') {{
    setNodeStatus(action.nodeId, action.oldStatus);
    undoStack.pop(); // remove the undo entry that setNodeStatus just pushed
  }}
  saveState();
}}

document.addEventListener('keydown', function(e) {{
  if (e.ctrlKey && e.key === 'z') {{ e.preventDefault(); undo(); }}
}});

// ─── State Persistence ──────────────────────────────
function saveState() {{
  var state = {{
    projects: ALL_PROJECTS,
    currentProjectId: currentProjectId,
    savedAt: new Date().toISOString()
  }};
  localStorage.setItem('atlas-planning-state', JSON.stringify(state));
  // Also update hidden div for Claude Code to read
  var div = document.getElementById('atlas-state');
  if (div) div.textContent = JSON.stringify(state);
}}

function loadState() {{
  var saved = localStorage.getItem('atlas-planning-state');
  if (!saved) return false;
  try {{
    var state = JSON.parse(saved);
    var embeddedTime = '{now}';
    // If localStorage is newer than embedded data, use it
    if (state.savedAt && state.savedAt > embeddedTime) {{
      // Merge localStorage positions/status/notes into ALL_PROJECTS
      for (var pid in state.projects) {{
        if (!ALL_PROJECTS[pid]) continue;
        var savedProj = state.projects[pid];
        var liveProj = ALL_PROJECTS[pid];
        savedProj.nodes.forEach(function(sn) {{
          var ln = liveProj.nodes.find(function(n) {{ return n.id === sn.id; }});
          if (ln && sn._modifiedAt > (ln._modifiedAt || '')) {{
            ln.x = sn.x; ln.y = sn.y;
            ln._status = sn._status;
            ln._notes = sn._notes;
            ln._pinned = sn._pinned;
            ln._modifiedAt = sn._modifiedAt;
            // Update vis color for status
            var sc = STATUS_COLORS[sn._status] || '#555';
            if (ln.color) ln.color.border = sc;
          }}
        }});
      }}
      return true;
    }}
  }} catch(e) {{}}
  return false;
}}

// ─── Init ───────────────────────────────────────────
(function() {{
  loadState();
  populateProjectSelect();

  // Pick first active project
  var firstId = null;
  for (var pid in ALL_PROJECTS) {{
    if (ALL_PROJECTS[pid].status === 'active') {{ firstId = pid; break; }}
  }}
  if (firstId) {{
    document.getElementById('project-select').value = firstId;
    switchProject(firstId);
  }}
}})();
</script>

<!-- Hidden state div for Claude Code to read -->
<div id="atlas-state" style="display:none"></div>

<!-- ATLAS-PLANNING-CONTEXT
{json.dumps(context_block)}
ATLAS-PLANNING-CONTEXT -->

</body>
</html>"""
    return html


def deploy(html_path):
    """Deploy via FTP to gretorp.com/plan/index.html"""
    cmd = [
        "curl", "-T", html_path,
        f"ftp://{FTP_HOST}{FTP_REMOTE}",
        "--user", f"{FTP_USER}:{FTP_PASS}",
        "--ftp-create-dirs",
        "-s", "-S"  # silent but show errors
    ]
    print(f"Deploying to ftp://{FTP_HOST}{FTP_REMOTE}...")
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode == 0:
        print("Deploy successful! Live at https://gretorp.com/plan/")
    else:
        print(f"Deploy failed: {result.stderr}")
        sys.exit(1)


def main():
    do_deploy = "--deploy" in sys.argv
    do_open = "--open" in sys.argv

    # Load data
    data = load_projects()
    print(f"Loaded {len(data['projects'])} projects")
    for p in data["projects"]:
        topo = "?"
        # Quick topology detection for logging
        G = nx.DiGraph()
        top = [n for n in p["nodes"] if not n.get("parent")]
        for n in top:
            G.add_node(n["id"])
        nids = {n["id"] for n in top}
        for e in p["edges"]:
            if e["from"] in nids and e["to"] in nids:
                G.add_edge(e["from"], e["to"])
        topo = detect_topology(G)
        print(f"  {p['name']}: {len(p['nodes'])} nodes, {len(p['edges'])} edges (topology: {topo})")

        # Compute smart layout
        compute_layout(p)

    # Generate HTML
    html = generate_html(data)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Generated: {OUTPUT_PATH} ({len(html):,} bytes)")

    # Deploy
    if do_deploy:
        deploy(OUTPUT_PATH)

    # Open in browser
    if do_open:
        import webbrowser
        webbrowser.open(f"file:///{OUTPUT_PATH.replace(os.sep, '/')}")
        print("Opened in browser")


if __name__ == "__main__":
    main()
