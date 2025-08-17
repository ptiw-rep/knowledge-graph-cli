from pyvis.network import Network
from typing import List
import logging

logger = logging.getLogger(__name__)

NODE_COLOR_MAP = {
    "Person": "#FFB347",
    "Organization": "#87CEEB",
    "Location": "#90EE90",
    "Concept": "#DA70D6",
    "Event": "#FF6F61",
    "Default": "#D3D3D3"
}

def truncate_label(label: str, max_len: int = 30) -> str:
    return label if len(label) <= max_len else label[:max_len] + "..."

def visualize_graph(graph_documents) -> Network:
    """
    Visualize graph documents using PyVis.
    Safely extracts node and edge data to avoid serialization issues.
    """
    net = Network(
        height="900px",
        width="100%",
        directed=True,
        bgcolor="#1e1e1e",
        font_color="white",
        notebook=False,
        filter_menu=True,
        cdn_resources="remote",
    )

    if not graph_documents:
        logger.warning("No graph documents to visualize.")
        return net

    doc = graph_documents[0]

    # --- Step 1: Build node map using only string IDs ---
    nodes = {}
    for node in doc.nodes:
        # Safely extract ID and type
        node_id = str(node.id) if node.id is not None else "Unknown"
        node_type = getattr(node, "type", "Default") or "Default"
        node_type = str(node_type) if node_type else "Default"

        # Ensure unique ID
        if node_id in nodes:
            suffix = 1
            new_id = f"{node_id}_{suffix}"
            while new_id in nodes:
                suffix += 1
                new_id = f"{node_id}_{suffix}"
            node_id = new_id

        nodes[node_id] = node_type

    if not nodes:
        logger.warning("No valid nodes to display.")
        return net

    # --- Step 2: Add nodes ---
    for node_id, node_type in nodes.items():
        color = NODE_COLOR_MAP.get(node_type, NODE_COLOR_MAP["Default"])
        net.add_node(
            node_id,
            label=truncate_label(node_id),
            title=f"<b>ID:</b> {node_id}<br><b>Type:</b> {node_type}",
            color=color,
            shape="dot",
            size=35,
            font={"size": 20, "color": "white"},
            group=node_type,
        )

    # --- Step 3: Add edges using only string IDs ---
    added_edges = set()  # Prevent duplicate edges
    for rel in doc.relationships:
        try:
            # Extract only the ID — avoid touching the Node object deeply
            source_id = str(getattr(rel.source, "id", None)) if rel.source else None
            target_id = str(getattr(rel.target, "id", None)) if rel.target else None
            rel_type = str(rel.type) if rel.type else "RELATED"

            if source_id is None or target_id is None:
                logger.debug(f"Skipping edge with None ID: {rel_type}")
                continue

            # Skip self-loops (optional, but clean)
            if source_id == target_id:
                logger.debug(f"Skipping self-loop: {source_id} --({rel_type})-> {target_id}")
                continue

            # Normalize and dedup
            edge_key = (source_id, target_id, rel_type)
            if edge_key in added_edges:
                continue
            added_edges.add(edge_key)

            # Only add if both nodes exist in the graph
            if source_id in nodes and target_id in nodes:
                net.add_edge(
                    source_id,
                    target_id,
                    label=rel_type.title(),
                    font={"color": "#ffffff", "size": 14, "face": "arial"},
                    arrows="to",
                    color="#999999",
                    smooth={"enabled": True, "type": "dynamic"},
                )
            else:
                logger.debug(f"Edge references missing node: {source_id} -> {target_id}")

        except Exception as e:
            logger.debug(f"Failed to process relationship: {e}")
            continue

    # --- Physics ---
    net.set_options(
        """
    {
      "nodes": {
        "borderWidth": 2,
        "borderWidthSelected": 4
      },
      "edges": {
        "color": {
          "color": "#999999",
          "highlight": "#ffffff"
        },
        "font": {
          "size": 14
        },
        "arrows": {
          "to": {
            "enabled": true,
            "scaleFactor": 0.8
          }
        },
        "smooth": {
          "enabled": true,
          "type": "dynamic"
        }
      },
      "physics": {
        "enabled": true,
        "repulsion": {
          "nodeDistance": 150,
          "centralGravity": 0.1,
          "springLength": 200,
          "springConstant": 0.05
        },
        "solver": "forceAtlas2Based",
        "stabilization": {
          "iterations": 100
        },
        "timestep": 0.35
      },
      "interaction": {
        "hover": true,
        "tooltipDelay": 0
      }
    }
    """
    )

    return net