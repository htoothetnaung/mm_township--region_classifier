#!/usr/bin/env python3
"""
Visualize the township Auto-SCRDR-style rule tree.

This script creates presentation-friendly diagrams that explain the model as:

    Automatic SCRDR-inspired multi-class rule classifier

It is not Interactive RDR because rules are induced automatically from data.
It is not MCRDR because the classifier returns one final region conclusion.

Usage:
    python visualize_scrdr_tree.py
    python visualize_scrdr_tree.py --township "ရွှေတောင်"
    python visualize_scrdr_tree.py --max-depth 4 --max-nodes 45

Outputs are written to:
    scrdr_tree_visuals/
"""

import argparse
import math
import os
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

from train_scrdr_township import REGION_NAMES, TownshipFeatureExtractor


DEFAULT_TOWNSHIP = "မြစ်ကြီးနား"


def configure_fonts():
    """Use a Myanmar-capable font when it is available on Windows."""
    candidates = [
        Path(r'C:\Windows\Fonts\mmrtext.ttf'),
        Path(r'C:\Windows\Fonts\mmrtextb.ttf'),
        Path(r'C:\Windows\Fonts\Padauk-Regular.ttf'),
        Path(r'C:\Windows\Fonts\NotoSansMyanmar-Regular.ttf'),
    ]
    for font_path in candidates:
        if font_path.exists():
            font_manager.fontManager.addfont(str(font_path))
            font_name = font_manager.FontProperties(fname=str(font_path)).get_name()
            plt.rcParams['font.family'] = font_name
            return font_name
    return plt.rcParams.get('font.family', ['DejaVu Sans'])[0]


def condition_to_text(condition):
    if condition is None:
        return "DEFAULT RULE"

    col = condition.get('col', '?')
    op = condition.get('op', '==')
    val = condition.get('val', '')
    val = str(val)

    if len(val) > 16:
        val = val[:15] + "..."

    return f"{col} {op} {val}"


def node_title(node):
    region = str(node.conclusion)
    region_name = REGION_NAMES.get(region, 'Unknown')
    return f"Region {region}\n{region_name}"


def node_label(node, node_id=None):
    prefix = f"Node {node_id}\n" if node_id is not None else ""
    return (
        f"{prefix}"
        f"{condition_to_text(node.condition)}\n"
        f"Conclusion: {node_title(node)}"
    )


def iter_limited_tree(root, max_depth, max_nodes):
    """Return nodes and edges from the top of the tree."""
    nodes = []
    edges = []
    queue = [(root, None, None, 0)]
    seen = 0

    while queue and seen < max_nodes:
        node, parent_id, edge_label, depth = queue.pop(0)
        if node is None or depth > max_depth:
            continue

        node_id = len(nodes)
        nodes.append({
            'id': node_id,
            'node': node,
            'depth': depth,
        })

        if parent_id is not None:
            edges.append((parent_id, node_id, edge_label))

        seen += 1
        if depth < max_depth:
            queue.append((node.if_true, node_id, 'TRUE', depth + 1))
            queue.append((node.if_false, node_id, 'FALSE', depth + 1))

    return nodes, edges


def prediction_path(root, features):
    """Return the exact nodes followed by the classifier."""
    path = []
    curr = root

    while curr is not None:
        result = curr.evaluate(features)
        path.append({
            'node': curr,
            'result': result,
        })
        curr = curr.if_true if result else curr.if_false

    return path


def compute_tree_positions(nodes):
    """Assign simple hierarchical positions for a compact tree drawing."""
    by_depth = {}
    for item in nodes:
        by_depth.setdefault(item['depth'], []).append(item)

    positions = {}
    max_depth = max(by_depth.keys()) if by_depth else 0

    for depth, level_nodes in by_depth.items():
        n = len(level_nodes)
        y = max_depth - depth
        for idx, item in enumerate(level_nodes):
            if n == 1:
                x = 0.5
            else:
                x = (idx + 1) / (n + 1)
            positions[item['id']] = (x, y)

    return positions


def draw_tree(nodes, edges, output_path, title, highlighted_ids=None):
    highlighted_ids = highlighted_ids or set()
    positions = compute_tree_positions(nodes)
    max_depth = max((item['depth'] for item in nodes), default=0)
    width = max(12, min(22, 2 + len(nodes) * 0.35))
    height = max(7, 2 + max_depth * 2.0)

    fig, ax = plt.subplots(figsize=(width, height))
    ax.axis('off')
    ax.set_title(title, fontsize=16, weight='bold', pad=20)

    subtitle = (
        "Binary rule traversal, multi-class region conclusions | "
        "Rules are automatically induced, not interactively added"
    )
    ax.text(0.5, 1.02, subtitle, transform=ax.transAxes, ha='center',
            va='bottom', fontsize=10, color='#555555')

    for parent_id, child_id, edge_label in edges:
        x1, y1 = positions[parent_id]
        x2, y2 = positions[child_id]
        ax.plot([x1, x2], [y1 - 0.08, y2 + 0.08], color='#777777',
                linewidth=1.2, zorder=1)
        mid_x = (x1 + x2) / 2
        mid_y = (y1 + y2) / 2
        ax.text(mid_x, mid_y, edge_label, fontsize=8, color='#444444',
                bbox={'boxstyle': 'round,pad=0.2', 'fc': 'white', 'ec': '#dddddd'})

    for item in nodes:
        node_id = item['id']
        node = item['node']
        x, y = positions[node_id]
        is_highlighted = node_id in highlighted_ids

        face = '#fff2cc' if is_highlighted else '#eaf3ff'
        edge = '#c88700' if is_highlighted else '#2f6f8f'
        lw = 2.4 if is_highlighted else 1.2

        box_width = 0.22
        box_height = 0.34
        patch = FancyBboxPatch(
            (x - box_width / 2, y - box_height / 2),
            box_width,
            box_height,
            boxstyle='round,pad=0.02,rounding_size=0.025',
            linewidth=lw,
            edgecolor=edge,
            facecolor=face,
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x, y, node_label(node, node_id), ha='center', va='center',
                fontsize=7.4, zorder=3)

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.7, max_depth + 0.8)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def write_dot(nodes, edges, output_path, highlighted_ids=None):
    highlighted_ids = highlighted_ids or set()
    lines = [
        'digraph SCRDRTree {',
        '  graph [rankdir=TB, bgcolor="white", label="Auto-SCRDR-style multi-class rule tree", labelloc=t, fontsize=18];',
        '  node [shape=box, style="rounded,filled", fontname="Arial", fontsize=10];',
        '  edge [fontname="Arial", fontsize=9];',
    ]

    for item in nodes:
        node_id = item['id']
        label = node_label(item['node'], node_id).replace('"', '\\"')
        fill = '#fff2cc' if node_id in highlighted_ids else '#eaf3ff'
        color = '#c88700' if node_id in highlighted_ids else '#2f6f8f'
        lines.append(f'  n{node_id} [label="{label}", fillcolor="{fill}", color="{color}"];')

    for parent_id, child_id, edge_label in edges:
        lines.append(f'  n{parent_id} -> n{child_id} [label="{edge_label}"];')

    lines.append('}')
    output_path.write_text('\n'.join(lines), encoding='utf-8')


def draw_prediction_path(path, output_path, township_name):
    nodes = [{'id': idx, 'node': item['node'], 'depth': idx} for idx, item in enumerate(path)]
    edges = []
    for idx in range(len(path) - 1):
        edges.append((idx, idx + 1, 'TRUE' if path[idx]['result'] else 'FALSE'))

    # Draw this as a vertical chain for readability.
    height = max(8, 1.35 * len(nodes))
    fig, ax = plt.subplots(figsize=(13, height))
    ax.axis('off')
    ax.set_title(
        f"Prediction Path for: {township_name}",
        fontsize=16,
        weight='bold',
        pad=20,
    )
    ax.text(
        0.5,
        1.01,
        "The final prediction is the conclusion of the last satisfied SCRDR node.",
        transform=ax.transAxes,
        ha='center',
        va='bottom',
        fontsize=10,
        color='#555555',
    )

    x = 0.5
    for idx, item in enumerate(nodes):
        y = len(nodes) - idx - 1
        node = item['node']
        patch = FancyBboxPatch(
            (x - 0.32, y - 0.25),
            0.64,
            0.5,
            boxstyle='round,pad=0.025,rounding_size=0.025',
            linewidth=2 if idx == len(nodes) - 1 else 1.2,
            edgecolor='#137333' if idx == len(nodes) - 1 else '#2f6f8f',
            facecolor='#dff2df' if idx == len(nodes) - 1 else '#eaf3ff',
            zorder=2,
        )
        ax.add_patch(patch)
        ax.text(x, y, node_label(node, idx), ha='center', va='center',
                fontsize=8.5, zorder=3)

        if idx < len(nodes) - 1:
            edge_label = 'TRUE' if path[idx]['result'] else 'FALSE'
            ax.plot([x, x], [y - 0.28, y - 0.72], color='#777777', linewidth=1.2)
            ax.text(x + 0.04, y - 0.5, edge_label, fontsize=8, color='#444444')

    final_region = str(nodes[-1]['node'].conclusion)
    final_name = REGION_NAMES.get(final_region, 'Unknown')
    ax.text(
        0.5,
        -0.65,
        f"Final output: Region {final_region} ({final_name})",
        ha='center',
        va='center',
        fontsize=13,
        weight='bold',
        color='#137333',
    )

    ax.set_xlim(0, 1)
    ax.set_ylim(-1.1, len(nodes) - 0.4)
    fig.tight_layout()
    fig.savefig(output_path, dpi=220, bbox_inches='tight')
    plt.close(fig)


def load_model(path):
    with open(path, 'rb') as file:
        data = pickle.load(file)
    return data['root']


def main():
    parser = argparse.ArgumentParser(description='Visualize SCRDR township model')
    parser.add_argument('--model', default='scrdr_township_model.pkl', help='Model pickle file')
    parser.add_argument('--output-dir', default='scrdr_tree_visuals', help='Output directory')
    parser.add_argument('--max-depth', type=int, default=4, help='Maximum depth for overview tree')
    parser.add_argument('--max-nodes', type=int, default=45, help='Maximum nodes for overview tree')
    parser.add_argument('--township', default=DEFAULT_TOWNSHIP, help='Township name for prediction path')
    args = parser.parse_args()
    font_name = configure_fonts()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    root = load_model(args.model)

    overview_nodes, overview_edges = iter_limited_tree(root, args.max_depth, args.max_nodes)
    overview_png = output_dir / '01_scrdr_tree_overview.png'
    overview_dot = output_dir / '01_scrdr_tree_overview.dot'
    draw_tree(
        overview_nodes,
        overview_edges,
        overview_png,
        'Auto-SCRDR-Style Multi-Class Rule Tree Overview',
    )
    write_dot(overview_nodes, overview_edges, overview_dot)

    extractor = TownshipFeatureExtractor()
    features = extractor.extract_features(args.township)
    path = prediction_path(root, features)
    path_png = output_dir / '02_scrdr_prediction_path.png'
    draw_prediction_path(path, path_png, args.township)

    path_nodes = [{'id': idx, 'node': item['node'], 'depth': idx} for idx, item in enumerate(path)]
    path_edges = [(idx, idx + 1, 'TRUE' if path[idx]['result'] else 'FALSE')
                  for idx in range(len(path) - 1)]
    path_dot = output_dir / '02_scrdr_prediction_path.dot'
    write_dot(path_nodes, path_edges, path_dot, highlighted_ids={len(path_nodes) - 1})

    architecture_md = output_dir / 'SCRDR_ARCHITECTURE_NOTE.md'
    architecture_md.write_text(
        """# Model Architecture Note

Best description:

**Automatic SCRDR-inspired multi-class rule classifier**

This implementation is not Interactive RDR because no human expert manually adds exception rules during prediction. Instead, the training script automatically induces rules from data using feature splits and Gini impurity reduction.

It is closer to SCRDR than MCRDR because each input returns one final conclusion:

```text
township name -> one NRC region code
```

The traversal is binary:

```text
condition true  -> if_true branch
condition false -> if_false branch
```

But the conclusion stored at each node is multi-class:

```text
Region 1, Region 2, ..., Region 14
```

So the key defense is:

```text
Binary rule condition does not mean binary classification output.
```
""",
        encoding='utf-8',
    )

    final_region = str(path[-1]['node'].conclusion)
    print('=' * 70)
    print('SCRDR Tree Visualization Complete')
    print('=' * 70)
    print(f'Model: {Path(args.model).resolve()}')
    print(f'Output directory: {output_dir.resolve()}')
    print(f'Chart font: {font_name}')
    print(f'Prediction path township: {args.township}')
    print(f'Final path prediction: Region {final_region} ({REGION_NAMES.get(final_region, "Unknown")})')
    print('\nGenerated files:')
    for path_out in [overview_png, overview_dot, path_png, path_dot, architecture_md]:
        print(f'  - {path_out}')


if __name__ == '__main__':
    main()
