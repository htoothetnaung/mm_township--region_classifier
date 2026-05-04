#!/usr/bin/env python3
import pickle
import sys

# Load model
with open('scrdr_township_model.pkl', 'rb') as f:
    data = pickle.load(f)

root = data['root']

# Count nodes
def count_nodes(node):
    if node is None:
        return 0
    return 1 + count_nodes(node.if_true) + count_nodes(node.if_false)

# Collect all conclusions
def get_conclusions(node, s=None):
    if s is None:
        s = set()
    if node is None:
        return s
    if node.conclusion:
        s.add(node.conclusion)
    get_conclusions(node.if_true, s)
    get_conclusions(node.if_false, s)
    return s

node_count = count_nodes(root)
conclusions = get_conclusions(root)

with open('test_results.txt', 'w') as f:
    f.write(f"Total nodes: {node_count}\n")
    f.write(f"Regions covered: {sorted(conclusions)}\n")
    f.write(f"Number of regions: {len(conclusions)}\n")

print("Done - check test_results.txt")
