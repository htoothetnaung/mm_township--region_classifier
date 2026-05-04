#!/usr/bin/env python3
"""Verify the trained model and save results to file"""
import sys
import pickle
import json

# Load the model
with open('scrdr_township_model.pkl', 'rb') as f:
    model_data = pickle.load(f)

# Count nodes
def count_nodes(node):
    if node is None:
        return 0
    return 1 + count_nodes(node.if_true) + count_nodes(node.if_false)

node_count = count_nodes(model_data['root'])

# Collect all conclusions
def collect_conclusions(node, conclusions=None):
    if conclusions is None:
        conclusions = set()
    if node is None:
        return conclusions
    if node.conclusion:
        conclusions.add(node.conclusion)
    collect_conclusions(node.if_true, conclusions)
    collect_conclusions(node.if_false, conclusions)
    return conclusions

conclusions = collect_conclusions(model_data['root'])

# Load NRC data to check
with open('nrc_codes_unicode.json', 'r', encoding='utf-8') as f:
    nrc_data = json.load(f)

region_counts = {}
for item in nrc_data:
    code_roman = item.get('code_roman', {}).get('C', '')
    if '/' in code_roman:
        region = code_roman.split('/')[0]
        region_counts[region] = region_counts.get(region, 0) + 1

# Save results
with open('verification_results.txt', 'w', encoding='utf-8') as f:
    f.write("=" * 70 + "\n")
    f.write("MODEL VERIFICATION RESULTS\n")
    f.write("=" * 70 + "\n\n")
    
    f.write(f"Total nodes in SCRDR tree: {node_count}\n")
    f.write(f"Regions covered by model: {sorted(conclusions)}\n")
    f.write(f"Number of unique regions: {len(conclusions)}\n\n")
    
    f.write("Region distribution in training data:\n")
    for region in sorted(region_counts.keys(), key=int):
        f.write(f"  Region {region}: {region_counts[region]} townships\n")
    
    f.write("\n" + "=" * 70 + "\n")
    f.write("Tree structure (first few levels):\n")
    f.write("=" * 70 + "\n\n")
    
    def print_tree(node, depth=0, f=f):
        if node is None:
            return
        indent = "  " * depth
        if node.condition:
            cond = f"{node.condition['col']} {node.condition['op']} {node.condition['val']}"
            f.write(f"{indent}IF [{cond}] → Region {node.conclusion}\n")
        else:
            f.write(f"{indent}[DEFAULT] → Region {node.conclusion}\n")
        if node.if_true:
            f.write(f"{indent}  if_true:\n")
            print_tree(node.if_true, depth + 2, f)
        if node.if_false:
            f.write(f"{indent}  if_false:\n")
            print_tree(node.if_false, depth + 2, f)
    
    print_tree(model_data['root'], f=f)
    
    f.write("\n" + "=" * 70 + "\n")
    f.write("Verification complete!\n")
    f.write("=" * 70 + "\n")

print(f"✓ Model verification complete")
print(f"  - Tree has {node_count} nodes")
print(f"  - Covers {len(conclusions)} regions")
print(f"  - Results saved to verification_results.txt")
