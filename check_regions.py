#!/usr/bin/env python3
"""Check region codes in NRC data"""
import json

with open('nrc_codes_unicode.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

regions = {}
region_counts = {}

for item in data:
    code = item.get('code_roman', {}).get('C', '')
    if '/' in code:
        region = code.split('/')[0]
        name = item.get('names', [''])[0]
        
        if region not in regions:
            regions[region] = []
            region_counts[region] = 0
        region_counts[region] += 1
        if len(regions[region]) < 5:
            regions[region].append(name)

print("=" * 70)
print("REGION CODES IN NRC DATA")
print("=" * 70)

for r in sorted(regions.keys(), key=lambda x: int(x) if x.isdigit() else 999):
    print(f"\nRegion {r}: {region_counts[r]} townships")
    print(f"  Examples: {', '.join(regions[r])}")
