#!/usr/bin/env python3
"""Analyze actual region codes from NRC JSON data"""
import json

with open('nrc_codes_unicode.json', 'r', encoding='utf-8') as f:
    data = json.load(f)

# Collect all unique regions and their townships
regions = {}
for item in data:
    code_roman = item.get('code_roman', {}).get('C', '')
    if '/' in code_roman:
        region = code_roman.split('/')[0]
        name = item.get('names', [''])[0]
        
        if region not in regions:
            regions[region] = []
        regions[region].append(name)

# Print all regions with counts and samples
print("=" * 80)
print("ACTUAL NRC REGION CODES FROM DATA")
print("=" * 80)

sorted_regions = sorted(regions.keys(), key=lambda x: int(x) if x.isdigit() else 999)

for region in sorted_regions:
    townships = regions[region]
    print(f"\n🔹 Region {region}: {len(townships)} townships")
    print(f"   Sample townships: {', '.join(townships[:8])}")
    if len(townships) > 8:
        print(f"   ... and {len(townships) - 8} more")

print("\n" + "=" * 80)
print(f"Total regions found: {len(regions)}")
print("=" * 80)

# Common knowledge mapping (for reference)
print("\n📋 PROBABLE REGION MAPPING (verify with PDF):")
known_mappings = {
    "1": "Kachin State",
    "2": "Kayah State", 
    "3": "Kayin State",
    "4": "Chin State",
    "5": "Sagaing Region",
    "6": "Tanintharyi Region",
    "7": "Bago Region (East)",
    "8": "Bago Region (West)",
    "9": "Magway Region",
    "10": "Mandalay Region",
    "11": "Mon State",
    "12": "Yangon Region",  # <-- CORRECT!
    "13": "Shan State (South)",
    "14": "Shan State (North/East)",
}

for r in sorted_regions:
    mapping = known_mappings.get(r, "Unknown")
    print(f"   Region {r:>2} = {mapping}")
