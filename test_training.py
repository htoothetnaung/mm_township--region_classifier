#!/usr/bin/env python3
"""Quick test of the training script"""
import sys
import os

# Add current directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train_scrdr_township import (
    TownshipSCRDR, TownshipFeatureExtractor, 
    load_nrc_data, evaluate_model, REGION_NAMES
)
from sklearn.model_selection import train_test_split
import pandas as pd

RANDOM_SEED = 42

print("=" * 70)
print("TEST: Myanmar Township → Region SCRDR Classifier")
print("=" * 70)

# Load data
print("\n[1/4] Loading NRC data...")
df = load_nrc_data('nrc_codes_unicode.json')
print(f"  Loaded {len(df)} townships from {df['region_code'].nunique()} regions")

# Extract features
print("\n[2/4] Extracting features...")
extractor = TownshipFeatureExtractor()

feature_rows = []
for _, row in df.iterrows():
    features = extractor.extract_features(row['name'])
    features['region_code'] = row['region_code']
    feature_rows.append(features)

feature_df = pd.DataFrame(feature_rows)
print(f"  Extracted {len(feature_df)} feature vectors")

# Split data
print("\n[3/4] Splitting data...")
train_df, test_df = train_test_split(
    feature_df,
    test_size=0.2,
    random_state=RANDOM_SEED,
    stratify=feature_df['region_code']
)
print(f"  Train: {len(train_df)}, Test: {len(test_df)}")

# Train model
print("\n[4/4] Training SCRDR model...")
model = TownshipSCRDR()
model.train(train_df, verbose=True)

# Evaluate
print("\n" + "=" * 70)
print("EVALUATION RESULTS")
print("=" * 70)

results = evaluate_model(model, test_df)
print(f"\nOverall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.1f}%)")

print("\nPer-Region Accuracy:")
for region in sorted(results['region_accuracy'].keys(), key=int):
    acc = results['region_accuracy'][region]
    name = REGION_NAMES.get(region, '')
    print(f"  Region {region:>2} ({name:<20}): {acc:.1%}")

print("\nClassification Report:")
print(results['classification_report'])

# Test single prediction
print("\n" + "=" * 70)
print("SAMPLE PREDICTIONS")
print("=" * 70)

test_cases = [
    "မြစ်ကြီးနား",
    "တမူး",
    "ဗိုလ်တထောင်",
    "မန္တလေး",
    "စစ်ကိုင်း",
]

for township in test_cases:
    features = extractor.extract_features(township)
    region, node = model.classify(features)
    name = REGION_NAMES.get(region, '')
    print(f"  '{township}' → Region {region} ({name})")

print("\n" + "=" * 70)
print("Test complete!")
print("=" * 70)
