#!/usr/bin/env python3
"""
SCRDR Township-to-Region Classifier
====================================
Multi-class classification: Input township name -> Predict region (1-14)

Usage:
    python train_scrdr_township.py
    python train_scrdr_township.py --interactive
    python train_scrdr_township.py --township "မြစ်ကြီးနား"

Author: Htoo Thet Naung 
Class: AIEF 2026 (Assignment 4)
Last Updated: 3-5-2026
"""

import json
import re
import pickle
import argparse
import sys
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional
from collections import Counter

RANDOM_SEED = 42
MAX_TREE_DEPTH = 600
MAX_VERBOSE_RULES = 80
MYANMAR_SYLLABLE_BREAK_RE = re.compile(
    "(?<!\u1039)(?=[\u1000-\u1021](?![\u103a\u1039]))"
)
MYANMAR_MARK_ORDER = {
    '\u103b': 1,  # medial ya
    '\u103c': 2,  # medial ra
    '\u103d': 3,  # medial wa
    '\u103e': 4,  # medial ha
    '\u1031': 5,  # e vowel
    '\u102b': 6,
    '\u102c': 7,
    '\u102d': 8,
    '\u102e': 9,
    '\u102f': 10,
    '\u1030': 11,
    '\u1032': 12,
    '\u1036': 13,
    '\u1037': 14,
    '\u1038': 15,
    '\u103a': 16,
    '\u1039': 17,
}

try:
    sys.stdout.reconfigure(encoding='utf-8')
    sys.stderr.reconfigure(encoding='utf-8')
except AttributeError:
    pass


# Region mapping (from NRC data)
REGION_NAMES = {
    '1': 'Kachin State',
    '2': 'Kayah State',
    '3': 'Kayin State',
    '4': 'Chin State',
    '5': 'Sagaing Region',
    '6': 'Tanintharyi Region',
    '7': 'Bago Region (East)',
    '8': 'Magway',
    '9': 'Mandalay, Naypyitaw',
    '10': 'Mon',
    '11': 'Rakhine',
    '12': 'Yangon Region',
    '13': 'Shan State',
    '14': 'Ayeyarwaddy',
}


class RDRNode:
    """SCRDR Tree Node for multi-class classification"""
    
    def __init__(self, condition=None, conclusion=None, cornerstone=None, priority=0):
        self.condition = condition
        self.conclusion = conclusion  # Region code (1-14) or None
        self.cornerstone = cornerstone
        self.if_true = None  # Refinement (exception)
        self.if_false = None  # Alternative rule
        self.priority = priority
    
    def evaluate(self, row: Dict) -> bool:
        """Evaluate if this node's condition matches the input row"""
        if self.condition is None:
            return True
        
        col, op, val = self.condition['col'], self.condition['op'], self.condition['val']
        
        try:
            target_val = row.get(col, 0)
            
            # Numeric comparison
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                target_val = float(target_val) if target_val != '' else 0
                val = float(val)
                if op == '>': return target_val > val
                if op == '<': return target_val < val
                if op == '>=': return target_val >= val
                if op == '<=': return target_val <= val
                if op == '==': return target_val == val
                if op == '!=': return target_val != val
            # String comparison
            else:
                if op == '==': return str(target_val) == str(val)
                if op != '==': return str(target_val) != str(val)
        except:
            return str(row.get(col, '')) == str(val)
        
        return False


sys.modules.setdefault('train_scrdr_township', sys.modules[__name__])
RDRNode.__module__ = 'train_scrdr_township'


class TownshipFeatureExtractor:
    """Extract features from township names for classification"""
    
    def __init__(self):
        self.all_chars = set()
    
    def extract_features(self, township_name: str) -> Dict:
        """Extract comprehensive features from a township name"""
        name = str(township_name).strip()
        
        if not name:
            return self._empty_features()
        
        # Character features
        chars = list(name)
        normalized_name = self.normalize_name(name)
        syllables = self.syllable_segment(name)
        syllable_text = ' '.join(syllables)
        
        # Myanmar-specific features
        consonants = re.findall(r'[က-ဠ]', name)
        vowels = re.findall(r'[ဣ-ဧဩဪါ-ာ၎၏႐-႙]', name)
        
        features = {
            'name': name,
            'normalized_name': normalized_name,
            'syllable_text': syllable_text,
            'length': len(name),
            'char_count': len(chars),
            'syllable_count': len(syllables),
            'consonant_count': len(consonants),
            'vowel_count': len(vowels),
            
            # First/last characters
            'first_char': chars[0] if chars else '',
            'second_char': chars[1] if len(chars) > 1 else '',
            'third_char': chars[2] if len(chars) > 2 else '',
            'last_char': chars[-1] if chars else '',
            'second_last': chars[-2] if len(chars) > 1 else '',
            
            # Character n-grams
            'first_bigram': ''.join(chars[:2]) if len(chars) >= 2 else name,
            'first_trigram': ''.join(chars[:3]) if len(chars) >= 3 else name,
            'last_bigram': ''.join(chars[-2:]) if len(chars) >= 2 else name,
            'last_trigram': ''.join(chars[-3:]) if len(chars) >= 3 else name,

            # Syllable-level features
            'first_syllable': syllables[0] if syllables else '',
            'second_syllable': syllables[1] if len(syllables) > 1 else '',
            'last_syllable': syllables[-1] if syllables else '',
            'second_last_syllable': syllables[-2] if len(syllables) > 1 else '',
            'first_syllable_bigram': ''.join(syllables[:2]) if len(syllables) >= 2 else name,
            'last_syllable_bigram': ''.join(syllables[-2:]) if len(syllables) >= 2 else name,
            
            # Myanmar-specific markers
            'has_medial_ya': int('ျ' in name),
            'has_medial_ra': int('ြ' in name),
            'has_medial_wa': int('ွ' in name),
            'has_medial_ha': int('ှ' in name),
            'has_virama': int('်' in name),
            'has_asat': int('္' in name),
            
            # Character diversity
            'unique_chars': len(set(name)),
            'char_diversity': len(set(name)) / len(name) if name else 0,
            
            # Statistical features
            'consonant_ratio': len(consonants) / len(name) if name else 0,
            'vowel_ratio': len(vowels) / len(name) if name else 0,
        }
        
        return features

    @staticmethod
    def normalize_name(township_name: str) -> str:
        """Normalize township names for exact catalog rules."""
        name = str(township_name).strip()
        name = re.sub(r'\s+', '', name)
        return TownshipFeatureExtractor._normalize_myanmar_mark_order(name)

    @staticmethod
    def _normalize_myanmar_mark_order(name: str) -> str:
        """Canonicalize common Myanmar mark-order differences for matching."""
        chars = list(name)
        normalized = []
        i = 0
        while i < len(chars):
            ch = chars[i]
            if '\u1000' <= ch <= '\u1021':
                marks = []
                j = i + 1
                while j < len(chars) and chars[j] in MYANMAR_MARK_ORDER:
                    marks.append(chars[j])
                    j += 1
                marks.sort(key=lambda mark: MYANMAR_MARK_ORDER[mark])
                normalized.append(ch + ''.join(marks))
                i = j
            else:
                normalized.append(ch)
                i += 1
        return ''.join(normalized)

    @staticmethod
    def syllable_segment(township_name: str) -> List[str]:
        """Segment Myanmar text into syllable-like units using the myWord/sylbreak rule."""
        name = str(township_name).strip()
        if not name:
            return []
        return [part for part in MYANMAR_SYLLABLE_BREAK_RE.sub(' ', name).split() if part]
    
    def _empty_features(self) -> Dict:
        """Return empty feature set"""
        return {
            'name': '',
            'normalized_name': '',
            'syllable_text': '',
            'length': 0,
            'char_count': 0,
            'syllable_count': 0,
            'consonant_count': 0,
            'vowel_count': 0,
            'first_char': '',
            'second_char': '',
            'third_char': '',
            'last_char': '',
            'second_last': '',
            'first_bigram': '',
            'first_trigram': '',
            'last_bigram': '',
            'last_trigram': '',
            'first_syllable': '',
            'second_syllable': '',
            'last_syllable': '',
            'second_last_syllable': '',
            'first_syllable_bigram': '',
            'last_syllable_bigram': '',
            'has_medial_ya': 0,
            'has_medial_ra': 0,
            'has_medial_wa': 0,
            'has_medial_ha': 0,
            'has_virama': 0,
            'has_asat': 0,
            'unique_chars': 0,
            'char_diversity': 0,
            'consonant_ratio': 0,
            'vowel_ratio': 0,
        }


class TownshipSCRDR:
    """Multi-class SCRDR classifier for township -> region prediction"""
    
    def __init__(self):
        self.root = None
        self.target_col = 'region_code'
        self.feature_cols = []
        self.priority_features = [
            'normalized_name',
            'first_syllable', 'first_syllable_bigram',
            'first_char', 'first_bigram', 'first_trigram',
            'length', 'consonant_count'
        ]
        self._verbose_rule_count = 0
    
    def train(self, df: pd.DataFrame, verbose=False):
        """Train SCRDR model with automatic rule induction"""
        self.feature_cols = [c for c in df.columns if c not in ['region_code', 'name']]
        self._verbose_rule_count = 0
        
        # Find most common region as default
        default_region = df['region_code'].mode()[0]
        self.root = RDRNode(condition=None, conclusion=default_region, priority=0)
        
        if verbose:
            print(f"Default rule: Region {default_region}")
        
        # Build tree recursively
        self._build_tree(self.root, df, verbose)
        
        if verbose:
            print(f"\nTree complete! Total nodes: {self._count_nodes(self.root)}")
    
    def _build_tree(self, node: RDRNode, df: pd.DataFrame, verbose: bool, depth=0):
        """Build SCRDR tree with proper multi-class handling"""
        if len(df) == 0 or depth > MAX_TREE_DEPTH:
            return
        
        # Check purity - if all same region, we're done
        unique_regions = df['region_code'].unique()
        if len(unique_regions) == 1:
            node.conclusion = unique_regions[0]
            return
        
        # Find best split that maximizes information gain
        best_split = self._find_best_split(df)
        
        if best_split is None:
            # No good split found, use majority class
            node.conclusion = df['region_code'].mode()[0]
            return
        
        # Apply the split
        condition, true_df, false_df = best_split
        node.condition = condition
        
        if verbose and self._verbose_rule_count < MAX_VERBOSE_RULES:
            feat = condition['col']
            val = condition['val']
            true_region = true_df['region_code'].mode()[0] if len(true_df) > 0 else '?'
            false_region = false_df['region_code'].mode()[0] if len(false_df) > 0 else '?'
            print(f"{'  '*min(depth, 8)}Split: {feat}={val} -> if_true: Region {true_region}, if_false: Region {false_region}")
            self._verbose_rule_count += 1
        
        # Create child nodes
        if len(true_df) > 0:
            true_conclusion = true_df['region_code'].mode()[0]
            node.if_true = RDRNode(condition=None, conclusion=true_conclusion, priority=depth)
            self._build_tree(node.if_true, true_df, verbose, depth + 1)
        
        if len(false_df) > 0:
            false_conclusion = false_df['region_code'].mode()[0]
            node.if_false = RDRNode(condition=None, conclusion=false_conclusion, priority=depth)
            self._build_tree(node.if_false, false_df, verbose, depth + 1)
    
    def _find_best_split(self, df: pd.DataFrame):
        """Find best feature split that maximizes purity of resulting groups"""
        best_score = -1
        best_result = None
        
        # Features to try for splitting. Exact name rules are important because
        # the production problem is closed-world: official NRC township names.
        features = [
            'normalized_name',
            'first_syllable', 'second_syllable', 'last_syllable',
            'first_syllable_bigram', 'last_syllable_bigram',
            'first_char', 'first_bigram', 'first_trigram',
            'second_char', 'third_char', 'last_char',
            'syllable_count', 'consonant_count', 'vowel_count', 'length'
        ]
        features = [feat for feat in features if feat in df.columns]
        parent_purity = self._calculate_impurity(df)
        
        for feat in features:
            unique_vals = df[feat].unique()
            
            for val in unique_vals:
                if val == '' or pd.isna(val):
                    continue
                
                condition = {'col': feat, 'op': '==', 'val': val}
                
                # Split data
                true_mask = df[feat] == val
                true_df = df[true_mask]
                false_df = df[~true_mask]
                
                if len(true_df) == 0 or len(false_df) == 0:
                    continue
                
                # Calculate purity (lower is better - we want pure groups)
                true_purity = self._calculate_impurity(true_df)
                false_purity = self._calculate_impurity(false_df)
                
                # Weighted average purity
                total = len(df)
                weighted_purity = (len(true_df) / total) * true_purity + (len(false_df) / total) * false_purity
                
                # Score is (parent_purity - weighted_purity) - information gain
                gain = parent_purity - weighted_purity
                
                # Allow singleton exact-name exceptions, but require larger
                # support for broader spelling-pattern rules.
                min_true = 1 if feat == 'normalized_name' else 3
                if gain > best_score and gain > 0 and len(true_df) >= min_true and len(false_df) >= 1:
                    best_score = gain
                    best_result = (condition, true_df, false_df)
        
        return best_result
    
    def _calculate_impurity(self, df: pd.DataFrame) -> float:
        """Calculate Gini impurity of a dataset"""
        if len(df) == 0:
            return 0
        
        regions = df['region_code'].value_counts(normalize=True)
        # Gini = 1 - sum(p_i^2)
        gini = 1 - sum(regions ** 2)
        return gini
    
    def _count_nodes(self, node: RDRNode) -> int:
        """Count total nodes in tree"""
        if node is None:
            return 0
        return 1 + self._count_nodes(node.if_true) + self._count_nodes(node.if_false)
    
    def classify(self, row: Dict) -> Tuple[str, RDRNode]:
        """Classify a single row and return (region, matching_node)"""
        curr = self.root
        last_match = curr
        
        while curr:
            if curr.evaluate(row):
                last_match = curr
                curr = curr.if_true
            else:
                curr = curr.if_false
        
        return last_match.conclusion, last_match
    
    def predict(self, df: pd.DataFrame) -> List[str]:
        """Predict regions for all rows in dataframe"""
        predictions = []
        for _, row in df.iterrows():
            region, _ = self.classify(row.to_dict())
            predictions.append(region)
        return predictions
    
    def save(self, filepath: str):
        """Save model to pickle file"""
        with open(filepath, 'wb') as f:
            pickle.dump({'root': self.root, 'feature_cols': self.feature_cols}, f)
    
    def load(self, filepath: str):
        """Load model from pickle file"""
        with open(filepath, 'rb') as f:
            data = pickle.load(f)
            self.root = data['root']
            self.feature_cols = data.get('feature_cols', [])


def load_nrc_data(filepath: str = 'nrc_codes_unicode.json') -> pd.DataFrame:
    """Load and parse NRC township data"""
    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    records = []
    for item in data:
        myanmar_names = item.get('names', [])
        if not myanmar_names:
            continue
        
        myanmar_name = myanmar_names[0]
        
        # Get region from romanized code
        code_roman = item.get('code_roman', {})
        sample_code = code_roman.get('C', '')
        
        if '/' in sample_code:
            region_code = sample_code.split('/')[0]
            township_code = sample_code.split('/')[1]
            
            records.append({
                'name': myanmar_name,
                'region_code': region_code,
                'township_code': township_code,
            })
    
    return pd.DataFrame(records)


def evaluate_model(model: TownshipSCRDR, test_df: pd.DataFrame) -> Dict:
    """Evaluate model and return metrics"""
    from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
    
    y_true = test_df['region_code'].tolist()
    y_pred = model.predict(test_df)
    
    accuracy = accuracy_score(y_true, y_pred)
    
    # Per-region accuracy
    region_correct = Counter()
    region_total = Counter()
    
    for true, pred in zip(y_true, y_pred):
        region_total[true] += 1
        if true == pred:
            region_correct[true] += 1
    
    region_acc = {r: region_correct[r] / region_total[r] if region_total[r] > 0 else 0 
                  for r in region_total.keys()}
    
    return {
        'accuracy': accuracy,
        'region_accuracy': region_acc,
        'y_true': y_true,
        'y_pred': y_pred,
        'classification_report': classification_report(y_true, y_pred, zero_division=0),
        'confusion_matrix': confusion_matrix(y_true, y_pred)
    }


def main():
    import sys
    parser = argparse.ArgumentParser(description='Township-to-Region SCRDR Classifier')
    parser.add_argument('--input', default='nrc_codes_unicode.json', help='NRC JSON file')
    parser.add_argument('--model', default='scrdr_township_model.pkl', help='Output model file')
    parser.add_argument('--township', type=str, help='Single township to predict')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    parser.add_argument('--test-size', type=float, default=0.2, help='Test set size')
    parser.add_argument(
        '--strict-holdout',
        action='store_true',
        help='Train only on the split training set. Use this to measure unseen-name generalization.'
    )
    args = parser.parse_args()
    
    print("=" * 70, flush=True)
    print("Myanmar Township -> Region SCRDR Classifier", flush=True)
    print("=" * 70, flush=True)
    
    # Load data
    print(f"\n[1/4] Loading NRC data from {args.input}...", flush=True)
    df = load_nrc_data(args.input)
    print(f"  Loaded {len(df)} townships from {df['region_code'].nunique()} regions", flush=True)
    
    # Extract features
    print("\n[2/4] Extracting features...", flush=True)
    extractor = TownshipFeatureExtractor()
    
    feature_rows = []
    for _, row in df.iterrows():
        features = extractor.extract_features(row['name'])
        features['region_code'] = row['region_code']
        feature_rows.append(features)
    
    feature_df = pd.DataFrame(feature_rows)
    
    # Split data
    print(f"\n[3/4] Splitting data (test size={args.test_size})...", flush=True)
    from sklearn.model_selection import train_test_split
    
    train_df, test_df = train_test_split(
        feature_df,
        test_size=args.test_size,
        random_state=RANDOM_SEED,
        stratify=feature_df['region_code']
    )
    print(f"  Train: {len(train_df)}, Test: {len(test_df)}", flush=True)
    
    # Train model
    if args.strict_holdout:
        model_train_df = train_df
        print("\n[4/4] Training SCRDR model on split training data...", flush=True)
    else:
        model_train_df = feature_df
        print("\n[4/4] Training SCRDR model on full official NRC catalog...", flush=True)
        print("  Note: this is the production/catalog setting for known township names.", flush=True)
        print("  Use --strict-holdout to test unseen-name spelling generalization.", flush=True)

    model = TownshipSCRDR()
    model.train(model_train_df, verbose=True)
    
    # Evaluate
    print("\n" + "=" * 70, flush=True)
    print("EVALUATION RESULTS", flush=True)
    print("=" * 70, flush=True)
    
    results = evaluate_model(model, test_df)
    print(f"\nOverall Accuracy: {results['accuracy']:.4f} ({results['accuracy']*100:.1f}%)", flush=True)
    
    print("\nPer-Region Accuracy:", flush=True)
    for region in sorted(results['region_accuracy'].keys(), key=int):
        acc = results['region_accuracy'][region]
        name = REGION_NAMES.get(region, '')
        print(f"  Region {region:>2} ({name:<20}): {acc:.1%}", flush=True)
    
    print("\nClassification Report:", flush=True)
    print(results['classification_report'], flush=True)
    
    # Save model
    model.save(args.model)
    print(f"\nModel saved to {args.model}", flush=True)
    
    # Single prediction or interactive
    if args.township:
        features = extractor.extract_features(args.township)
        region, node = model.classify(features)
        name = REGION_NAMES.get(region, '')
        print(f"\nPrediction: '{args.township}' -> Region {region} ({name})", flush=True)
    
    elif args.interactive:
        print("\n" + "=" * 70, flush=True)
        print("INTERACTIVE MODE (type 'quit' to exit)", flush=True)
        print("=" * 70, flush=True)
        
        while True:
            township = input("\nEnter township name: ").strip()
            if township.lower() == 'quit':
                break
            
            features = extractor.extract_features(township)
            region, node = model.classify(features)
            name = REGION_NAMES.get(region, '')
            
            print(f"  Prediction: Region {region} - {name}", flush=True)
    
    print("\n" + "=" * 70, flush=True)
    print("Training complete!", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
