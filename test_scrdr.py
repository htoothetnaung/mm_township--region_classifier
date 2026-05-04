"""
Test SCRDR Model with Real Data
==============================
Quick script to test your trained SCRDR model on new inputs.

Usage:
    python test_scrdr.py --model scrdr_model_improved.pkl
    python test_scrdr.py --model scrdr_model_improved.pkl --word "မြစ်ကြီးနား" --region "1"
    python test_scrdr.py --model scrdr_model_improved.pkl --file my_test_words.txt
"""

import pickle
import pandas as pd
import json
import argparse
from typing import Dict, List


def load_model(filepath: str):
    """Load trained SCRDR model"""
    with open(filepath, 'rb') as f:
        data = pickle.load(f)
    return data


def load_nrc_data(filepath: str):
    """Load NRC reference data"""
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def parse_nrc_data(data):
    """Parse NRC data"""
    records = []
    for item in data:
        myanmar_names = item.get('names', [])
        myanmar_name = myanmar_names[0] if myanmar_names else ''
        code_roman = item.get('code_roman', {})
        sample_code = code_roman.get('C', '')
        region_code = sample_code.split('/')[0] if '/' in sample_code else ''
        township_code = sample_code.split('/')[1] if '/' in sample_code else ''
        nrc_parts = township_code.split() if township_code else []
        nrc_first = nrc_parts[0] if nrc_parts else ''
        
        records.append({
            'myanmar_name': myanmar_name,
            'region_code': region_code,
            'township_code': township_code,
            'nrc_first': nrc_first,
        })
    return pd.DataFrame(records)


class SimpleFeatureExtractor:
    """Lightweight feature extractor for testing"""
    
    def __init__(self, township_df):
        self.township_df = township_df
        self.names_by_region = self._group_by_region()
        self.nrc_by_region = self._group_nrc_by_region()
    
    def _group_by_region(self):
        groups = {}
        for _, row in self.township_df.iterrows():
            region = row['region_code']
            if region not in groups:
                groups[region] = []
            groups[region].append(row['myanmar_name'])
        return groups
    
    def _group_nrc_by_region(self):
        groups = {}
        for _, row in self.township_df.iterrows():
            region = row['region_code']
            if region not in groups:
                groups[region] = set()
            if row['township_code']:
                groups[region].add(row['township_code'])
        return groups
    
    def extract_features(self, word: str, target_region: str) -> Dict:
        import re
        
        # Check if known township
        matching_row = self.township_df[self.township_df['myanmar_name'] == word]
        
        if len(matching_row) > 0:
            actual_region = matching_row.iloc[0]['region_code']
            is_known = 1
            region_matches = 1 if actual_region == target_region else 0
            actual_nrc = matching_row.iloc[0]['township_code']
        else:
            actual_region = ''
            is_known = 0
            region_matches = 0
            actual_nrc = ''
        
        # NRC matching
        nrc_match = 0
        if target_region in self.nrc_by_region and actual_nrc:
            if actual_nrc in self.nrc_by_region[target_region]:
                nrc_match = 1
        
        # Similarity
        max_sim = 0.0
        prefix_match_2 = 0
        prefix_match_3 = 0
        contains_any = 0
        
        if target_region in self.names_by_region:
            for township in self.names_by_region[target_region]:
                if word and township:
                    sim = len(set(word) & set(township)) / len(set(word) | set(township)) if (set(word) | set(township)) else 0
                    max_sim = max(max_sim, sim)
                    
                    if len(word) >= 2 and len(township) >= 2 and word[:2] == township[:2]:
                        prefix_match_2 = 1
                    if len(word) >= 3 and len(township) >= 3 and word[:3] == township[:3]:
                        prefix_match_3 = 1
                    if word in township or township in word:
                        contains_any = 1
        
        consonants = re.findall(r'[က-ဠ]', word)
        
        return {
            'region_matches_target': region_matches,
            'is_known_township': is_known,
            'nrc_code_matches': nrc_match,
            'target_region': target_region,
            'word_length': len(word),
            'consonant_count': len(consonants),
            'first_char': word[0] if word else '',
            'second_char': word[1] if len(word) > 1 else '',
            'first_bigram': word[:2] if len(word) >= 2 else word,
            'first_trigram': word[:3] if len(word) >= 3 else word,
            'last_bigram': word[-2:] if len(word) >= 2 else word,
            'has_medial_ya': int('ျ' in word),
            'has_medial_ra': int('ြ' in word),
            'has_medial_wa': int('ွ' in word),
            'has_medial_ha': int('ှ' in word),
            'has_virama': int('်' in word),
            'max_similarity': round(max_sim, 3),
            'prefix_match_2': prefix_match_2,
            'prefix_match_3': prefix_match_3,
            'contains_substring': contains_any,
            'char_diversity': len(set(word)) / len(word) if word else 0,
        }


class SimpleClassifier:
    """Simple wrapper for classification"""
    
    def __init__(self, root_node):
        self.root = root_node
    
    def classify(self, row):
        curr = self.root
        last_match = curr
        
        while curr:
            if self._evaluate(curr, row):
                last_match = curr
                curr = curr.if_true
            else:
                curr = curr.if_false
        
        return last_match
    
    def _evaluate(self, node, row):
        if node.condition is None:
            return True
        
        col, op, val = node.condition['col'], node.condition['op'], node.condition['val']
        
        try:
            target_val = row.get(col, 0)
            
            if isinstance(val, (int, float)) and not isinstance(val, bool):
                target_val = float(target_val) if target_val != '' else 0
                val = float(val)
                if op == '>': return target_val > val
                if op == '<': return target_val < val
                if op == '>=': return target_val >= val
                if op == '<=': return target_val <= val
                if op == '==': return target_val == val
                if op == '!=': return target_val != val
            else:
                if op == '==': return str(target_val) == str(val)
                if op != '==': return str(target_val) != str(val)
        except:
            return str(row.get(col, '')) == str(val)
        
        return False


def predict(word: str, region: str, classifier, extractor) -> Dict:
    """Make a single prediction"""
    features = extractor.extract_features(word, region)
    
    # Create feature row (exclude non-feature columns)
    exclude = ['word', 'target_region', 'actual_region']
    row_data = {k: v for k, v in features.items() if k not in exclude}
    
    pred_node = classifier.classify(row_data)
    result = int(pred_node.conclusion) if pred_node.conclusion else 0
    
    return {
        'word': word,
        'target_region': region,
        'prediction': result,
        'in_region': 'YES' if result == 1 else 'NO',
        'is_known_township': features.get('is_known_township', 0),
        'region_matches': features.get('region_matches_target', 0),
        'max_similarity': features.get('max_similarity', 0),
    }


def print_region_codes():
    """Print region code reference - CORRECTED from NRC data"""
    codes = {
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
        '12': 'YANGON REGION',
        '13': 'Shan State (South/North/East)',
        '14': 'Ayeyarwaddy',
    }
    print("\nRegion Codes (from NRC data):")
    for code, name in codes.items():
        print(f"  {code:>2} = {name}")
    print()


def main():
    parser = argparse.ArgumentParser(description='Test SCRDR Model')
    parser.add_argument('--model', default='scrdr_model_improved.pkl', help='Model pickle file')
    parser.add_argument('--nrc', default='nrc_codes_unicode.json', help='NRC codes JSON')
    parser.add_argument('--word', type=str, help='Single word to test')
    parser.add_argument('--region', type=str, help='Target region code')
    parser.add_argument('--file', type=str, help='File with test words (one per line: word,region)')
    parser.add_argument('--interactive', action='store_true', help='Interactive mode')
    args = parser.parse_args()
    
    print("="*60)
    print("SCRDR Model Testing")
    print("="*60)
    
    # Load model and data
    print(f"\nLoading model from {args.model}...")
    model_data = load_model(args.model)
    root_node = model_data['root']
    classifier = SimpleClassifier(root_node)
    
    print(f"Loading NRC data from {args.nrc}...")
    nrc_data = load_nrc_data(args.nrc)
    township_df = parse_nrc_data(nrc_data)
    extractor = SimpleFeatureExtractor(township_df)
    
    print(f"Ready! Model has {model_data.get('tree_nodes', '?')} nodes.")
    print_region_codes()
    
    # Run tests based on arguments
    if args.interactive:
        print("Interactive Mode - Enter 'quit' to exit\n")
        while True:
            word = input("Township name (Myanmar): ").strip()
            if word.lower() == 'quit':
                break
            region = input("Target region code: ").strip()
            if region.lower() == 'quit':
                break
            
            result = predict(word, region, classifier, extractor)
            print(f"\n  Result: {result['in_region']} (Label: {result['prediction']})")
            print(f"  - Known township: {'Yes' if result['is_known_township'] else 'No'}")
            print(f"  - Region matches: {'Yes' if result['region_matches'] else 'No'}")
            print(f"  - Similarity: {result['max_similarity']}")
            print()
    
    elif args.word and args.region:
        result = predict(args.word, args.region, classifier, extractor)
        print(f"Input: '{result['word']}' -> Region {result['target_region']}")
        print(f"Prediction: {result['in_region']} (Label: {result['prediction']})")
        print(f"  Known township: {'Yes' if result['is_known_township'] else 'No'}")
        print(f"  Region matches: {'Yes' if result['region_matches'] else 'No'}")
    
    elif args.file:
        print(f"Testing from file: {args.file}")
        print(f"{'Word':<15} {'Region':<8} {'Prediction':<10} {'Known':<8}")
        print("-" * 50)
        
        with open(args.file, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith('#'):
                    continue
                
                parts = line.split(',')
                if len(parts) >= 2:
                    word, region = parts[0].strip(), parts[1].strip()
                    result = predict(word, region, classifier, extractor)
                    known = 'Yes' if result['is_known_township'] else 'No'
                    print(f"{result['word']:<15} {result['target_region']:<8} {result['in_region']:<10} {known:<8}")
    
    else:
        # Run default test examples
        print("Running default test examples:\n")
        
        test_cases = [
            ("မြစ်ကြီးနား", "1"),
            ("မြစ်ကြီးနား", "5"),
            ("တမူး", "5"),
            ("တမူး", "1"),
            ("ရန်ကုန်", "12"),  # Yangon is Region 12!
            ("ဗိုလ်တထောင်", "12"),  # Yangon township
            ("မန္တလေး", "10"),
            ("စစ်ကိုင်း", "5"),
            ("စစ်ကိုင်း", "1"),
            ("ဘားအံ", "3"),
            ("ဘားအံ", "1"),
        ]
        
        print(f"{'Word':<15} {'Region':<8} {'Prediction':<10} {'Known':<8} {'Details'}")
        print("-" * 70)
        
        for word, region in test_cases:
            result = predict(word, region, classifier, extractor)
            known = 'Yes' if result['is_known_township'] else 'No'
            match = 'Match' if result['region_matches'] else 'NoMatch'
            print(f"{result['word']:<15} {result['target_region']:<8} {result['in_region']:<10} {known:<8} {match}")


if __name__ == "__main__":
    main()
