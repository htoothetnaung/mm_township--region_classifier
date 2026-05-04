"""
SCRDR Township-to-Region Classifier - Streamlit UI
=================================================
Input: Township name → Output: Predicted region (1-14)

Usage:
    streamlit run scrdr_township_app.py
"""

import streamlit as st
import pandas as pd
import pickle
import json
import re
from typing import Dict
import os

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

# Page config
st.set_page_config(
    page_title="Myanmar Township Region Classifier",
    page_icon="🇲🇲",
    layout="wide"
)

# Custom CSS
st.markdown("""
<style>
    .main { padding: 2rem; }
    .stButton>button { width: 100%; border-radius: 8px; height: 3rem; }
    .result-box { 
        background-color: #e7f3ff; 
        color: #212529 !important;
        padding: 1.5rem; 
        border-radius: 10px; 
        border-left: 5px solid #0066cc;
        margin: 1rem 0;
    }
    .result-box h2, .result-box p, .result-box b {
        color: #212529 !important;
    }
    .region-card {
        background-color: #f8f9fa;
        padding: 1rem;
        border-radius: 8px;
        text-align: center;
        border: 2px solid #dee2e6;
    }
    .confidence-high { color: #28a745; font-weight: bold; }
    .confidence-med { color: #ffc107; font-weight: bold; }
    .confidence-low { color: #dc3545; font-weight: bold; }
</style>
""", unsafe_allow_html=True)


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


# Get script directory
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))


@st.cache_data
def load_nrc_data():
    """Load NRC reference data"""
    try:
        path = os.path.join(SCRIPT_DIR, 'nrc_codes_unicode.json')
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        records = []
        for item in data:
            myanmar_names = item.get('names', [])
            if not myanmar_names:
                continue
            
            myanmar_name = myanmar_names[0]
            code_roman = item.get('code_roman', {})
            sample_code = code_roman.get('C', '')
            
            if '/' in sample_code:
                region_code = sample_code.split('/')[0]
                township_code = sample_code.split('/')[1]
                
                records.append({
                    'myanmar_name': myanmar_name,
                    'region_code': region_code,
                    'township_code': township_code,
                })
        
        return pd.DataFrame(records)
    except Exception as e:
        st.error(f"Error loading NRC data: {e}")
        return None


@st.cache_resource
def load_model(model_mtime=None):
    """Load trained SCRDR model"""
    try:
        path = os.path.join(SCRIPT_DIR, 'scrdr_township_model.pkl')
        with open(path, 'rb') as f:
            data = pickle.load(f)
        return data
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None


class TownshipFeatureExtractor:
    """Extract features from township names"""
    
    def extract_features(self, township_name: str) -> Dict:
        name = str(township_name).strip()
        
        if not name:
            return self._empty_features()
        
        chars = list(name)
        consonants = re.findall(r'[က-ဠ]', name)
        vowels = re.findall(r'[ဣ-ဧဩဪါ-ာ၎၏႐-႙]', name)
        normalized_name = self.normalize_name(name)
        syllables = self.syllable_segment(name)
        syllable_text = ' '.join(syllables)
        
        return {
            'name': name,
            'normalized_name': normalized_name,
            'syllable_text': syllable_text,
            'length': len(name),
            'char_count': len(chars),
            'syllable_count': len(syllables),
            'consonant_count': len(consonants),
            'vowel_count': len(vowels),
            'first_char': chars[0] if chars else '',
            'second_char': chars[1] if len(chars) > 1 else '',
            'third_char': chars[2] if len(chars) > 2 else '',
            'last_char': chars[-1] if chars else '',
            'second_last': chars[-2] if len(chars) > 1 else '',
            'first_bigram': ''.join(chars[:2]) if len(chars) >= 2 else name,
            'first_trigram': ''.join(chars[:3]) if len(chars) >= 3 else name,
            'last_bigram': ''.join(chars[-2:]) if len(chars) >= 2 else name,
            'last_trigram': ''.join(chars[-3:]) if len(chars) >= 3 else name,
            'first_syllable': syllables[0] if syllables else '',
            'second_syllable': syllables[1] if len(syllables) > 1 else '',
            'last_syllable': syllables[-1] if syllables else '',
            'second_last_syllable': syllables[-2] if len(syllables) > 1 else '',
            'first_syllable_bigram': ''.join(syllables[:2]) if len(syllables) >= 2 else name,
            'last_syllable_bigram': ''.join(syllables[-2:]) if len(syllables) >= 2 else name,
            'has_medial_ya': int('ျ' in name),
            'has_medial_ra': int('ြ' in name),
            'has_medial_wa': int('ွ' in name),
            'has_medial_ha': int('ှ' in name),
            'has_virama': int('်' in name),
            'has_asat': int('္' in name),
            'unique_chars': len(set(name)),
            'char_diversity': len(set(name)) / len(name) if name else 0,
            'consonant_ratio': len(consonants) / len(name) if name else 0,
            'vowel_ratio': len(vowels) / len(name) if name else 0,
        }

    @staticmethod
    def normalize_name(township_name: str) -> str:
        name = str(township_name).strip()
        name = re.sub(r'\s+', '', name)
        return TownshipFeatureExtractor._normalize_myanmar_mark_order(name)

    @staticmethod
    def _normalize_myanmar_mark_order(name: str) -> str:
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
    def syllable_segment(township_name: str):
        name = str(township_name).strip()
        if not name:
            return []
        return [part for part in MYANMAR_SYLLABLE_BREAK_RE.sub(' ', name).split() if part]
    
    def _empty_features(self) -> Dict:
        return {
            'name': '', 'normalized_name': '', 'syllable_text': '',
            'length': 0, 'char_count': 0, 'syllable_count': 0,
            'consonant_count': 0, 'vowel_count': 0,
            'first_char': '', 'second_char': '', 'third_char': '',
            'last_char': '', 'second_last': '',
            'first_bigram': '', 'first_trigram': '',
            'last_bigram': '', 'last_trigram': '',
            'first_syllable': '', 'second_syllable': '',
            'last_syllable': '', 'second_last_syllable': '',
            'first_syllable_bigram': '', 'last_syllable_bigram': '',
            'has_medial_ya': 0, 'has_medial_ra': 0,
            'has_medial_wa': 0, 'has_medial_ha': 0,
            'has_virama': 0, 'has_asat': 0,
            'unique_chars': 0, 'char_diversity': 0,
            'consonant_ratio': 0, 'vowel_ratio': 0,
        }


class RDRNode:
    """SCRDR Tree Node"""
    
    def __init__(self, condition=None, conclusion=None, cornerstone=None, priority=0):
        self.condition = condition
        self.conclusion = conclusion
        self.cornerstone = cornerstone
        self.if_true = None
        self.if_false = None
        self.priority = priority
    
    def evaluate(self, row: Dict) -> bool:
        if self.condition is None:
            return True
        
        col, op, val = self.condition['col'], self.condition['op'], self.condition['val']
        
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


class SimpleClassifier:
    """SCRDR classifier wrapper"""
    
    def __init__(self, root_node):
        self.root = root_node
    
    def classify(self, row):
        curr = self.root
        last_match = curr
        
        while curr:
            if curr.evaluate(row):
                last_match = curr
                curr = curr.if_true
            else:
                curr = curr.if_false
        
        return last_match.conclusion, last_match


def find_exact_township(township_name: str, township_df, extractor):
    """Return the official NRC record when the input exactly matches a township."""
    if township_df is None or township_df.empty:
        return None

    normalized_input = extractor.normalize_name(township_name)
    if not normalized_input:
        return None

    normalized_names = township_df['myanmar_name'].apply(extractor.normalize_name)
    matches = township_df[normalized_names == normalized_input]
    if matches.empty:
        return None

    return matches.iloc[0].to_dict()


def predict_region(township_name: str, classifier, extractor, township_df=None) -> Dict:
    """Predict region for a township name"""
    features = extractor.extract_features(township_name)

    exact_match = find_exact_township(township_name, township_df, extractor)
    if exact_match is not None:
        region = exact_match['region_code']
        return {
            'region': region,
            'region_name': REGION_NAMES.get(region, 'Unknown'),
            'confidence': 'high',
            'features': features,
            'rule_priority': 'catalog',
            'source': 'Official NRC catalog match',
            'matched_township': exact_match['myanmar_name'],
        }

    region, node = classifier.classify(features)
    
    # Calculate confidence based on rule priority (lower = more specific)
    if node.priority == 0:
        confidence = "low"  # Default rule
    elif node.priority <= 2:
        confidence = "high"  # Specific rule
    else:
        confidence = "medium"
    
    return {
        'region': region,
        'region_name': REGION_NAMES.get(region, 'Unknown'),
        'confidence': confidence,
        'features': features,
        'rule_priority': node.priority,
        'source': 'SCRDR fallback rule',
        'matched_township': None,
    }


def find_similar_townships(township_name: str, township_df, n=5):
    """Find similar townships from the database"""
    if township_df is None:
        return []
    
    input_name = TownshipFeatureExtractor.normalize_name(township_name)
    input_chars = set(input_name)
    similarities = []
    
    for _, row in township_df.iterrows():
        name = row['myanmar_name']
        normalized_name = TownshipFeatureExtractor.normalize_name(name)
        name_chars = set(normalized_name)
        
        # Jaccard similarity
        if input_chars and name_chars:
            sim = len(input_chars & name_chars) / len(input_chars | name_chars)
        else:
            sim = 0
        
        if sim > 0.3:  # Only return somewhat similar
            similarities.append({
                'name': name,
                'region': row['region_code'],
                'region_name': REGION_NAMES.get(row['region_code'], ''),
                'similarity': sim,
                'township_code': row['township_code']
            })
    
    # Sort by similarity and return top n
    similarities.sort(key=lambda x: x['similarity'], reverse=True)
    return similarities[:n]


def main():
    st.title("🇲🇲 Myanmar Township → Region Predictor")
    st.markdown("*SCRDR-based classification: Enter a township name to predict its region*")
    
    # Load data and model
    township_df = load_nrc_data()
    model_path = os.path.join(SCRIPT_DIR, 'scrdr_township_model.pkl')
    model_mtime = os.path.getmtime(model_path) if os.path.exists(model_path) else None
    model_data = load_model(model_mtime)
    
    # Sidebar
    st.sidebar.header("📋 Region Codes")
    for code, name in sorted(REGION_NAMES.items(), key=lambda x: int(x[0])):
        st.sidebar.text(f"{code:>2} = {name}")
    
    st.sidebar.markdown("---")
    st.sidebar.info("""
    **How to use:**
    1. Enter a township name in Myanmar Unicode
    2. Click 'Predict Region'
    3. See the predicted region and confidence
    
    **Examples:**
    - မြစ်ကြီးနား → Region 1 (Kachin)
    - တမူး → Region 5 (Sagaing)
    - ဗိုလ်တထောင် → Region 12 (Yangon)
    """)
    
    # Main content
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📝 Input")
        
        township_input = st.text_input(
            "Township Name (Myanmar Unicode)",
            placeholder="e.g., မြစ်ကြီးနား, တမူး, ဗိုလ်တထောင်",
            help="Enter the township name in Myanmar script"
        )
        
        predict_btn = st.button("🔍 Predict Region", type="primary", use_container_width=True)
        
        # Quick test buttons
        st.markdown("**Quick Test Examples:**")
        quick_cols = st.columns(3)
        
        test_cases = [
            ("မြစ်ကြီးနား", "Kachin"),
            ("တမူး", "Sagaing"),
            ("ဗိုလ်တထောင်", "Yangon"),
        ]
        
        for i, (test_name, region_hint) in enumerate(test_cases):
            with quick_cols[i]:
                if st.button(f"{test_name}\n({region_hint})", key=f"test_{i}"):
                    township_input = test_name
                    predict_btn = True
    
    with col2:
        st.subheader("📊 Prediction Result")
        
        if predict_btn and township_input and model_data is not None:
            # Initialize components
            extractor = TownshipFeatureExtractor()
            classifier = SimpleClassifier(model_data['root'])
            
            # Make prediction
            result = predict_region(township_input, classifier, extractor, township_df)
            
            # Display result
            confidence_class = f"confidence-{result['confidence']}"
            
            st.markdown(f"""
            <div class="result-box">
                <h2 style="margin:0;color:#0066cc;">Region {result['region']}</h2>
                <p style="margin:0.5rem 0;font-size:1.3rem;"><b>{result['region_name']}</b></p>
                <p style="margin:0;font-size:1rem;">Township: <b>'{township_input}'</b></p>
                <p style="margin:0.5rem 0;">Confidence: <span class="{confidence_class}">{result['confidence'].upper()}</span></p>
                <p style="margin:0.5rem 0 0 0;font-size:0.95rem;">Source: <b>{result['source']}</b></p>
            </div>
            """, unsafe_allow_html=True)
            
            # Show similar townships from database
            st.markdown("---")
            st.subheader("🔍 Similar Townships in Database")
            
            similar = find_similar_townships(township_input, township_df)
            
            if similar:
                sim_df = pd.DataFrame(similar)
                sim_df['similarity'] = sim_df['similarity'].apply(lambda x: f"{x:.1%}")
                sim_df = sim_df[['name', 'region', 'region_name', 'similarity']]
                sim_df.columns = ['Township', 'Region', 'Region Name', 'Similarity']
                st.dataframe(sim_df, hide_index=True, use_container_width=True)
            else:
                st.info("No similar townships found in database")
            
            # Feature breakdown
            with st.expander("🔧 View Extracted Features"):
                features = result['features']
                feat_df = pd.DataFrame([
                    {"Feature": k, "Value": str(v)[:50]}
                    for k, v in features.items()
                ])
                st.dataframe(feat_df, hide_index=True, use_container_width=True)
        
        elif predict_btn and model_data is None:
            st.error("⚠️ Model not found. Please train the model first:")
            st.code("python train_scrdr_township.py", language="bash")
        
        else:
            st.info("👆 Enter a township name and click 'Predict Region'")
    
    # Model stats (if available)
    if model_data is not None and township_df is not None:
        st.markdown("---")
        st.subheader("📈 Model Statistics")
        
        m1, m2, m3 = st.columns(3)
        with m1:
            st.metric("Total Townships", len(township_df))
        with m2:
            st.metric("Regions", township_df['region_code'].nunique())
        with m3:
            # Count tree nodes
            def count_nodes(node):
                if node is None:
                    return 0
                return 1 + count_nodes(node.if_true) + count_nodes(node.if_false)
            
            node_count = count_nodes(model_data['root'])
            st.metric("SCRDR Rules", node_count)
    
    # Footer
    st.markdown("---")
    st.caption("Built with Streamlit | SCRDR Model for AI Engineering Class Assignment-4")


if __name__ == "__main__":
    main()
