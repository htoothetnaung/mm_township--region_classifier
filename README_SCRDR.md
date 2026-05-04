# Myanmar Township Region Classifier with SCRDR

**Single Classification Ripple Down Rules (SCRDR)** based classifier to determine if an input word belongs to a specific Myanmar state/region.

## Overview

**Input**: `(word, target_region_code)` - e.g., (`"myitkyina"`, `"1"`) or (`"မြစ်ကြီးနား"`, `"1"`)
**Output**: Binary classification - 1 if word belongs to target region, 0 otherwise

### Example Usage:
- Input: `("tamana", "1")` → Output: `0` (tamana is in Yangon Region "5/", not Kachin "1/")
- Input: `("myitkyina", "1")` → Output: `1` (myitkyina is in Kachin State)

## Files Included

1. **`myanmar_scrdr_classifier.py`** - Main Python script with full implementation
2. **`myanmar_scrdr_notebook.py`** - Notebook-style Python file (copy cells to Kaggle)
3. **`nrc_codes_unicode.json`** - Input data file with Myanmar township data

## Quick Start (Local)

```bash
python myanmar_scrdr_classifier.py --input nrc_codes_unicode.json --output scrdr_model.json
```

## Kaggle Setup Instructions

### Step 1: Upload Data to Kaggle

1. Go to [Kaggle Datasets](https://www.kaggle.com/datasets)
2. Click "New Dataset"
3. Upload `nrc_codes_unicode.json`
4. Name the dataset "nrc-codes" 
5. Click "Create"

### Step 2: Create Notebook

1. Go to [Kaggle Notebooks](https://www.kaggle.com/code)
2. Click "New Notebook"
3. In the right panel, click "Add Data"
4. Select your "nrc-codes" dataset
5. This will mount it at `/kaggle/input/nrc-codes/nrc_codes_unicode.json`

### Step 3: Copy Code

Copy the contents of `myanmar_scrdr_notebook.py` into your Kaggle notebook, cell by cell:

1. **Cell 1**: Imports and Setup (lines 14-27)
2. **Cell 2**: Data Loading (lines 32-74)
3. **Cell 3**: Feature Extraction (lines 79-192)
4. **Cell 4**: Training Data Generation (lines 197-237)
5. **Cell 5**: SCRDR Classes (lines 242-390)
6. **Cell 6**: Training (lines 395-418)
7. **Cell 7**: Evaluation (lines 423-460)
8. **Cell 8**: Prediction Function (lines 465-512)
9. **Cell 9**: Tree Inspection (lines 517-544)
10. **Cell 10**: Interactive Testing (lines 549-574)

### Step 4: Run

Click "Run All" to execute all cells.

## Features Extracted

1. **Character Features**: `word_length`, `first_char`, `last_char`
2. **N-gram Features**: `first_bigram`, `last_bigram`, `first_trigram`
3. **Myanmar-Specific Features**: `syllable_count`, `has_kinzi`, `has_virama`, medial markers
4. **NRC Database Features**: `is_known_township`, `region_matches_target`
5. **Similarity Features**: `max_similarity_target_region`, `prefix_matches_region`

## Region Codes Reference

| Code | State/Region |
|------|--------------|
| 1 | Kachin State |
| 2 | Kayah State |
| 3 | Kayin State |
| 4 | Chin State |
| 5 | Sagaing Region |
| 6 | Tanintharyi Region |
| 7 | Bago Region (East) |
| 8 | Bago Region (West) |
| 9 | Magway Region |
| 10 | Mandalay Region |
| 11 | Mon State |
| **12** | **Yangon Region** |
| 13 | Shan State (South) |
| 14 | Shan State (North/East) |

## SCRDR Algorithm Reference

This implementation is based on the SCRDR tutorial by **Ye Kyaw Thu, LU Lab., Myanmar**.

Key concepts:
- **Default Rule**: Root node that matches all inputs
- **Refinement (if_true)**: Exception rules that refine a parent rule
- **Alternative (if_false)**: Rules that provide alternative conclusions
- **Automatic Rule Induction**: Learns rules from training data without manual intervention

## Outputs

The notebook/script generates:
- `scrdr_model.json` - Trained SCRDR tree
- `training_data.csv` - Preprocessed training data
- `confusion_matrix.png` - Evaluation visualization

## Example Test Cases

```python
test_examples = [
    ("မြစ်ကြီးနား", "1"),      # Myitkyina in Kachin State → 1
    ("မြစ်ကြီးနား", "5"),      # Myitkyina checking against Sagaing → 0
    ("တမူး", "5"),             # Tamana in Sagaing → 1
    ("တမူး", "1"),             # Tamana checking against Kachin → 0
    ("ဗန်းမော်", "1"),         # Bhamo in Kachin → 1
    ("ပင်လည်ဘူး", "5"),        # Pinlebu in Sagaing → 1
    ("ပင်လည်ဘူး", "1"),        # Pinlebu checking against Kachin → 0
]
```

## Requirements

- Python 3.7+
- pandas
- numpy
- scikit-learn
- matplotlib
- seaborn

Install with:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn
```

## Author

AI Engineering Class Assignment-4  
Based on SCRDR Tutorial by Ye Kyaw Thu, LU Lab., Myanmar
