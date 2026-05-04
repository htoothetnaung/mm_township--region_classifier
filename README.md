# Myanmar Township to Region Classifier

Auto-SCRDR-style multi-class rule classifier for predicting Myanmar NRC region codes from township names.

This project is prepared for **AiEF Class Assignment-4** by **Sayar Ye Kyaw Thu**, **LU Lab Myanmar**.

## Overview

The system takes a Myanmar township name as input and predicts one final NRC region/state code from 14 possible classes.

- Input: township name in Myanmar Unicode
- Output: one region code and its region name
- Model style: automatic SCRDR-inspired multi-class rule tree
- Interface: command-line trainer plus Streamlit demo app

This implementation is not Interactive RDR. Rules are induced automatically from training data using feature splits and impurity reduction, while each node still stores one final conclusion like SCRDR.

## Demo

![Project Demo](demo_project.png)

## Project Files

- `train_scrdr_township.py`: main training and evaluation script
- `scrdr_township_app.py`: Streamlit demo app for prediction
- `visualize_nrc_data.py`: dataset charts for presentation
- `visualize_scrdr_tree.py`: SCRDR tree and path diagrams
- `demo_project.png`: UI screenshot for the README

## Requirements

```bash
pip install pandas numpy scikit-learn streamlit matplotlib
```

## Data Note

The main dataset file `nrc_codes_unicode.json` is intentionally not included in this GitHub repository.

- It is treated as a local/sensitive data file.
- The repository `.gitignore` excludes it from version control.
- Place your local `nrc_codes_unicode.json` in the project root before training or running the app.

## How To Run

### 1. Train the model

```bash
python train_scrdr_township.py --test-size 0.2
```

This command:

- loads the NRC township data
- extracts character and syllable features
- trains the Auto-SCRDR-style classifier
- evaluates the model
- saves `scrdr_township_model.pkl`

### 2. Run strict holdout evaluation

```bash
python train_scrdr_township.py --test-size 0.2 --strict-holdout
```

Use this mode only for unseen-township generalization experiments.

### 3. Run interactive CLI prediction

```bash
python train_scrdr_township.py --interactive
```

### 4. Run the Streamlit app

```bash
streamlit run scrdr_township_app.py
```

## How To Use

### Command line

- Train the model with `python train_scrdr_township.py --test-size 0.2`
- Use `--interactive` for manual input testing
- Use `--township "မြစ်ကြီးနား"` for one-shot prediction

Example:

```bash
python train_scrdr_township.py --township "မြစ်ကြီးနား"
```

### Streamlit app

- Enter a township name in Myanmar Unicode
- Click `Predict Region`
- Review the predicted region and confidence
- Compare the result with similar townships from the reference database

For exact official catalog matches, the app uses the NRC database match first and falls back to the SCRDR model only when needed.

## Model Summary

- Task: township-to-region multi-class classification
- Number of classes: 14
- Tree style: binary rule traversal with multi-class conclusions
- Current saved model: 521 total nodes, 260 condition-rule nodes, 261 leaves
- Most common rule feature: `normalized_name`

## Presentation Helpers

You can generate charts and rule-tree diagrams with:

```bash
python visualize_nrc_data.py
python visualize_scrdr_tree.py
```

These scripts export presentation-ready PNG files for dataset distribution and SCRDR rule transparency.

## Credit

This assignment project is based on SCRDR tutorial concepts taught by **Sayar Ye Kyaw Thu** from **LU Lab Myanmar** for the **AiEF class**.
