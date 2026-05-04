#!/usr/bin/env python3
import sys
import traceback

try:
    from train_scrdr_township import (
        TownshipSCRDR, TownshipFeatureExtractor, 
        load_nrc_data, evaluate_model, REGION_NAMES
    )
    from sklearn.model_selection import train_test_split
    import pandas as pd
    
    RANDOM_SEED = 42
    
    with open('debug_output.txt', 'w', encoding='utf-8') as log:
        log.write("=" * 70 + "\n")
        log.write("DEBUG TRAINING\n")
        log.write("=" * 70 + "\n\n")
        
        # Load data
        log.write("[1/4] Loading NRC data...\n")
        df = load_nrc_data('nrc_codes_unicode.json')
        log.write(f"  Loaded {len(df)} townships from {df['region_code'].nunique()} regions\n")
        
        # Extract features
        log.write("\n[2/4] Extracting features...\n")
        extractor = TownshipFeatureExtractor()
        
        feature_rows = []
        for _, row in df.iterrows():
            features = extractor.extract_features(row['name'])
            features['region_code'] = row['region_code']
            feature_rows.append(features)
        
        feature_df = pd.DataFrame(feature_rows)
        log.write(f"  Extracted {len(feature_df)} feature vectors\n")
        
        # Split data
        log.write("\n[3/4] Splitting data...\n")
        train_df, test_df = train_test_split(
            feature_df,
            test_size=0.2,
            random_state=RANDOM_SEED,
            stratify=feature_df['region_code']
        )
        log.write(f"  Train: {len(train_df)}, Test: {len(test_df)}\n")
        
        # Train model
        log.write("\n[4/4] Training SCRDR model...\n")
        model = TownshipSCRDR()
        model.train(train_df, verbose=True)
        
        log.write(f"\nTree complete! Total nodes: {model._count_nodes(model.root)}\n")
        
        # Save model
        import pickle
        with open('scrdr_township_model.pkl', 'wb') as f:
            pickle.dump({'root': model.root, 'feature_cols': model.feature_cols}, f)
        log.write("\nModel saved to scrdr_township_model.pkl\n")
        
        log.write("\n" + "=" * 70 + "\n")
        log.write("Training successful!\n")
        log.write("=" * 70 + "\n")
    
    print("SUCCESS - check debug_output.txt")
    
except Exception as e:
    with open('debug_error.txt', 'w', encoding='utf-8') as f:
        f.write("ERROR:\n")
        f.write(str(e) + "\n")
        f.write("\nTRACEBACK:\n")
        traceback.print_exc(file=f)
    print("FAILED - check debug_error.txt")
