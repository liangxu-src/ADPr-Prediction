# -*- coding: utf-8 -*-
"""
Evaluate All Models on 3 Independent Human Validation Datasets
Uses fixed threshold of 0.5 (no optimization)
"""
import pandas as pd
import numpy as np
import pickle
import json
import os
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, average_precision_score

# ========== Configuration ==========
DATA_DIR = r'E:\incoming\ADPr\high_quality_dataset_final'
MODEL_DIR = r'E:\incoming\ADPr\ADPr_model_final\models'
OUTPUT_DIR = r'E:\incoming\ADPr\ADPr_model_final\results'
FIXED_THRESHOLD = 0.5

# Import feature engineering functions
import sys
sys.path.insert(0, os.path.dirname(__file__))
from importlib.machinery import SourceFileLoader
fe = SourceFileLoader("feature_engineering", os.path.join(os.path.dirname(__file__), "01_feature_engineering.py")).load_module()

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("ADPr Model Evaluation on Validation Datasets")
print("=" * 70)

# ========== 1. Load Training Data and Feature Names ==========
print("\n[1] Loading training data and feature names...")

train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
orig = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
train['protein_id'] = orig['protein_id'].values
train['position'] = orig['position'].values

meta = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
feat_cols = [c for c in train.columns if c not in meta]

# Load feature names
with open(os.path.join(MODEL_DIR, 'feature_names.pkl'), 'rb') as f:
    saved_feat_cols = pickle.load(f)

# Verify feature names match
if list(feat_cols) != list(saved_feat_cols):
    print("  Warning: Feature names mismatch, using saved features")
    feat_cols = saved_feat_cols

print(f"  Features: {len(feat_cols)}")

# ========== 2. Load Sequences ==========
print("\n[2] Loading sequences...")

with open(os.path.join(DATA_DIR, 'cache', 'all_sequences.json')) as f:
    seqs = json.load(f)

print(f"  Sequences loaded: {len(seqs)}")

# ========== 3. Load Models ==========
print("\n[3] Loading trained models...")

models = {}
scalers = {}

model_files = {
    'XGBoost': 'model_XGBoost.pkl',
    'LightGBM': 'model_LightGBM.pkl',
    'CatBoost': 'model_CatBoost.pkl',
    'GradientBoosting': 'model_GradientBoosting.pkl',
    'RandomForest': 'model_RandomForest.pkl',
    'ExtraTrees': 'model_ExtraTrees.pkl',
    'AdaBoost': 'model_AdaBoost.pkl',
    'DecisionTree': 'model_DecisionTree.pkl',
    'LogisticRegression': 'model_LogisticRegression.pkl',
    'KNN': 'model_KNN.pkl',
    'NaiveBayes': 'model_NaiveBayes.pkl',
    'SGD': 'model_SGD.pkl',
    'Bagging': 'model_Bagging.pkl',
}

SCALING_MODELS = {"LogisticRegression", "KNN", "NaiveBayes", "SGD"}

for name, model_file in model_files.items():
    model_path = os.path.join(MODEL_DIR, model_file)
    if os.path.exists(model_path):
        with open(model_path, 'rb') as f:
            models[name] = pickle.load(f)
        
        # Load scaler if needed
        if name in SCALING_MODELS:
            scaler_path = os.path.join(MODEL_DIR, f'scaler_{name}.pkl')
            if os.path.exists(scaler_path):
                with open(scaler_path, 'rb') as f:
                    scalers[name] = pickle.load(f)
        
        print(f"  Loaded {name}")

print(f"  Total models: {len(models)}")

# ========== 4. Define Validation Datasets ==========
print("\n[4] Defining validation datasets...")

val_sets = [
    ("2021-cells", "2021-cells_clean.csv", "2021-cells_51AA_features.csv"),
    ("2021-nc-HPF1", "2021-nc-HPF1_clean.csv", "2021-nc-HPF1_51AA_features.csv"),
    ("2016-nc", "2016-nc_clean.csv", "2016-nc_51AA_features.csv"),
]

# ========== 5. Evaluate on Each Validation Set ==========
print("\n[5] Evaluating models on validation datasets...")

all_results = []

for vname, clean_file, meta_file in val_sets:
    print(f"\n  --- {vname} ---")
    
    clean_path = os.path.join(DATA_DIR, clean_file)
    meta_path = os.path.join(DATA_DIR, meta_file)
    
    if not os.path.exists(clean_path) or not os.path.exists(meta_path):
        print("  SKIP: files not found")
        continue
    
    # Load validation data
    clean_df = pd.read_csv(clean_path, low_memory=False)
    meta_df = pd.read_csv(meta_path, low_memory=False)
    
    if 'protein_id' not in meta_df.columns or 'position' not in meta_df.columns:
        print("  SKIP: no protein_id/position")
        continue
    
    clean_df['protein_id'] = meta_df['protein_id'].values
    clean_df['position'] = meta_df['position'].values
    y_val = clean_df['label'].values
    
    # Add new features
    val_with_features = fe.extract_all_features(clean_df, seqs, os.path.join(DATA_DIR, 'cache'))
    
    # Align features
    X_val = val_with_features[feat_cols].values
    X_val = np.nan_to_num(np.where(np.isinf(X_val), np.nan, X_val), nan=0.0)
    
    print(f"  Samples: {len(y_val)}, Positive: {np.sum(y_val==1)}, Negative: {np.sum(y_val==0)}")
    
    # Evaluate each model
    for name, clf in models.items():
        try:
            # Apply scaling if needed
            if name in SCALING_MODELS and name in scalers:
                Xv = scalers[name].transform(X_val)
            else:
                Xv = X_val
            
            # Get predictions
            y_prob = clf.predict_proba(Xv)[:, 1]
            
            # Calculate metrics with fixed threshold
            y_pred = (y_prob >= FIXED_THRESHOLD).astype(int)
            
            try:
                auc = roc_auc_score(y_val, y_prob)
            except:
                auc = float("nan")
            
            ap = average_precision_score(y_val, y_prob)
            f1 = f1_score(y_val, y_pred, zero_division=0)
            prec = precision_score(y_val, y_pred, zero_division=0)
            rec = recall_score(y_val, y_pred, zero_division=0)
            spec = recall_score(y_val, y_pred, pos_label=0, zero_division=0)
            
            result = {
                'val_set': vname,
                'model': name,
                'auc': auc,
                'ap': ap,
                'f1': f1,
                'precision': prec,
                'recall': rec,
                'specificity': spec,
                'threshold': FIXED_THRESHOLD
            }
            all_results.append(result)
            
            print(f"    {name:25s} AUC={auc:.4f} F1={f1:.4f} P={prec:.4f} R={rec:.4f} Spec={spec:.4f}")
            
        except Exception as e:
            print(f"    {name:25s} ERROR: {e}")

# ========== 6. Save Results ==========
print("\n[6] Saving results...")

results_df = pd.DataFrame(all_results)
results_df.to_csv(os.path.join(OUTPUT_DIR, 'validation_results.csv'), index=False)

# Calculate average performance across validation sets
avg_results = results_df.groupby('model').agg({
    'auc': 'mean',
    'f1': 'mean',
    'precision': 'mean',
    'recall': 'mean',
    'specificity': 'mean'
}).round(4)

avg_results = avg_results.sort_values('auc', ascending=False)
avg_results.to_csv(os.path.join(OUTPUT_DIR, 'average_performance.csv'))

print("\nAverage Performance Across 3 Validation Datasets:")
print(avg_results.to_string())

# ========== 7. Summary ==========
print("\n" + "=" * 70)
print("Evaluation Complete!")
print("=" * 70)
print(f"  Models evaluated: {len(models)}")
print(f"  Validation datasets: {len(val_sets)}")
print(f"  Best model (AUC): {avg_results.index[0]} ({avg_results['auc'].max():.4f})")
print(f"  Results saved to: {OUTPUT_DIR}")
