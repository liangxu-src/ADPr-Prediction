# -*- coding: utf-8 -*-
"""
Compare 5 Ensemble Methods for ADPr Prediction
Average, Weighted, Top-3, Top-5, Median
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

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("Ensemble Methods Comparison")
print("=" * 70)

# ========== 1. Load Validation Data ==========
print("\n[1] Loading validation data...")

val_files = {
    '2021-cells': '2021-cells_with_new_features.csv',
    '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
    '2016-nc': '2016-nc_with_new_features.csv',
}

val_data = {}
for name, f in val_files.items():
    path = os.path.join(DATA_DIR, f)
    if os.path.exists(path):
        df = pd.read_csv(path, low_memory=False)
        val_data[name] = df
        print(f"  Loaded {name}: {len(df)} samples")

# ========== 2. Prepare Features ==========
print("\n[2] Preparing features...")

meta = ['protein_id', 'position', 'amino_acid', 'label', 'study', 'sequence_window']
train_cols_all = [c for c in val_data[list(val_data.keys())[0]].columns if c not in meta]

# Get common features across all validation sets
val_all_cols = set()
for df in val_data.values():
    val_cols = [c for c in df.columns if c not in meta + ['study']]
    val_all_cols.update(val_cols)
common_cols = [c for c in train_cols_all if c in val_all_cols]

print(f"  Common features: {len(common_cols)}")

# ========== 3. Load Models ==========
print("\n[3] Loading models...")

model_files = {
    'XGBoost': 'model_XGBoost.pkl',
    'LightGBM': 'model_LightGBM.pkl',
    'CatBoost': 'model_CatBoost.pkl',
    'GradientBoosting': 'model_GradientBoosting.pkl',
    'RandomForest': 'model_RandomForest.pkl',
    'ExtraTrees': 'model_ExtraTrees.pkl',
    'AdaBoost': 'model_AdaBoost.pkl',
    'KNN': 'model_KNN.pkl',
    'NaiveBayes': 'model_NaiveBayes.pkl',
    'SGD': 'model_SGD.pkl',
    'LogisticRegression': 'model_LogisticRegression.pkl',
    'Bagging': 'model_Bagging.pkl',
}

models = {}
for name, f in model_files.items():
    path = os.path.join(MODEL_DIR, f)
    if os.path.exists(path):
        with open(path, 'rb') as fh:
            model = pickle.load(fh)
        if hasattr(model, 'predict_proba'):
            models[name] = model
            print(f"  Loaded {name}")

print(f"  Total models: {len(models)}")

# ========== 4. Get Predictions from All Models ==========
print("\n[4] Getting predictions from all models...")

results = {}
for val_name, df in val_data.items():
    print(f"\n  --- {val_name} ---")
    
    X_val = df[common_cols].fillna(0).values
    y_val = df['label'].values
    
    probs = {}
    for name, model in models.items():
        probs[name] = model.predict_proba(X_val)[:, 1]
    
    # Method 1: Average probabilities (equal weight)
    avg_prob = np.mean(list(probs.values()), axis=0)
    
    # Method 2: Weighted average (by AUC on this validation set)
    weights = {}
    for name in models:
        weights[name] = roc_auc_score(y_val, probs[name])
    total_w = sum(weights.values())
    weighted_prob = sum(probs[n] * weights[n] / total_w for n in models)
    
    # Method 3: Top 3 models (XGBoost, CatBoost, GradientBoosting)
    top3_prob = (probs['XGBoost'] + probs['CatBoost'] + probs['GradientBoosting']) / 3
    
    # Method 4: Top 5 models
    top5_names = ['XGBoost', 'CatBoost', 'ExtraTrees', 'GradientBoosting', 'LogisticRegression']
    top5_prob = sum(probs[n] for n in top5_names) / len(top5_names)
    
    # Method 5: Median
    median_prob = np.median(list(probs.values()), axis=0)
    
    # Evaluate each ensemble method
    results[val_name] = {}
    for method_name, prob in [
        ('Average', avg_prob),
        ('Weighted', weighted_prob),
        ('Top3', top3_prob),
        ('Top5', top5_prob),
        ('Median', median_prob),
    ]:
        y_pred = (prob >= FIXED_THRESHOLD).astype(int)
        
        try:
            auc = roc_auc_score(y_val, prob)
        except:
            auc = float("nan")
        
        results[val_name][method_name] = {
            'AUC': round(auc, 4),
            'F1': round(f1_score(y_val, y_pred, zero_division=0), 4),
            'Precision': round(precision_score(y_val, y_pred, zero_division=0), 4),
            'Recall': round(recall_score(y_val, y_pred, zero_division=0), 4),
            'Specificity': round(recall_score(y_val, y_pred, pos_label=0, zero_division=0), 4),
        }
    
    # Also get XGBoost single model performance for comparison
    xgb_prob = probs['XGBoost']
    xgb_pred = (xgb_prob >= FIXED_THRESHOLD).astype(int)
    results[val_name]['XGBoost_single'] = {
        'AUC': round(roc_auc_score(y_val, xgb_prob), 4),
        'F1': round(f1_score(y_val, xgb_pred, zero_division=0), 4),
        'Precision': round(precision_score(y_val, xgb_pred, zero_division=0), 4),
        'Recall': round(recall_score(y_val, xgb_pred, zero_division=0), 4),
        'Specificity': round(recall_score(y_val, xgb_pred, pos_label=0, zero_division=0), 4),
    }

# ========== 5. Print Results ==========
print("\n" + "=" * 70)
print("Ensemble Methods Comparison Results")
print("=" * 70)

for method_name in ['Average', 'Weighted', 'Top3', 'Top5', 'Median']:
    print(f"\n{method_name}:")
    for val_name in ['2021-cells', '2021-nc-HPF1', '2016-nc']:
        m = results[val_name][method_name]
        print(f"  {val_name}: AUC={m['AUC']:.4f}  F1={m['F1']:.4f}  Precision={m['Precision']:.4f}  Recall={m['Recall']:.4f}  Specificity={m['Specificity']:.4f}")

# Compare with single best model (XGBoost)
print("\n" + "=" * 70)
print("Comparison with Single Best Model (XGBoost)")
print("=" * 70)

for val_name in ['2021-cells', '2021-nc-HPF1', '2016-nc']:
    print(f"\n{val_name}:")
    single = results[val_name]['XGBoost_single']
    print(f"  {'XGBoost_single':15} AUC={single['AUC']:.4f}  F1={single['F1']:.4f}")
    for method_name in ['Average', 'Weighted', 'Top3', 'Top5', 'Median']:
        m = results[val_name][method_name]
        print(f"  {method_name:15} AUC={m['AUC']:.4f}  F1={m['F1']:.4f}")

# ========== 6. Calculate Average Across Datasets ==========
print("\n" + "=" * 70)
print("Average Performance Across 3 Validation Datasets")
print("=" * 70)

avg_by_method = {}
for method_name in ['XGBoost_single', 'Average', 'Weighted', 'Top3', 'Top5', 'Median']:
    aucs = [results[v][method_name]['AUC'] for v in ['2021-cells', '2021-nc-HPF1', '2016-nc']]
    f1s = [results[v][method_name]['F1'] for v in ['2021-cells', '2021-nc-HPF1', '2016-nc']]
    avg_by_method[method_name] = {
        'Avg_AUC': round(np.mean(aucs), 4),
        'Avg_F1': round(np.mean(f1s), 4)
    }

avg_df = pd.DataFrame(avg_by_method).T
avg_df = avg_df.sort_values('Avg_AUC', ascending=False)
print(avg_df.to_string())

# ========== 7. Save Results ==========
print("\n[7] Saving results...")

# Save detailed results
with open(os.path.join(OUTPUT_DIR, 'ensemble_comparison.json'), 'w') as f:
    json.dump(results, f, indent=2)

# Save average results
avg_df.to_csv(os.path.join(OUTPUT_DIR, 'ensemble_average.csv'))

print(f"\nResults saved to: {OUTPUT_DIR}")

# ========== 8. Summary ==========
print("\n" + "=" * 70)
print("Summary")
print("=" * 70)
print(f"  Best ensemble method: {avg_df.index[0]} (Avg AUC: {avg_df['Avg_AUC'].max():.4f})")
print(f"  Improvement over XGBoost_single: {avg_df['Avg_AUC'].max() - avg_df.loc['XGBoost_single', 'Avg_AUC']:.4f}")
print(f"  Fixed threshold: {FIXED_THRESHOLD}")
