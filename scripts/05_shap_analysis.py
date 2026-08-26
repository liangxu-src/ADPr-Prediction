# -*- coding: utf-8 -*-
"""
SHAP Feature Importance Analysis for ADPr Prediction
Identifies most predictive features and provides biological interpretability
"""
import pandas as pd
import numpy as np
import pickle
import json
import os
import shap
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings('ignore')

# ========== Configuration ==========
DATA_DIR = r'E:\incoming\ADPr\high_quality_dataset_final'
MODEL_DIR = r'E:\incoming\ADPr\ADPr_model_final\models'
OUTPUT_DIR = r'E:\incoming\ADPr\ADPr_model_final\results'

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("=" * 70)
print("SHAP Feature Importance Analysis")
print("=" * 70)

# ========== 1. Load Training Data ==========
print("\n[1] Loading training data...")

train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
orig_train = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
train['protein_id'] = orig_train['protein_id'].values
train['position'] = orig_train['position'].values

meta = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
feat_cols = [c for c in train.columns if c not in meta]

X = train[feat_cols].values
y = train['label'].values

# Filter to binary labels
mask = np.isin(y, [0, 1])
X, y = X[mask], y[mask]

# Handle NaN and Inf
X = np.nan_to_num(np.where(np.isinf(X), np.nan, X), nan=0.0)

print(f"  Training samples: {X.shape[0]}")
print(f"  Features: {X.shape[1]}")

# ========== 2. Train XGBoost Model ==========
print("\n[2] Training XGBoost model for SHAP analysis...")

model = XGBClassifier(
    n_estimators=200, max_depth=6, learning_rate=0.1,
    subsample=0.8, colsample_bytree=0.8, random_state=42,
    n_jobs=-1, eval_metric='logloss'
)
model.fit(X, y)
print("  XGBoost model trained")

# ========== 3. Calculate SHAP Values ==========
print("\n[3] Calculating SHAP values...")

# Use TreeExplainer for XGBoost
explainer = shap.TreeExplainer(model)

# Subsample for efficiency
n_samples = min(1000, X.shape[0])
np.random.seed(42)
sample_idx = np.random.choice(X.shape[0], n_samples, replace=False)
X_sample = X[sample_idx]

print(f"  Computing SHAP values for {n_samples} samples...")
shap_values = explainer.shap_values(X_sample)
print(f"  SHAP values shape: {shap_values.shape}")

# ========== 4. Feature Importance Ranking ==========
print("\n[4] Feature importance ranking...")
print("=" * 70)

# Calculate mean absolute SHAP values
shap_importance = np.abs(shap_values).mean(axis=0)

# Create importance DataFrame
shap_df = pd.DataFrame({
    'feature': feat_cols,
    'shap_importance': shap_importance
}).sort_values('shap_importance', ascending=False)

# Add rank
shap_df['rank'] = range(1, len(shap_df) + 1)

print("\nTop 30 Features (by SHAP importance):")
for i, (_, row) in enumerate(shap_df.head(30).iterrows()):
    print(f"  {row['rank']:3d}. {row['feature']:35s} {row['shap_importance']:.4f}")

# ========== 5. Feature Category Analysis ==========
print("\n[5] Feature category analysis...")
print("=" * 70)

# Define feature categories
categories = {
    'Positional (pos)': [f for f in feat_cols if f.startswith('pos_')],
    'AA composition (aa)': [f for f in feat_cols if f.startswith('aa_')],
    'Physicochemical': [f for f in feat_cols if any(x in f for x in ['mw', 'polarity', 'hydro', 'flex', 'charge', 'polar', 'hydrophobic'])],
    'BLOSUM62 (blosum)': [f for f in feat_cols if f.startswith('blosum_')],
    'pLDDT (plddt)': [f for f in feat_cols if f.startswith('plddt_')],
    'InterPro (dom)': [f for f in feat_cols if f.startswith('dom_') or f in ['n_dom', 'in_dom', 'n_dom_types', 'near_dom', 'dom_overlap']],
}

cat_importance = {}
for cat_name, cat_feats in categories.items():
    cat_imp = shap_df[shap_df['feature'].isin(cat_feats)]['shap_importance'].sum()
    cat_importance[cat_name] = cat_imp

total_imp = sum(cat_importance.values())
print("\nFeature Category Importance:")
for cat_name, cat_imp in sorted(cat_importance.items(), key=lambda x: -x[1]):
    pct = cat_imp / total_imp * 100 if total_imp > 0 else 0
    print(f"  {cat_name:25s}: {cat_imp:.4f} ({pct:.1f}%)")

# ========== 6. near_dom Analysis ==========
print("\n[6] near_dom feature analysis...")
print("=" * 70)

if 'near_dom' in feat_cols:
    near_dom_idx = feat_cols.index('near_dom')
    near_dom_shap = shap_values[:, near_dom_idx]
    near_dom_vals = X_sample[:, near_dom_idx]
    
    print(f"  near_dom feature:")
    print(f"    Value range: [{near_dom_vals.min():.2f}, {near_dom_vals.max():.2f}]")
    print(f"    SHAP value range: [{near_dom_shap.min():.4f}, {near_dom_shap.max():.4f}]")
    print(f"    Mean SHAP value: {np.mean(near_dom_shap):.4f}")
    
    # Bin analysis
    bins = [0, 5, 10, 20, 50, 100, 999]
    bin_labels = ['0-5', '5-10', '10-20', '20-50', '50-100', '>100']
    bin_indices = np.digitize(near_dom_vals, bins) - 1
    bin_indices = np.clip(bin_indices, 0, len(bin_labels) - 1)
    
    print(f"\n  near_dom distance vs SHAP value:")
    for i, label in enumerate(bin_labels):
        mask = bin_indices == i
        if mask.sum() > 0:
            avg_shap = near_dom_shap[mask].mean()
            print(f"    {label:10s}: n={mask.sum():4d}, avg_shap={avg_shap:.4f}")

# ========== 7. SHAP Summary Data ==========
print("\n[7] Preparing SHAP summary data...")
print("=" * 70)

# Top 20 features for summary plot
top_n = 20
top_features = shap_df.head(top_n)['feature'].tolist()
top_indices = [feat_cols.index(f) for f in top_features]

# Extract SHAP values for top features
shap_top = shap_values[:, top_indices]
X_top = X_sample[:, top_indices]

print(f"\nTop {top_n} features SHAP summary:")
for i, feat in enumerate(top_features):
    vals = shap_top[:, i]
    print(f"  {feat:35s}: mean={np.mean(vals):.4f}, std={np.std(vals):.4f}")

# ========== 8. Save Results ==========
print("\n[8] Saving results...")

# Save SHAP importance
shap_df.to_csv(os.path.join(OUTPUT_DIR, 'shap_importance.csv'), index=False)

# Save summary
summary = {
    'model': 'XGBoost',
    'n_samples': n_samples,
    'n_features': len(feat_cols),
    'top_10_features': shap_df.head(10)[['feature', 'shap_importance', 'rank']].to_dict('records'),
    'category_importance': {k: float(v) for k, v in cat_importance.items()},
    'category_percentages': {k: float(v / total_imp * 100) for k, v in cat_importance.items()},
}

if 'near_dom' in feat_cols:
    summary['near_dom_stats'] = {
        'mean_shap': float(np.mean(near_dom_shap)),
        'rank': int(shap_df[shap_df['feature'] == 'near_dom']['rank'].values[0])
    }

with open(os.path.join(OUTPUT_DIR, 'shap_summary.json'), 'w') as f:
    json.dump(summary, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to: {OUTPUT_DIR}")
print(f"  - shap_importance.csv")
print(f"  - shap_summary.json")

# ========== 9. Summary ==========
print("\n" + "=" * 70)
print("SHAP Analysis Complete!")
print("=" * 70)
print(f"  Top feature: {shap_df.iloc[0]['feature']} (SHAP: {shap_df.iloc[0]['shap_importance']:.4f})")
print(f"  Most important category: {max(cat_importance, key=cat_importance.get)}")
if 'near_dom' in feat_cols:
    near_dom_rank = shap_df[shap_df['feature'] == 'near_dom']['rank'].values[0]
    print(f"  near_dom rank: #{near_dom_rank}")
