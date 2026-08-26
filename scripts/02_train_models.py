# -*- coding: utf-8 -*-
"""
Train 13 Classifiers for ADPr Prediction
Uses 337 features with default hyperparameters
Fixed threshold: 0.5 (no optimization on validation data)
"""
import pandas as pd
import numpy as np
import pickle
import json
import os
import time
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score, average_precision_score
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.ensemble import (RandomForestClassifier, GradientBoostingClassifier,
    AdaBoostClassifier, ExtraTreesClassifier, BaggingClassifier)
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier
import warnings
warnings.filterwarnings('ignore')

# ========== Configuration ==========
DATA_DIR = r'E:\incoming\ADPr\high_quality_dataset_final'
OUTPUT_DIR = r'E:\incoming\ADPr\ADPr_model_final'
FIXED_THRESHOLD = 0.5

# Create output directories
os.makedirs(os.path.join(OUTPUT_DIR, 'models'), exist_ok=True)
os.makedirs(os.path.join(OUTPUT_DIR, 'results'), exist_ok=True)

print("=" * 70)
print("ADPr Prediction Model Training")
print("=" * 70)

# ========== 1. Load Training Data ==========
print("\n[1] Loading training data...")

train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
orig = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
train['protein_id'] = orig['protein_id'].values
train['position'] = orig['position'].values

# Define feature columns (exclude metadata)
meta = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
feat_cols = [c for c in train.columns if c not in meta]

X_train = train[feat_cols].values
y_train = train['label'].values

# Filter to binary labels only
mask = np.isin(y_train, [0, 1])
X_train, y_train = X_train[mask], y_train[mask]

# Handle NaN and Inf
X_train = np.nan_to_num(np.where(np.isinf(X_train), np.nan, X_train), nan=0.0)

print(f"  Training samples: {X_train.shape[0]}")
print(f"  Features: {X_train.shape[1]}")
print(f"  Positive: {np.sum(y_train == 1)}, Negative: {np.sum(y_train == 0)}")

# ========== 2. Define Models ==========
print("\n[2] Defining models...")

# Models that require feature scaling
SCALING_MODELS = {"Logistic_Regression", "KNN", "Naive_Bayes", "SVM", "MLP", "SGD"}

# All 13 models with default hyperparameters
ALL_MODELS = {
    "XGBoost": XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42, 
        n_jobs=-1, eval_metric="logloss"
    ),
    "LightGBM": LGBMClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.1,
        subsample=0.8, colsample_bytree=0.8, random_state=42, 
        n_jobs=-1, verbose=-1
    ),
    "CatBoost": CatBoostClassifier(
        iterations=200, depth=6, learning_rate=0.1,
        random_state=42, verbose=False
    ),
    "GradientBoosting": GradientBoostingClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.1,
        subsample=0.8, random_state=42
    ),
    "RandomForest": RandomForestClassifier(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    ),
    "ExtraTrees": ExtraTreesClassifier(
        n_estimators=200, max_depth=15, random_state=42, n_jobs=-1
    ),
    "AdaBoost": AdaBoostClassifier(
        n_estimators=200, learning_rate=0.1, random_state=42
    ),
    "DecisionTree": DecisionTreeClassifier(
        max_depth=10, random_state=42
    ),
    "LogisticRegression": LogisticRegression(
        max_iter=1000, random_state=42
    ),
    "KNN": KNeighborsClassifier(
        n_neighbors=5, n_jobs=-1
    ),
    "NaiveBayes": GaussianNB(),
    "SGD": SGDClassifier(
        loss="modified_huber", max_iter=1000, random_state=42
    ),
    "Bagging": BaggingClassifier(
        n_estimators=100, random_state=42, n_jobs=-1
    ),
}

print(f"  Total models: {len(ALL_MODELS)}")

# ========== 3. Train All Models ==========
print("\n[3] Training models...")

trained = {}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
cv_results = []

for name, clf in ALL_MODELS.items():
    needs_scale = name in SCALING_MODELS
    t0 = time.time()
    
    try:
        if needs_scale:
            scaler = StandardScaler()
            Xs = scaler.fit_transform(X_train)
            clf.fit(Xs, y_train)
            cv_scores = cross_val_score(clf, Xs, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            trained[name] = (clf, scaler)
        else:
            scaler = None
            clf.fit(X_train, y_train)
            cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
            trained[name] = (clf, None)
        
        elapsed = time.time() - t0
        cv_results.append({
            "model": name, 
            "cv_auc_mean": cv_scores.mean(), 
            "cv_auc_std": cv_scores.std()
        })
        print(f"  {name:25s} CV AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std():.4f}) [{elapsed:.1f}s]")
        
    except Exception as e:
        print(f"  {name:25s} FAILED: {e}")

# ========== 4. Save Models ==========
print("\n[4] Saving models...")

for name, (clf, scaler) in trained.items():
    # Save model
    model_path = os.path.join(OUTPUT_DIR, 'models', f'model_{name}.pkl')
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)
    
    # Save scaler if exists
    if scaler:
        scaler_path = os.path.join(OUTPUT_DIR, 'models', f'scaler_{name}.pkl')
        with open(scaler_path, 'wb') as f:
            pickle.dump(scaler, f)

# Save feature names
with open(os.path.join(OUTPUT_DIR, 'models', 'feature_names.pkl'), 'wb') as f:
    pickle.dump(feat_cols, f)

print(f"  Saved {len(trained)} models to {os.path.join(OUTPUT_DIR, 'models')}")

# ========== 5. Save CV Results ==========
print("\n[5] Saving cross-validation results...")

cv_df = pd.DataFrame(cv_results).sort_values("cv_auc_mean", ascending=False)
cv_df.to_csv(os.path.join(OUTPUT_DIR, 'results', 'cv_results.csv'), index=False)

print("\nTraining Set 5-Fold Cross-Validation:")
print(cv_df.to_string(index=False, float_format="%.4f"))

# ========== 6. Summary ==========
print("\n" + "=" * 70)
print("Training Complete!")
print("=" * 70)
print(f"  Models trained: {len(trained)}")
print(f"  Features used: {len(feat_cols)}")
print(f"  Training samples: {len(y_train)}")
print(f"  Best CV AUC: {cv_df['cv_auc_mean'].max():.4f} ({cv_df.iloc[0]['model']})")

# Save training manifest
manifest = {
    "n_features": len(feat_cols),
    "n_samples": len(y_train),
    "n_positive": int(np.sum(y_train == 1)),
    "n_negative": int(np.sum(y_train == 0)),
    "models": list(trained.keys()),
    "n_models": len(trained),
    "cv_results": cv_df.to_dict("records"),
    "fixed_threshold": FIXED_THRESHOLD,
}

with open(os.path.join(OUTPUT_DIR, 'results', 'training_manifest.json'), 'w', encoding='utf-8') as f:
    json.dump(manifest, f, indent=2, ensure_ascii=False)

print(f"\nResults saved to {os.path.join(OUTPUT_DIR, 'results')}")
