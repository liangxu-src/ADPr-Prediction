# -*- coding: utf-8 -*-
"""
02 Train the 13 classifiers.

"""
import os
import pickle
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier,
                              ExtraTreesClassifier, GradientBoostingClassifier,
                              RandomForestClassifier)
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.model_selection import cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

import lightgbm as lgb
import xgboost as xgb
from catboost import CatBoostClassifier

import warnings
warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                 # repository root (scripts/..)
DATA_DIR = os.path.join(ROOT, 'data')
MODEL_DIR = os.path.join(ROOT, 'models_balanced')
RESULT_DIR = os.path.join(ROOT, 'results')
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']

print("=" * 70)
print("5-FOLD CV TRAINING - 13 MODELS - 1:1 BALANCED (10,974)")
print("=" * 70)

# ---------- data ----------
print("\nLoading training data...")
train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
orig = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
train['protein_id'] = orig['protein_id'].values
train['position'] = orig['position'].values
train = train[train['label'].isin([0, 1])]

all_feat_cols = [c for c in train.columns if c not in META]

# feature set = intersection with the validation columns (train column order) -> 337
ref_val = pd.read_csv(os.path.join(DATA_DIR, '2021-cells_with_new_features.csv'), low_memory=False)
val_feat_cols = [c for c in ref_val.columns if c not in META]
common_feats = [c for c in all_feat_cols if c in val_feat_cols]

print("Features: %d" % len(common_feats))
print("Original pool: pos=%d, neg=%d" % (
    int((train['label'] == 1).sum()), int((train['label'] == 0).sum())))

# ---------- 1:1 balance (exactly as released) ----------
pos = train[train['label'] == 1]
neg = train[train['label'] == 0]
np.random.seed(42)
neg_sampled = neg.sample(n=len(pos), random_state=42)
balanced = pd.concat([pos, neg_sampled]).sample(frac=1, random_state=42)

X_train = balanced[common_feats].values.astype(float)
y_train = balanced['label'].values.astype(int)
X_train = np.nan_to_num(np.where(np.isinf(X_train), np.nan, X_train), nan=0.0)

print("Balanced: %d (pos=%d, neg=%d)" % (
    len(y_train), int((y_train == 1).sum()), int((y_train == 0).sum())))

# ---------- models (Table S7 hyperparameters) ----------
models = {
    'LightGBM': lgb.LGBMClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=6,
        num_leaves=31, min_child_samples=20, subsample=0.8,
        colsample_bytree=0.8, random_state=42, verbose=-1, n_jobs=-1),
    'GradientBoosting': GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=5,
        subsample=0.8, random_state=42),
    'XGBoost': xgb.XGBClassifier(
        n_estimators=300, learning_rate=0.1, max_depth=6,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        use_label_encoder=False, eval_metric='logloss', n_jobs=-1),
    'CatBoost': CatBoostClassifier(
        iterations=300, learning_rate=0.1, depth=6, random_state=42, verbose=0),
    'RandomForest': RandomForestClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1),
    'ExtraTrees': ExtraTreesClassifier(
        n_estimators=200, max_depth=15, min_samples_split=5,
        min_samples_leaf=2, random_state=42, n_jobs=-1),
    'Bagging': BaggingClassifier(
        n_estimators=100, max_samples=0.8, max_features=0.8,
        random_state=42, n_jobs=-1),
    'AdaBoost': AdaBoostClassifier(
        n_estimators=200, learning_rate=0.1, random_state=42),
    'NaiveBayes': GaussianNB(var_smoothing=0.1),
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=42),
    'DecisionTree': DecisionTreeClassifier(
        max_depth=10, min_samples_split=5, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5, n_jobs=-1),
    'SGD': SGDClassifier(loss='modified_huber', max_iter=1000, random_state=42),
}

need_scaling = ['KNN', 'LogisticRegression', 'SGD']

# ---------- 5-fold CV (fold-internal scaling via Pipeline) + final fit ----------
results = []
for name, clf in models.items():
    print("\n%s:" % name)
    t0 = time.time()

    if name in need_scaling:
        cv_estimator = Pipeline([('scaler', StandardScaler()), ('clf', clf)])
    else:
        cv_estimator = clf

    cv_results = cross_validate(
        cv_estimator, X_train, y_train, cv=5,
        scoring=['roc_auc', 'f1', 'precision', 'recall'],
        n_jobs=-1, return_train_score=False)

    auc_mean = cv_results['test_roc_auc'].mean()
    auc_std = cv_results['test_roc_auc'].std()
    f1_mean = cv_results['test_f1'].mean()
    prec_mean = cv_results['test_precision'].mean()
    rec_mean = cv_results['test_recall'].mean()
    train_time = time.time() - t0

    # final artifacts on the full balanced set (full-data scaler + classifier)
    if name in need_scaling:
        scaler = StandardScaler()
        X_final = scaler.fit_transform(X_train)
        with open(os.path.join(MODEL_DIR, 'scaler_%s.pkl' % name), 'wb') as f:
            pickle.dump(scaler, f)
    else:
        X_final = X_train
    clf.fit(X_final, y_train)
    model_path = os.path.join(MODEL_DIR, 'model_%s.pkl' % name)
    with open(model_path, 'wb') as f:
        pickle.dump(clf, f)

    results.append({
        'Model': name,
        'CV AUC': auc_mean, 'CV AUC Std': auc_std,
        'CV F1': f1_mean, 'CV Precision': prec_mean, 'CV Recall': rec_mean,
        'Train Time (s)': train_time, 'Saved': model_path,
    })

    print("  AUC: %.4f (+/- %.4f)" % (auc_mean, auc_std))
    print("  F1:  %.4f  Prec: %.4f  Recall: %.4f" % (f1_mean, prec_mean, rec_mean))
    print("  Time: %.1fs" % train_time)
    print("  Saved: %s" % model_path)

# ---------- summary ----------
print("\n" + "=" * 70)
print("5-FOLD CV RESULTS (sorted by AUC)")
print("=" * 70)
print("%-20s %8s %8s %8s %8s %8s" % ("Model", "AUC", "Std", "F1", "Prec", "Recall"))
print("-" * 70)
for r in sorted(results, key=lambda x: x['CV AUC'], reverse=True):
    print("%-20s %8.4f %8.4f %8.4f %8.4f %8.4f" % (
        r['Model'], r['CV AUC'], r['CV AUC Std'], r['CV F1'],
        r['CV Precision'], r['CV Recall']))

df = pd.DataFrame(results)
df = df[['Model', 'CV AUC', 'CV AUC Std', 'CV F1', 'CV Precision',
         'CV Recall', 'Train Time (s)']]
df = df.sort_values('CV AUC', ascending=False).reset_index(drop=True)
csv_path = os.path.join(RESULT_DIR, '5fold_cv_training_results.csv')
df.to_csv(csv_path, index=False)
print("\nSaved %s" % csv_path)
print("\nDONE!  (Top-3 / Top-5 ensemble members used by 04 are fixed by this ranking)")
