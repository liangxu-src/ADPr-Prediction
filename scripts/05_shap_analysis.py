# -*- coding: utf-8 -*-
"""
05 SHAP / feature importance.

"""
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import shap

warnings.filterwarnings('ignore')

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, 'data')
MODEL_DIR = os.path.join(ROOT, 'models_balanced')
RESULT_DIR = os.path.join(ROOT, 'results')
os.makedirs(RESULT_DIR, exist_ok=True)

META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
INTERPRO_NAMES = {'n_dom', 'in_dom', 'n_dom_types', 'near_dom', 'dom_overlap'}
PHYSICO_NAMES = {
    'mean_hydrophobicity', 'std_hydrophobicity', 'median_hydrophobicity',
    'min_hydrophobicity', 'max_hydrophobicity', 'mean_volume', 'std_volume',
    'median_volume', 'min_volume', 'max_volume', 'net_charge',
    'positive_charged_ratio', 'negative_charged_ratio', 'mean_polarity',
    'mean_flexibility', 'polar_aa_ratio',
}

print("=" * 70)
print("SHAP IMPORTANCE - TWO SEPARATE TABLES (released models, 500 samples)")
print("=" * 70)

# ---------- balanced 337-feature training matrix ----------
train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
orig = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
train['protein_id'] = orig['protein_id'].values
train['position'] = orig['position'].values
train = train[train['label'].isin([0, 1])]

all_feat_cols = [c for c in train.columns if c not in META]
ref_val = pd.read_csv(os.path.join(DATA_DIR, '2021-cells_with_new_features.csv'), low_memory=False)
val_feat_cols = [c for c in ref_val.columns if c not in META]
common_feats = [c for c in all_feat_cols if c in val_feat_cols]

pos = train[train['label'] == 1]
neg = train[train['label'] == 0]
np.random.seed(42)
neg_sampled = neg.sample(n=len(pos), random_state=42)
balanced = pd.concat([pos, neg_sampled]).sample(frac=1, random_state=42)

X_train = balanced[common_feats].values.astype(float)
X_train = np.nan_to_num(np.where(np.isinf(X_train), np.nan, X_train), nan=0.0)

np.random.seed(42)
sample_idx = np.random.choice(len(X_train), min(500, len(X_train)), replace=False)
X_shap = X_train[sample_idx]

print("Features: %d, SHAP sample: %d" % (len(common_feats), len(X_shap)))

# ---------- released models ----------
models = {}
for name in ['LightGBM', 'GradientBoosting', 'XGBoost', 'CatBoost',
             'RandomForest', 'ExtraTrees', 'DecisionTree', 'AdaBoost',
             'LogisticRegression', 'SGD']:
    with open(os.path.join(MODEL_DIR, 'model_%s.pkl' % name), 'rb') as f:
        models[name] = pickle.load(f)


def get_category(feat):
    """Map a feature name to one of the eight blocks of Table S2."""
    if feat.startswith('pos_'):
        return 'Positional'
    if feat.startswith('aa_') and feat.endswith('_freq'):
        return 'AA Composition'
    if len(feat) == 2 and feat[0] == 'w' and feat[1].isupper():
        return 'Window Composition'
    if feat.startswith('blosum_'):
        return 'BLOSUM62'
    if feat.startswith('center_'):
        return 'Central Residue'
    if feat.startswith('plddt_'):
        return 'pLDDT'
    if feat in INTERPRO_NAMES:
        return 'InterPro Domains'
    if feat in PHYSICO_NAMES:
        return 'Physicochemical'
    return 'Other'


# ============================
# TABLE A: tree-based models
# ============================
print("\n" + "=" * 70)
print("TABLE A: TREE-BASED MODELS")
print("=" * 70)

tree_importance = {}

shap_models = ['LightGBM', 'GradientBoosting', 'XGBoost', 'CatBoost']
for name in shap_models:
    print("\nSHAP TreeExplainer for %s..." % name)
    model = models[name]
    try:
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(X_shap)
        if isinstance(shap_values, list):
            shap_values = shap_values[1]
        mean_shap = np.mean(np.abs(shap_values), axis=0)
        tree_importance[name] = mean_shap
        top_idx = int(np.argmax(mean_shap))
        print("  OK. Top: %s (%.4f)" % (common_feats[top_idx], mean_shap[top_idx]))
    except Exception as e:
        print("  Error: %s" % str(e)[:60])

fi_models = ['RandomForest', 'ExtraTrees', 'DecisionTree', 'AdaBoost']
for name in fi_models:
    print("\nfeature_importances_ for %s..." % name)
    model = models[name]
    try:
        importances = model.feature_importances_
        tree_importance[name] = importances
        top_idx = int(np.argmax(importances))
        print("  OK. Top: %s (%.4f)" % (common_feats[top_idx], importances[top_idx]))
    except Exception as e:
        print("  Error: %s" % str(e)[:60])

df_tree = pd.DataFrame(tree_importance, index=common_feats)
df_tree['Mean_Importance'] = df_tree.mean(axis=1)
df_tree = df_tree.sort_values('Mean_Importance', ascending=False)
df_tree['Category'] = df_tree.index.map(get_category)

print("\nTop 30 features (Tree-based):")
print("-" * 70)
print("%-35s %10s %20s" % ("Feature", "Mean Imp.", "Category"))
print("-" * 70)
for feat in df_tree.head(30).index:
    print("%-35s %10.4f %20s" % (feat, df_tree.loc[feat, 'Mean_Importance'],
                                 df_tree.loc[feat, 'Category']))

cols_a = ['Mean_Importance', 'Category'] + shap_models + fi_models
tree_csv = os.path.join(RESULT_DIR, 'Table7a_shap_tree_models.csv')
df_tree[cols_a].to_csv(tree_csv)
print("\nSaved %s" % tree_csv)

# ============================
# TABLE B: linear models (|coef|)
# ============================
print("\n" + "=" * 70)
print("TABLE B: LINEAR MODELS (Absolute Coefficients)")
print("=" * 70)

linear_models = ['LogisticRegression', 'SGD']
linear_coef = {}

for name in linear_models:
    print("\nExtracting coefficients from %s..." % name)
    model = models[name]
    try:
        importances = np.abs(model.coef_[0])
        linear_coef[name] = importances
        top_idx = int(np.argmax(importances))
        print("  OK. Top: %s (%.4f)" % (common_feats[top_idx], importances[top_idx]))
    except Exception as e:
        print("  Error: %s" % str(e)[:60])

df_linear = pd.DataFrame(linear_coef, index=common_feats)
df_linear['Mean_|Coef|'] = df_linear.mean(axis=1)
df_linear = df_linear.sort_values('Mean_|Coef|', ascending=False)
df_linear['Category'] = df_linear.index.map(get_category)

print("\nTop 30 features (Linear |Coef|):")
print("-" * 70)
print("%-35s %10s %20s" % ("Feature", "Mean |Coef|", "Category"))
print("-" * 70)
for feat in df_linear.head(30).index:
    print("%-35s %10.4f %20s" % (feat, df_linear.loc[feat, 'Mean_|Coef|'],
                                 df_linear.loc[feat, 'Category']))

cols_b = ['Mean_|Coef|', 'Category'] + linear_models
linear_csv = os.path.join(RESULT_DIR, 'Table7b_shap_linear_models.csv')
df_linear[cols_b].to_csv(linear_csv)
print("\nSaved %s" % linear_csv)

# ============================
# Category summary
# ============================
print("\n" + "=" * 70)
print("CATEGORY SUMMARY (counts must match Table S2: 20/20/16/255/14/4/3/5)")
print("=" * 70)

for label, dframe, col in [('Table A - Tree-based (SHAP/Importance)', df_tree, 'Mean_Importance'),
                           ('Table B - Linear (|Coef|)', df_linear, 'Mean_|Coef|')]:
    print("\n%s:" % label)
    print("-" * 55)
    cat = dframe.groupby('Category')[col].agg(['mean', 'sum', 'count'])
    cat = cat.sort_values('mean', ascending=False)
    print("%-24s %10s %10s %8s" % ("Category", "Mean", "Total", "Count"))
    for c in cat.index:
        print("%-24s %10.4f %10.4f %8d" % (c, cat.loc[c, 'mean'], cat.loc[c, 'sum'],
                                           int(cat.loc[c, 'count'])))

print("\nDONE!")
