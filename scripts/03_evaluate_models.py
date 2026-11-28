# -*- coding: utf-8 -*-
"""
03 Validate the 13 saved classifiers on the three external datasets.

"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             brier_score_loss, cohen_kappa_score,
                             confusion_matrix, f1_score, log_loss,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, 'data')
MODEL_DIR = os.path.join(ROOT, 'models_balanced')
RESULT_DIR = os.path.join(ROOT, 'results')
os.makedirs(RESULT_DIR, exist_ok=True)

META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']

# ---------- validation data (337 shared columns, train order) ----------
train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
train_feat_cols = [c for c in train.columns if c not in META]

val_files = {
    '2021-Cells': '2021-cells_with_new_features.csv',
    '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
    '2016-nc': '2016-nc_with_new_features.csv',
}
val_data = {}
for name, fname in val_files.items():
    df = pd.read_csv(os.path.join(DATA_DIR, fname), low_memory=False)
    df = df[df['label'].isin([0, 1])]
    val_feat_cols = [c for c in df.columns if c not in META]
    common = [c for c in train_feat_cols if c in val_feat_cols]
    X = df[common].values.astype(float)
    y = df['label'].values.astype(int)
    X = np.nan_to_num(np.where(np.isinf(X), np.nan, X), nan=0.0)
    val_data[name] = {'X': X, 'y': y}
print("Shared feature columns: %d" % len(common))

# ---------- models ----------
models = ['XGBoost', 'LightGBM', 'CatBoost', 'GradientBoosting', 'RandomForest',
          'ExtraTrees', 'Bagging', 'AdaBoost', 'LogisticRegression', 'KNN',
          'NaiveBayes', 'SGD', 'DecisionTree']
need_scaling = ['KNN', 'LogisticRegression', 'SGD']

rows = []
for mname in models:
    print('  %s...' % mname, end=' ')
    with open(os.path.join(MODEL_DIR, 'model_%s.pkl' % mname), 'rb') as f:
        model = pickle.load(f)
    scaler = None
    if mname in need_scaling:
        sp = os.path.join(MODEL_DIR, 'scaler_%s.pkl' % mname)
        if os.path.exists(sp):
            with open(sp, 'rb') as f:
                scaler = pickle.load(f)

    for ds_name, ds_info in val_data.items():
        X, y = ds_info['X'], ds_info['y']
        X_test = scaler.transform(X) if scaler else X
        y_pred = model.predict(X_test)
        y_proba = model.predict_proba(X_test)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y, y_pred).ravel()

        rows.append({
            'Model': mname, 'Dataset': ds_name,
            'AUC': roc_auc_score(y, y_proba),
            'F1': f1_score(y, y_pred),
            'Precision': precision_score(y, y_pred),
            'Recall': recall_score(y, y_pred),
            'Specificity': tn / (tn + fp) if (tn + fp) > 0 else 0,
            'MCC': matthews_corrcoef(y, y_pred),
            'Balanced_Accuracy': balanced_accuracy_score(y, y_pred),
            'AUPRC': average_precision_score(y, y_proba),
            'Log_Loss': log_loss(y, y_proba),
            'Brier_Score': brier_score_loss(y, y_proba),
            'Cohen_Kappa': cohen_kappa_score(y, y_pred),
            'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
        })
    print('done')

df = pd.DataFrame(rows)
main_csv = os.path.join(RESULT_DIR, 'validation_13models_3datasets.csv')
df.to_csv(main_csv, index=False)

metrics_cols = ['AUC', 'F1', 'Precision', 'Recall', 'Specificity', 'MCC',
                'Balanced_Accuracy', 'AUPRC', 'Log_Loss', 'Brier_Score', 'Cohen_Kappa']
summary = df.groupby('Model')[metrics_cols].mean().reset_index().sort_values('AUC', ascending=False)
summary.to_csv(os.path.join(RESULT_DIR, 'validation_3datasets_average.csv'), index=False)

for ds in val_files:
    sub = df[df['Dataset'] == ds].sort_values('AUC', ascending=False)
    fname = ds.replace('-', '_').replace(' ', '_')
    sub.to_csv(os.path.join(RESULT_DIR, 'validation_%s.csv' % fname), index=False)

print('\nSaved %s' % main_csv)
print('Saved validation_3datasets_average.csv (+ per-dataset files)')

# ---------- formatted output ----------
fmt = '{:20s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s} {:>7s}'
head = fmt.format('Model', 'AUC', 'F1', 'Prec', 'Rec', 'Spec', 'MCC')
titles = {'2021-Cells': 'TABLE 4a: Validation Performance - 2021-Cells',
          '2021-nc-HPF1': 'TABLE 4b: Validation Performance - 2021-nc-HPF1',
          '2016-nc': 'TABLE 4c: Validation Performance - 2016-nc'}
for ds, title in titles.items():
    print('\n' + '=' * 90)
    print(title)
    print('=' * 90)
    print(head)
    sub = df[df['Dataset'] == ds].sort_values('AUC', ascending=False)
    for _, r in sub.iterrows():
        print(fmt.format(r['Model'], '%.4f' % r['AUC'], '%.4f' % r['F1'],
                         '%.4f' % r['Precision'], '%.4f' % r['Recall'],
                         '%.4f' % r['Specificity'], '%.4f' % r['MCC']))

print('\n' + '=' * 90)
print('TABLE 4d: Average across 3 Validation Datasets')
print('=' * 90)
print(head)
for _, r in summary.iterrows():
    print(fmt.format(r['Model'], '%.4f' % r['AUC'], '%.4f' % r['F1'],
                     '%.4f' % r['Precision'], '%.4f' % r['Recall'],
                     '%.4f' % r['Specificity'], '%.4f' % r['MCC']))
