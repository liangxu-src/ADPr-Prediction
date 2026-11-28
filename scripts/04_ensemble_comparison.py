# -*- coding: utf-8 -*-
"""
04 Ensemble comparison — five strategies, all with fixed members.

"""
import os
import pickle

import numpy as np
import pandas as pd
from sklearn.metrics import (balanced_accuracy_score, f1_score,
                             matthews_corrcoef, precision_score, recall_score,
                             roc_auc_score)

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA_DIR = os.path.join(ROOT, 'data')
MODEL_DIR = os.path.join(ROOT, 'models_balanced')
RESULT_DIR = os.path.join(ROOT, 'results')
CV_CSV = os.path.join(RESULT_DIR, '5fold_cv_training_results.csv')   # written by 02

META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
VAL_FILES = {'2021-Cells': '2021-cells_with_new_features.csv',
             '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
             '2016-nc': '2016-nc_with_new_features.csv'}
VAL_ORDER = ['2021-Cells', '2021-nc-HPF1', '2016-nc']
THRESHOLD = 0.5

ALL13 = ['XGBoost', 'LightGBM', 'CatBoost', 'GradientBoosting', 'RandomForest',
         'ExtraTrees', 'Bagging', 'LogisticRegression', 'AdaBoost', 'SGD',
         'DecisionTree', 'KNN', 'NaiveBayes']
SCALED = {'KNN', 'LogisticRegression', 'SGD'}
ORDER = ['Average', 'Weighted (CV AUC)', 'Median', 'Top-3 Average', 'Top-5 Average']


def _clean(X):
    return np.nan_to_num(np.where(np.isinf(X), np.nan, X), nan=0.0)


def load_pool():
    """21,540-row training pool + the 337 shared feature columns (train order)."""
    train = pd.read_csv(os.path.join(DATA_DIR, 'train_features_with_new.csv'), low_memory=False)
    orig = pd.read_csv(os.path.join(DATA_DIR, 'train_features.csv'), low_memory=False)
    train['protein_id'] = orig['protein_id'].values
    train['position'] = orig['position'].values
    train = train[train['label'].isin([0, 1])]
    all_feat = [c for c in train.columns if c not in META]
    tv = pd.read_csv(os.path.join(DATA_DIR, VAL_FILES['2021-Cells']), low_memory=False)
    val_feat = [c for c in tv.columns if c not in META]
    feat = [c for c in all_feat if c in val_feat]
    return train, feat


def load_val(feat):
    out = {}
    for tag, f in VAL_FILES.items():
        df = pd.read_csv(os.path.join(DATA_DIR, f), low_memory=False)
        df = df[df['label'].isin([0, 1])]
        out[tag] = (_clean(df[feat].values.astype(float)), df['label'].values.astype(int))
    return out


def metrics(y_true, prob, thr=THRESHOLD):
    pred = (prob >= thr).astype(int)
    tn = int(((y_true == 0) & (pred == 0)).sum())
    fp = int(((y_true == 0) & (pred == 1)).sum())
    return {
        'AUC': roc_auc_score(y_true, prob),
        'F1': f1_score(y_true, pred, zero_division=0),
        'Precision': precision_score(y_true, pred, zero_division=0),
        'Recall': recall_score(y_true, pred, zero_division=0),
        'Specificity': tn / (tn + fp) if (tn + fp) else float('nan'),
        'MCC': matthews_corrcoef(y_true, pred),
        'Balanced_Accuracy': balanced_accuracy_score(y_true, pred),
    }


# ---------- data & probabilities ----------
train, feat = load_pool()
del train                                    # pool columns only define the feature set
val = load_val(feat)

proba = {}
for name in ALL13:
    with open(os.path.join(MODEL_DIR, 'model_%s.pkl' % name), 'rb') as fh:
        m = pickle.load(fh)
    sc = None
    if name in SCALED:
        sp_path = os.path.join(MODEL_DIR, 'scaler_%s.pkl' % name)
        if os.path.exists(sp_path):
            with open(sp_path, 'rb') as fh:
                sc = pickle.load(fh)
    proba[name] = {}
    for tag in VAL_ORDER:
        X = val[tag][0]
        proba[name][tag] = m.predict_proba(sc.transform(X) if sc else X)[:, 1]
    print('scored %s' % name)

# ---------- fixed members from the training CV ranking (written by 02) ----------
cv = pd.read_csv(CV_CSV).set_index('Model')['CV AUC']
rank = sorted(ALL13, key=lambda n: -float(cv[n]))
top3, top5 = rank[:3], rank[:5]
print('\nTraining CV ranking: %s' % ' > '.join(rank[:6]))
print('Top-3 = %s | Top-5 = %s' % (top3, top5))

weights = {n: float(cv[n]) / float(sum(cv[k] for k in ALL13)) for n in ALL13}


def strategy_prob(strat, tag):
    if strat == 'Average':
        return np.mean([proba[n][tag] for n in ALL13], axis=0), ALL13
    if strat == 'Weighted (CV AUC)':
        return sum(weights[n] * proba[n][tag] for n in ALL13), ALL13
    if strat == 'Median':
        return np.median([proba[n][tag] for n in ALL13], axis=0), ALL13
    if strat == 'Top-3 Average':
        return np.mean([proba[n][tag] for n in top3], axis=0), top3
    if strat == 'Top-5 Average':
        return np.mean([proba[n][tag] for n in top5], axis=0), top5
    raise ValueError(strat)


# ---------- single-model anchor: CV rank-1 (same validation-free rule) ----------
cv_top1 = rank[0]
single_metrics = {}
for tag in VAL_ORDER:
    single_metrics[tag] = metrics(val[tag][1], proba[cv_top1][tag])

# ---------- compute the five strategies ----------
rows = []
for strat in ORDER:
    acc = {k: [] for k in ['AUC', 'F1', 'Precision', 'Recall', 'Specificity',
                           'MCC', 'Balanced_Accuracy']}
    sel = None
    for tag in VAL_ORDER:
        p, sel = strategy_prob(strat, tag)
        yv = val[tag][1]
        mm = metrics(yv, p)
        for k in acc:
            acc[k].append(mm[k])
        rows.append({'Ensemble': strat, 'Dataset': tag, 'Members': ','.join(sel),
                     'n_members': len(sel), **mm,
                     'single_%s_AUC' % cv_top1: single_metrics[tag]['AUC'],
                     'dAUC_vs_single': mm['AUC'] - single_metrics[tag]['AUC']})
    avg = {k: float(np.mean(v)) for k, v in acc.items()}
    rows.append({'Ensemble': strat, 'Dataset': '3 datasets', 'Members': ','.join(sel),
                 'n_members': len(sel), **avg,
                 'single_%s_AUC' % cv_top1: float(np.mean([single_metrics[t]['AUC']
                                                           for t in VAL_ORDER])),
                 'dAUC_vs_single': float('nan')})

new = pd.DataFrame(rows)
out_csv = os.path.join(RESULT_DIR, 'ensemble_5strategies_fixed_members.csv')
new.to_csv(out_csv, index=False, float_format='%.6f')
print('\nSaved %s' % out_csv)

# ---------- console report ----------
piv = new.set_index(['Ensemble', 'Dataset'])
print('\n' + '=' * 108)
print('Ensemble performance (fixed members; threshold %.1f)' % THRESHOLD)
print('=' * 108)
print('  %-20s %-12s %8s %8s %8s %8s %8s %8s %8s' %
      ('Ensemble', 'Dataset', 'AUC', 'F1', 'Prec', 'Rec', 'Spec', 'MCC', 'BACC'))
for strat in ORDER:
    for ds in VAL_ORDER + ['3 datasets']:
        try:
            r = piv.loc[(strat, ds)]
        except KeyError:
            continue
        print('  %-20s %-12s %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f %8.4f' %
              (strat, ds, r['AUC'], r['F1'], r['Precision'], r['Recall'],
               r['Specificity'], r['MCC'], r['Balanced_Accuracy']))

print('\n' + '=' * 108)
print('Gain over the single best model under the same rule (CV rank-1 = %s)' % cv_top1)
print('=' * 108)
print('  %-18s %-12s %s' % ('Strategy', 'Dataset', 'd(AUC) vs single'))
for strat in ORDER:
    for ds in VAL_ORDER:
        r = piv.loc[(strat, ds)]
        print('  %-18s %-12s %+0.4f' % (strat, ds, r['dAUC_vs_single']))
    r = piv.loc[(strat, '3 datasets')]
    print('  %-18s %-12s %+0.4f   (mean over datasets)' % (strat, '3 datasets', r['dAUC_vs_single']))

sm = {t: single_metrics[t]['AUC'] for t in VAL_ORDER}
print('\n  single %s AUC: %.4f / %.4f / %.4f (three datasets)'
      % (cv_top1, sm['2021-Cells'], sm['2021-nc-HPF1'], sm['2016-nc']))
print('\nDONE!')
