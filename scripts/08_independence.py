# -*- coding: utf-8 -*-

from __future__ import annotations

import json
import os
import pickle
import time

import numpy as np
import pandas as pd
import sklearn
import xgboost
from sklearn.metrics import (average_precision_score, balanced_accuracy_score,
                             confusion_matrix, f1_score, matthews_corrcoef,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

HERE = os.path.dirname(os.path.abspath(__file__))

DS = os.environ.get("ADPR_DATA_DIR", os.path.join(HERE, "..", "data"))
MODEL = os.path.join(os.environ.get("ADPR_MODEL_DIR", os.path.join(HERE, "..", "models_balanced")),
                     "model_XGBoost.pkl")
AN = os.environ.get("ADPR_OUT_DIR", os.path.join(HERE, "out"))
os.makedirs(AN, exist_ok=True)
RESP = os.environ.get("ADPR_SI_ROOT", HERE)

SEED = 42
META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
VAL = {'2021-Cells': '2021-cells_with_new_features.csv',
       '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
       '2016-nc': '2016-nc_with_new_features.csv'}
XGB_PARAMS = dict(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8,
                  colsample_bytree=0.8, random_state=SEED, n_jobs=-1, eval_metric='logloss')


QUOTED_B_AUC = {'2021-Cells': 0.8651, '2021-nc-HPF1': 0.8796, '2016-nc': 0.8043}
QUOTED_B_MEAN = 0.8497
QUOTED_C = {'AUC': 0.9730, 'AUPRC': 0.9203, 'F1': 0.8467, 'MCC': 0.7946}


def clean(x):
    return np.nan_to_num(np.where(np.isinf(x), np.nan, x), nan=0.0)


def metrics_of(y, proba, thr=0.5):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {
        'n': int(len(y)), 'n_pos': int((y == 1).sum()), 'n_neg': int((y == 0).sum()),
        'AUC': roc_auc_score(y, proba),
        'AUPRC': average_precision_score(y, proba),
        'F1': f1_score(y, pred, zero_division=0),
        'Precision': precision_score(y, pred, zero_division=0),
        'Recall': recall_score(y, pred, zero_division=0),
        'Specificity': tn / (tn + fp) if (tn + fp) else np.nan,
        'MCC': matthews_corrcoef(y, pred),
        'BalAcc': balanced_accuracy_score(y, pred),
        'TP': int(tp), 'TN': int(tn), 'FP': int(fp), 'FN': int(fn),
    }


# --------------------------------------------------------------------------- B
def run_b():
    train_cols = pd.read_csv(os.path.join(DS, 'train_features_with_new.csv'),
                             nrows=0).columns.tolist()
    val_cols0 = pd.read_csv(os.path.join(DS, VAL['2021-Cells']), nrows=0).columns.tolist()
    common = [c for c in train_cols if c in val_cols0 and c not in META]
    assert len(common) == 337, len(common)

    with open(MODEL, 'rb') as f:
        model = pickle.load(f)
    assert model.n_features_in_ == 337

    train = pd.read_csv(os.path.join(DS, 'train_features_with_new.csv'),
                        usecols=['protein_id', 'position', 'label'], low_memory=False)
    train = train[train['label'].isin([0, 1])]
    train_keys = set(zip(train.protein_id.astype(str), train.position.astype(int)))
    train_prot = set(train.protein_id.astype(str))

    rows = []
    for name, fn in VAL.items():
        d = pd.read_csv(os.path.join(DS, fn),
                        usecols=common + ['protein_id', 'position', 'label'], low_memory=False)
        d = d[d['label'].isin([0, 1])].reset_index(drop=True)
        X = clean(d[common].values)
        y = d['label'].values
        proba = model.predict_proba(X)[:, 1]
        keys = list(zip(d.protein_id.astype(str), d.position.astype(int)))
        seen = np.array([k in train_keys for k in keys])
        disjoint = ~d.protein_id.astype(str).isin(train_prot).values

        this_ds = {}
        for label, mask in [('all sites', np.ones(len(y), bool)),
                            ('proteins absent from training', disjoint),
                            ('proteins present in training', ~disjoint)]:
            if mask.sum() < 20 or len(set(y[mask])) < 2:
                continue
            m = metrics_of(y[mask], proba[mask])
            m.update({'dataset': name, 'subset': label,
                      'sites_identical_to_training': int(seen.sum())})
            rows.append(m)
            this_ds[label] = m
        a, dj = this_ds['all sites'], this_ds['proteins absent from training']
        print('  B %-14s all=%.4f  disjoint=%.4f (n=%d, pos=%d)' % (
            name, a['AUC'], dj['AUC'], dj['n'], dj['n_pos']), flush=True)

    df = pd.DataFrame(rows)
    cols = ['dataset', 'subset', 'n', 'n_pos', 'n_neg', 'AUC', 'AUPRC', 'F1',
            'Precision', 'Recall', 'Specificity', 'MCC', 'BalAcc', 'TP', 'TN',
            'FP', 'FN', 'sites_identical_to_training']
    df = df[[c for c in cols if c in df.columns]]
    return df


# --------------------------------------------------------------------------- C
def run_c():
    with open(os.path.join(DS, 'feature_names_v3.pkl'), 'rb') as f:
        feats = pickle.load(f)
    assert len(feats) == 337

    raw = pd.read_csv(os.path.join(DS, 'train_features_with_new.csv'),
                      usecols=feats + ['label', 'protein_id', 'position'], low_memory=False)
    raw = raw[raw['label'].isin([0, 1])].reset_index(drop=True)
    raw[feats] = raw[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    X, y = raw[feats].values, raw['label'].values
    assert len(y) == 21540, len(y)
    print('  C candidate pool n=%d (pos=%d neg=%d, ratio 1:%.4f)' % (
        len(y), (y == 1).sum(), (y == 0).sum(), (y == 0).sum() / (y == 1).sum()), flush=True)

    cv = StratifiedKFold(5, shuffle=True, random_state=SEED)
    rows = []
    for k, (tr, va) in enumerate(cv.split(X, y)):
        t0 = time.time()
        clf = XGBClassifier(**XGB_PARAMS)
        clf.fit(X[tr], y[tr])
        m = metrics_of(y[va], clf.predict_proba(X[va])[:, 1])
        m.update({'fold': k + 1, 'n_train': int(len(tr)),
                  'n_train_pos': int((y[tr] == 1).sum()),
                  'n_train_neg': int((y[tr] == 0).sum())})
        rows.append(m)
        print('  C fold %d  AUC=%.4f AUPRC=%.4f F1=%.4f MCC=%.4f  [%.1fs]' % (
            k + 1, m['AUC'], m['AUPRC'], m['F1'], m['MCC'], time.time() - t0), flush=True)
    df = pd.DataFrame(rows)
    cols = ['fold', 'n_train', 'n_train_pos', 'n_train_neg', 'n', 'n_pos', 'n_neg',
            'AUC', 'AUPRC', 'F1', 'Precision', 'Recall', 'Specificity', 'MCC',
            'BalAcc', 'TP', 'TN', 'FP', 'FN']
    return df[cols]


# ------------------------------------------------------- existing SI workbooks
def read_si():
    
    import openpyxl
    out = []
    for rel in ['submit/si/TableS_revision_analyses.xlsx',
                'submit/TableS_revision_analyses.xlsx',
                'TableS_revision_analyses.xlsx']:
        p = os.path.join(RESP, rel)
        if not os.path.exists(p):
            out.append({'copy': rel, 'note': 'workbook copy not present, skipped'})
            continue
        wb = openpyxl.load_workbook(p, read_only=True, data_only=True)
        c_auc = c_f1 = b_dis = None
        for sh in wb.sheetnames:
            vals = [[c.value for c in row] for row in wb[sh].iter_rows()]
            flat = [str(v) for row in vals for v in row if v is not None]
            if sh.startswith('S8a'):
                for row in vals:
                    if row and isinstance(row[0], str) and row[0].startswith('C.'):
                        c_auc, c_f1 = row[2], row[5]
            if sh.startswith('S8d'):
                b_dis = sum(1 for row in vals
                            if len(row) > 1 and isinstance(row[1], str)
                            and 'Proteins absent' in row[1])
        out.append({'copy': rel, 'bytes': os.path.getsize(p),
                    'sheets': len(wb.sheetnames),
                    'Sa_C_fullpool_AUC': c_auc, 'Sa_C_fullpool_F1': c_f1,
                    'Sd_disjoint_rows': b_dis})
        wb.close()
    return pd.DataFrame(out)


# ------------------------------------------------------------------ main
def main():
    t0 = time.time()
    print('env: pandas %s / sklearn %s / xgboost %s' % (
        pd.__version__, sklearn.__version__, xgboost.__version__), flush=True)

    print('[B] protein-disjoint validation, released model re-scoring', flush=True)
    b = run_b()
    print('[C] full candidate pool, five refitted XGBoost folds', flush=True)
    c = run_c()
    print('[SI] checking the three existing S8 copies', flush=True)
    si = read_si()

    b.to_csv(os.path.join(AN, 'r3c5_recompute_B_disjoint.csv'), index=False, float_format='%.6f')
    c.to_csv(os.path.join(AN, 'r3c5_recompute_C_folds.csv'), index=False, float_format='%.6f')
    si.to_csv(os.path.join(AN, 'r3c5_recompute_S8_copies.csv'), index=False)

    bd = b[b.subset == 'proteins absent from training'].set_index('dataset')
    cmean = c[['AUC', 'AUPRC', 'F1', 'MCC']].mean()
    rec = []
    for name in VAL:
        rec.append({'group': 'B', 'metric': 'AUC', 'item': name,
                    'recomputed': bd.loc[name, 'AUC'], 'quoted': QUOTED_B_AUC[name]})
    rec.append({'group': 'B', 'metric': 'mean AUC', 'item': 'three datasets',
                'recomputed': bd.AUC.mean(), 'quoted': QUOTED_B_MEAN})
    for k in ['AUC', 'AUPRC', 'F1', 'MCC']:
        rec.append({'group': 'C', 'metric': k, 'item': 'five-fold mean',
                    'recomputed': cmean[k], 'quoted': QUOTED_C[k]})
    r = pd.DataFrame(rec)
    r['abs_diff'] = (r.recomputed - r.quoted).abs()
    r['match_4dp'] = r.abs_diff < 0.00005
    r.to_csv(os.path.join(AN, 'r3c5_recompute_reconciliation.csv'),
             index=False, float_format='%.6f')

    with open(os.path.join(AN, 'r3c5_recompute_env.json'), 'w', encoding='utf-8') as f:
        json.dump({'pandas': pd.__version__, 'sklearn': sklearn.__version__,
                   'xgboost': xgboost.__version__, 'seed': SEED,
                   'xgb_params': XGB_PARAMS, 'runtime_s': round(time.time() - t0, 1),
                   'candidate_pool_n': 21540}, f, indent=2)

    print('\n=== B: protein-disjoint subset ===', flush=True)
    print(bd[['n', 'n_pos', 'n_neg', 'AUC', 'AUPRC', 'F1', 'MCC']].to_string(), flush=True)
    print('mean AUC %.6f (quoted %.4f)' % (bd.AUC.mean(), QUOTED_B_MEAN), flush=True)
    print('\n=== C: full candidate pool five folds ===', flush=True)
    print(c.to_string(index=False), flush=True)
    print('mean: ' + ', '.join('%s=%.6f (quoted %.4f)' % (k, cmean[k], QUOTED_C[k])
                               for k in ['AUC', 'AUPRC', 'F1', 'MCC']), flush=True)
    print('\n=== reconciliation ===', flush=True)
    print(r.to_string(index=False), flush=True)
    print('\n=== existing S8 copies ===', flush=True)
    print(si.to_string(index=False), flush=True)
    print('\ndone in %.1fs' % (time.time() - t0), flush=True)


if __name__ == '__main__':
    main()
