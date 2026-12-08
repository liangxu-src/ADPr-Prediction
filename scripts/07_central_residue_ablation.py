# -*- coding: utf-8 -*-

from pathlib import Path
import os, pickle, numpy as np, pandas as pd
from sklearn.metrics import roc_auc_score, f1_score, precision_score, recall_score

HERE = Path(__file__).resolve().parent

DATA = Path(os.environ.get("ADPR_DATA_DIR", HERE / ".." / "data"))
MODEL = Path(os.environ.get("ADPR_MODEL_DIR", HERE / ".." / "models_balanced"))
OUT = Path(os.environ.get("ADPR_OUT_DIR", HERE / "out"))
OUT.mkdir(parents=True, exist_ok=True)

meta = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
tr = pd.read_csv(DATA/'train_features_with_new.csv', low_memory=False)
train_feat_cols = [c for c in tr.columns if c not in meta]
with open(MODEL/'model_XGBoost.pkl', 'rb') as f:
    xgb = pickle.load(f)

center_flag_cols = ['center_charged', 'center_polar', 'center_hydro', 'center_consec', 'blosum_center']
pos25_cols = ['pos_25_hydrophobicity', 'pos_25_volume', 'pos_25_charge', 'pos_25_polarity', 'pos_25_flexibility']
sets = {'2021-Cells': '2021-cells_with_new_features.csv',
        '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
        '2016-nc': '2016-nc_with_new_features.csv'}

def score(X, y):
    p = xgb.predict_proba(X)[:, 1]
    pr = (p >= 0.5).astype(int)
    return (roc_auc_score(y, p), f1_score(y, pr), precision_score(y, pr), recall_score(y, pr))

log, rows = [], []
for name, fn in sets.items():
    df = pd.read_csv(DATA/fn, low_memory=False)
    df = df[df['label'].isin([0, 1])].reset_index(drop=True)
    common = [c for c in train_feat_cols if c in set(df.columns)]
    base = np.nan_to_num(np.where(np.isinf(df[common].values.astype(float)), np.nan, df[common].values.astype(float)), nan=0.0)
    y = df['label'].values
    ci = {c: common.index(c) for c in center_flag_cols + pos25_cols if c in common}
    X_flags = base.copy(); X_flags[:, [ci[c] for c in center_flag_cols if c in ci]] = 0.0
    X_pos = base.copy();  X_pos[:,  [ci[c] for c in pos25_cols if c in ci]] = 0.0
    X_both = base.copy(); X_both[:, [i for i in ci.values()]] = 0.0
    a0 = score(base, y); af = score(X_flags, y); ap = score(X_pos, y); ab = score(X_both, y)
    rows.append(dict(dataset=name, n=len(y),
                     auc_base=round(a0[0], 4), auc_zero_centerflags=round(af[0], 4),
                     auc_zero_pos25=round(ap[0], 4), auc_zero_both=round(ab[0], 4),
                     d_auc_flags=round(af[0]-a0[0], 4), d_auc_pos25=round(ap[0]-a0[0], 4),
                     d_auc_both=round(ab[0]-a0[0], 4),
                     f1_base=round(a0[1], 4), f1_both=round(ab[1], 4),
                     rec_base=round(a0[3], 4), rec_both=round(ab[3], 4)))
    log.append("[%s] AUC base=%.4f | zero center_*+blosum=%.4f (%+.4f) | zero pos_25*=%.4f (%+.4f) | zero all=%.4f (%+.4f)" %
               (name, a0[0], af[0], af[0]-a0[0], ap[0], ap[0]-a0[0], ab[0], ab[0]-a0[0]))

res = pd.DataFrame(rows)
res.to_csv(OUT/'rev_central_ablation.csv', index=False)
for col in ['auc_base', 'auc_zero_centerflags', 'auc_zero_pos25', 'auc_zero_both']:
    log.append("MEAN %s = %.4f" % (col, res[col].mean()))
(OUT/'_central_ablation.txt').write_text("\n".join(str(x) for x in log), encoding='utf-8')
print("done")
