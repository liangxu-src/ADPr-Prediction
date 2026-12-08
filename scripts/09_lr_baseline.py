# -*- coding: utf-8 -*-

import os
import re
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SEED = 42
HERE = Path(__file__).resolve().parent

DS = Path(os.environ.get("ADPR_DATA_DIR", HERE / ".." / "data"))
OUT = Path(os.environ.get("ADPR_OUT_DIR", HERE / "out"))
OUT.mkdir(parents=True, exist_ok=True)

tr = pd.read_csv(DS / "train_features_with_new.csv", low_memory=False)
tr = tr[tr["label"].isin([0, 1])].copy()

meta = {"protein_id", "position", "amino_acid", "sequence_window", "label"}
full_feats = [c for c in tr.columns if c not in meta and pd.api.types.is_numeric_dtype(tr[c])
              and not c.startswith("smith_flex_")]
aa = [c for c in tr.columns if re.match(r"aa_._freq$", c)]
cent = [c for c in tr.columns if c.startswith("pos_25_")] + [
    c for c in ["center_charged", "center_polar", "center_hydro", "center_consec", "blosum_center"]
    if c in tr.columns]
featsets = {"B1_comp20": aa, "B2_comp+center%d" % len(cent): aa + cent, "F_full%d" % len(full_feats): full_feats}


pos = tr[tr.label == 1]; neg = tr[tr.label == 0]
rng = np.random.RandomState(SEED)
neg_idx = rng.choice(neg.index.values, size=len(pos), replace=False)
bal = pd.concat([pos, neg.loc[neg_idx]])
y = bal["label"].values

def prep(X):
    X = np.where(np.isinf(X), np.nan, X)
    return np.nan_to_num(X, nan=0.0)

def lr():
    return LogisticRegression(max_iter=1000, random_state=SEED)  # C=1.0 default, no class_weight

def cv_auc(cols):
    cols = [c for c in cols if c in bal.columns]
    X = prep(bal[cols].to_numpy(dtype=float))
    skf = StratifiedKFold(5, shuffle=True, random_state=SEED)
    aucs = []
    for trn, tst in skf.split(X, y):
        sc = StandardScaler().fit(X[trn])              # scaler fit on each train fold
        m = lr().fit(sc.transform(X[trn]), y[trn])
        p = m.predict_proba(sc.transform(X[tst]))[:, 1]
        aucs.append(roc_auc_score(y[tst], p))
    return np.mean(aucs), np.std(aucs), [round(a, 4) for a in aucs]

valfiles = {"2021-Cells": "2021-cells_with_new_features.csv",
            "2021-nc": "2021-nc-HPF1_with_new_features.csv",
            "2016-nc": "2016-nc_with_new_features.csv"}

def val_auc(cols):
    cols = [c for c in cols if c in bal.columns]
    Xb = prep(bal[cols].to_numpy(dtype=float))
    sc = StandardScaler().fit(Xb)                        # fit on full train
    m = lr().fit(sc.transform(Xb), y)
    per = {}
    for ds, fn in valfiles.items():
        vf = pd.read_csv(DS / fn, low_memory=False)
        cc = [c for c in cols if c in vf.columns]
        vv = vf[vf.label.isin([0, 1])]
        Xv = prep(vv[cc].to_numpy(dtype=float))
        p = m.predict_proba(sc.transform(Xv))[:, 1]
        per[ds] = roc_auc_score(vv.label.values, p)
    return per, np.mean(list(per.values()))

rep = ["R3C1 LR BASELINE (published LR pipeline: StandardScaler + LR(max_iter=1000), nan->0, seed=%d)" % SEED,
       "full_feats=%d aa=%d cent=%d" % (len(full_feats), len(aa), len(cent)),
       "", "== 5-fold stratified CV on balanced 10,974 =="]
rows = []
for name, cols in featsets.items():
    mu, sd, folds = cv_auc(cols)
    rep.append("  %-18s n=%d  CV AUC=%.4f±%.4f %s" % (name, len([c for c in cols if c in bal.columns]), mu, sd, folds))
    rows.append(dict(featset=name, CV=round(mu, 4), CV_sd=round(sd, 4)))
rep.append("  [CHECK] F_full CV should reproduce Table S3 LogisticRegression AUC_mean = 0.9377")

rep.append("\n== external validation (train full balanced; AUC per set, mean) ==")
vrows = []
for name, cols in featsets.items():
    per, mean = val_auc(cols)
    rep.append("  %-18s cells=%.4f nc=%.4f 2016=%.4f  mean=%.4f" % (
        name, per["2021-Cells"], per["2021-nc"], per["2016-nc"], mean))
    vrows.append(dict(featset=name, cells=round(per["2021-Cells"], 4), nc=round(per["2021-nc"], 4),
                      n2016=round(per["2016-nc"], 4), val_mean=round(mean, 4)))
rep.append("  [CHECK] F_full val_mean should reproduce Table S4 LR mean AUC ~0.731 (0.706/0.737/0.750)")

(OUT / "_r3c1_lr_pub.txt").write_text("\n".join(rep), encoding="utf-8")
pd.DataFrame(rows).to_csv(OUT / "rev_r3c1_lr_pub_cv.csv", index=False)
pd.DataFrame(vrows).to_csv(OUT / "rev_r3c1_lr_pub_val.csv", index=False)
print("\n".join(rep))
