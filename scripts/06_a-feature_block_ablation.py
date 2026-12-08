# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.environ.get("ADPR_DATA_DIR", os.path.join(HERE, "..", "data"))
OUTF = os.environ.get("ADPR_OUT_DIR", os.path.join(HERE, "out"))
os.makedirs(OUTF, exist_ok=True)
META = ["protein_id", "position", "amino_acid", "sequence_window", "label"]
DOM = ("n_dom", "in_dom", "n_dom_types", "near_dom", "dom_overlap")
SETS = {"2021-cells": "2021-Cells", "2021-nc-HPF1": "2021-nc-HPF1", "2016-nc": "2016-nc"}
PARAMS = dict(n_estimators=300, learning_rate=0.1, max_depth=6, subsample=0.8,
              colsample_bytree=0.8, random_state=42, n_jobs=-1, eval_metric="logloss")


def block_of(f):
    if f.startswith("aa_") and f.endswith("_freq"):
        return "Amino acid composition (20)"
    if len(f) == 2 and f[0] == "w":
        return "Window residue composition (20)"
    if f.startswith("pos_"):
        return "Positional encoding (255)"
    if f.startswith("blosum_"):
        return "BLOSUM62 score summaries (14)"
    if f.startswith("center_"):
        return "Central residue descriptors (4)"
    if f.startswith("plddt_"):
        return "AlphaFold pLDDT (3)"
    if f in DOM:
        return "InterPro domain (5)"
    return "Physicochemical statistics (16)"


def clean(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    return np.nan_to_num(np.where(np.isinf(X), np.nan, X), nan=0.0)


def score(m, X, y):
    p = m.predict_proba(X)[:, 1]
    h = (p >= 0.5).astype(int)
    return roc_auc_score(y, p), average_precision_score(y, p), f1_score(y, h, zero_division=0), matthews_corrcoef(y, h)


def run(tr, vals, tag):
    pos, neg = tr[tr.label == 1], tr[tr.label == 0]
    bal = pd.concat([pos, neg.sample(n=len(pos), random_state=42)]).sample(frac=1, random_state=42)
    feats_all = [c for c in tr.columns if c not in META and all(c in d.columns for d in vals.values())]
    blocks = sorted({block_of(f) for f in feats_all})
    print(f"[{tag}] features={len(feats_all)} blocks={len(blocks)}", flush=True)
    rows = []
    for t in ["none"] + blocks:
        feats = feats_all if t == "none" else [f for f in feats_all if block_of(f) != t]
        m = XGBClassifier(**PARAMS)
        m.fit(clean(bal, feats), bal.label.values)
        rec = {"removed": "none (337 features)" if t == "none" else t,
               "n_features": len(feats), "src": tag}
        aucs = []
        for fn, disp in SETS.items():
            d = vals[fn]
            a, ap, f1, mc = score(m, clean(d, feats), d.label.values)
            rec[disp + "_AUC"] = round(a, 4)
            rec[disp + "_AUPRC"] = round(ap, 4)
            aucs.append(a)
        rec["mean_AUC"] = round(float(np.mean(aucs)), 4)
        rows.append(rec)
        print("  %-38s n=%3d  mean %.4f  (%s)" % (rec["removed"], len(feats), rec["mean_AUC"],
              " ".join("%.4f" % aucs[i] for i in range(3))), flush=True)
    return pd.DataFrame(rows)


tr_o = pd.read_csv(os.path.join(DATA, "train_features_with_new.csv"), low_memory=False)
tr_o = tr_o[tr_o.label.isin([0, 1])].reset_index(drop=True)
tr_r = pd.read_csv(os.path.join(OUTF, "train_features_with_new_refilled.csv"), low_memory=False)
tr_r = tr_r[tr_r.label.isin([0, 1])].reset_index(drop=True)

vo, vr = {}, {}
for fn in SETS:
    a = pd.read_csv(os.path.join(DATA, fn + "_with_new_features.csv"), low_memory=False)
    b = pd.read_csv(os.path.join(OUTF, fn + "_with_new_features_refilled.csv"), low_memory=False)
    vo[fn] = a[a.label.isin([0, 1])].reset_index(drop=True)
    vr[fn] = b[b.label.isin([0, 1])].reset_index(drop=True)

print("=" * 84)
print("A. published configuration (original training + original validation features)")
ro = run(tr_o, vo, "published")
print("\n" + "=" * 84)
print("B. annotations-restored refit (refilled training + refilled validation features)")
rr = run(tr_r, vr, "refilled")

out = pd.concat([ro, rr], ignore_index=True)
out.to_csv(os.path.join(OUTF, "S_ablation_validation_both.csv"), index=False)

print("\n" + "=" * 100)
print("Comparison (mean AUC)")
mrg = ro[["removed", "n_features", "mean_AUC"]].merge(
    rr[["removed", "mean_AUC"]], on="removed", suffixes=("_pub", "_ref"))
mrg["delta"] = (mrg["mean_AUC_ref"] - mrg["mean_AUC_pub"]).round(4)
print(mrg.to_string(index=False))
print("\nReference mean AUC of the published table (all 337 features first): "
      "0.9347 0.9377 0.9406 0.9351 0.9349 0.8820 0.9092 0.8950 0.9217")
