# -*- coding: utf-8 -*-

import os
import pickle
import numpy as np
import pandas as pd
from xgboost import XGBClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef

HERE = os.path.dirname(os.path.abspath(__file__))

DATA = os.environ.get("ADPR_DATA_DIR", os.path.join(HERE, "..", "data"))
MODEL = os.path.join(os.environ.get("ADPR_MODEL_DIR", os.path.join(HERE, "..", "models_balanced")),
                     "model_XGBoost.pkl")
OUTF = os.environ.get("ADPR_OUT_DIR", os.path.join(HERE, "out"))
REV = OUTF
os.makedirs(OUTF, exist_ok=True)
META = ["protein_id", "position", "amino_acid", "sequence_window", "label"]
SETS = {"2021-cells": "2021-Cells", "2021-nc-HPF1": "2021-nc-HPF1", "2016-nc": "2016-nc"}

tr = pd.read_csv(os.path.join(DATA, "train_features_with_new.csv"), low_memory=False)
tr = tr[tr.label.isin([0, 1])].reset_index(drop=True)
with open(MODEL, "rb") as f:
    model = pickle.load(f)

vals_o, vals_r = {}, {}
for fn in SETS:
    a = pd.read_csv(os.path.join(DATA, fn + "_with_new_features.csv"), low_memory=False)
    b = pd.read_csv(os.path.join(OUTF, fn + "_with_new_features_refilled.csv"), low_memory=False)
    vals_o[fn] = a[a.label.isin([0, 1])].reset_index(drop=True)
    vals_r[fn] = b[b.label.isin([0, 1])].reset_index(drop=True)

F = [c for c in tr.columns if c not in META and c in set(vals_o["2021-cells"].columns)]
assert len(F) == 337


def clean(df, cols):
    X = df[cols].apply(pd.to_numeric, errors="coerce").values.astype(float)
    return np.nan_to_num(np.where(np.isinf(X), np.nan, X), nan=0.0)


def sc(model, X, y):
    p = model.predict_proba(X)[:, 1]
    h = (p >= 0.5).astype(int)
    return dict(AUC=roc_auc_score(y, p), AUPRC=average_precision_score(y, p),
                F1=f1_score(y, h, zero_division=0), MCC=matthews_corrcoef(y, h))


# ---------- training-pool positives (label==1 only, same rule as build_r2c3_table.py) ----------
trp = tr[tr.label == 1]
tr_keys_raw = set(zip(trp.protein_id.astype(str), trp.position.astype(int)))
tr_keys_nosuf = set((p.split("-")[0], int(q)) for p, q in tr_keys_raw)
print("training positive keys:", len(tr_keys_raw))

print("=" * 78)
print("A. reduced_validation")
for fn, disp in SETS.items():
    d = vals_r[fn]
    pos = d[d.label == 1]
    for label, keys in [("raw", tr_keys_raw), ("no_suffix", tr_keys_nosuf)]:
        hit = sum(1 for p, q in zip(pos.protein_id.astype(str), pos.position.astype(int))
                  if (p, q) in keys or (p.split("-")[0], q) in keys) if label == "raw" else \
              sum(1 for p, q in zip(pos.protein_id.astype(str), pos.position.astype(int))
                  if (p.split("-")[0], q) in keys)
        print(f"  {disp:14s} {label:10s} hits={hit}  remain={len(pos)-hit}")
print("  published table (sheet D of the independence workbook): "
      "cells 984 / HPF1 2946 / 2016-nc 109")

rows = []
for src, vals, tag in [("published", vals_o, "pub"), ("refilled", vals_r, "ref")]:
    for fn, disp in SETS.items():
        d = vals[fn]
        y = d.label.values.astype(int)
        r1 = sc(model, clean(d, F), y)
        pos = d[d.label == 1]
        keep = ~pd.Series([(p, int(q)) in tr_keys_raw
                           for p, q in zip(pos.protein_id.astype(str), pos.position.astype(int))]).values
        sub = pd.concat([pos[keep], d[d.label == 0]], ignore_index=True)
        r2 = sc(model, clean(sub, F), sub.label.values.astype(int))
        # "absent from the training pool" must exclude every protein that contributed ANY
        # training row (positive or negative), not only the ones that contributed a positive.

        tr_prot = set(tr.protein_id.astype(str))
        keep3 = ~pos.protein_id.astype(str).isin(tr_prot).values
        sub3 = pd.concat([pos[keep3], d[d.label == 0]], ignore_index=True)
        r3 = sc(model, clean(sub3, F), sub3.label.values.astype(int))
        for k, r, desc, ns, dd in [
                (1, r1, "All validation sites at the original 1:1 ratio", len(d), d),
                (2, r2, "Positives absent from the training pool, all negatives kept", len(sub), sub),
                (3, r3, "Positives on proteins absent from the training pool", len(sub3), sub3)]:
            rows.append(dict(src=tag, Dataset=disp, Evaluation_set=desc, Sites=ns,
                             Positives=int((dd.label == 1).sum()),
                             Negatives=int((dd.label == 0).sum()),
                             Negpos=round((dd.label == 0).sum() / max((dd.label == 1).sum(), 1), 1),
                             **{kk: round(v, 6) for kk, v in r.items()}))
    print(f"  [{tag}] done")

rv = pd.DataFrame(rows)
rv_o = rv[rv.src == "pub"].drop(columns="src").set_index(["Dataset", "Evaluation_set"])
rv_r = rv[rv.src == "ref"].drop(columns="src").set_index(["Dataset", "Evaluation_set"])
print("\nReproduction check (published configuration):")
print(rv_o[["AUC", "AUPRC", "F1", "MCC"]].round(4).to_string())
print("Expected table values (AUC 0.9136/0.8535 for 2021-Cells, 0.9384/0.8601 for 2021-nc, "
      "0.9523/0.9451 for 2016-nc)")
print("\nAnnotations-restored refit:")
print(rv_r[["AUC", "AUPRC", "F1", "MCC"]].round(4).to_string())
print("\nMean AUC:")
for k in ["All validation sites at the original 1:1 ratio",
          "Positives absent from the training pool, all negatives kept"]:
    a = rv_o.loc[(slice(None), k), "AUC"].mean()
    b = rv_r.loc[(slice(None), k), "AUC"].mean()
    print(f"  {k[:50]:52s} {a:.4f} -> {b:.4f}")

# ---------- B. central_residue_ablation ----------
print("\n" + "=" * 78)
print("B. central_residue_ablation")
CEN = [c for c in F if c.startswith("center_")]
P25 = [c for c in F if c.startswith("pos_25_")]
BC = ["blosum_center"]
print("center_*", CEN, " pos_25_*", len(P25), " blosum_center", BC)

crow = []
for src, vals, tag in [("published", vals_o, "pub"), ("refilled", vals_r, "ref")]:
    for fn, disp in SETS.items():
        d = vals[fn]
        y = d.label.values.astype(int)
        base = clean(d, F)
        rec = {"src": tag, "Dataset": disp, "baseline": sc(model, base, y)["AUC"]}
        for name, cols in [("drop_center_blosum", CEN + BC),
                           ("drop_pos25", P25),
                           ("drop_all_central", CEN + BC + P25)]:
            Xm = base.copy()
            for c in cols:
                Xm[:, F.index(c)] = 0.0
            rec[name] = sc(model, Xm, y)["AUC"]
        crow.append(rec)
ca = pd.DataFrame(crow)
ca_o = ca[ca.src == "pub"].drop(columns="src").set_index("Dataset")
ca_r = ca[ca.src == "ref"].drop(columns="src").set_index("Dataset")
print("\nReproduction check (published configuration; table values "
      "0.9136/0.9461/0.9383/0.9567 for 2021-Cells ...):")
print(ca_o.round(4).to_string())
print("\nAnnotations-restored refit:")
print(ca_r.round(4).to_string())
print("\nMeans:")
print("  published", ca_o.mean().round(4).to_dict())
print("  refilled ", ca_r.mean().round(4).to_dict())

rv_r.reset_index().to_csv(os.path.join(OUTF, "reduced_validation_refilled.csv"), index=False)
ca_r.reset_index().to_csv(os.path.join(OUTF, "central_residue_ablation_refilled.csv"), index=False)
rv_o.reset_index().to_csv(os.path.join(OUTF, "reduced_validation_published_reproduced.csv"), index=False)
ca_o.reset_index().to_csv(os.path.join(OUTF, "central_residue_ablation_published_reproduced.csv"), index=False)
print("\nCSV written to output/")
