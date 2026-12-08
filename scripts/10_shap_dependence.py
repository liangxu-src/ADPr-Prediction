# -*- coding: utf-8 -*-

import io, os, pickle, sys, time
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, 'out')
os.makedirs(OUT, exist_ok=True)

DS = os.environ.get("ADPR_DATA_DIR", os.path.join(HERE, '..', 'data'))
MODEL_DIR = os.environ.get("ADPR_MODEL_DIR", os.path.join(HERE, '..', 'models_balanced'))

META = ['protein_id', 'position', 'amino_acid', 'sequence_window', 'label']
VAL_FILES = {'2021-Cells': '2021-cells_with_new_features.csv',
             '2021-nc-HPF1': '2021-nc-HPF1_with_new_features.csv',
             '2016-nc': '2016-nc_with_new_features.csv'}
MODELS = ['XGBoost', 'LightGBM', 'CatBoost', 'GradientBoosting',
          'RandomForest', 'ExtraTrees']          # exact TreeExplainer support
HEAVY = {'RandomForest', 'ExtraTrees'}
SUB_N = 8000
SEED = 42


def clean(x):
    return np.nan_to_num(np.where(np.isinf(x), np.nan, x), nan=0.0)


def load_common_cols():
    tc = pd.read_csv(os.path.join(DS, 'train_features_with_new.csv'), nrows=0).columns.tolist()
    vc = pd.read_csv(os.path.join(DS, VAL_FILES['2021-Cells']), nrows=0).columns.tolist()
    return [c for c in tc if c in vc and c not in META]


FEATS = load_common_cols()
assert len(FEATS) == 337, len(FEATS)

frames = {}
for tag, fn in VAL_FILES.items():
    d = pd.read_csv(os.path.join(DS, fn), low_memory=False)
    d = d[d['label'].isin([0, 1])].reset_index(drop=True)
    X = clean(d[FEATS].values.astype(float))
    frames[tag] = (d, X)
    print(f'loaded {tag}: {X.shape}', flush=True)

X_all = np.vstack([frames[t][1] for t in VAL_FILES])
ds_all = np.array(sum(([t] * len(frames[t][0]) for t in VAL_FILES), []))
y_all = np.concatenate([frames[t][0]['label'].values for t in VAL_FILES])
j_nd = FEATS.index('near_dom')
j_pl = FEATS.index('plddt_center')
near_dom_all = X_all[:, j_nd]
plddt_all = X_all[:, j_pl]
n_total = len(X_all)
print('pooled n =', n_total, ' near_dom range:', near_dom_all.min(), near_dom_all.max(), flush=True)

# stratified subsample for heavy models (by dataset x label, proportional)
rng = np.random.default_rng(SEED)
strata = pd.DataFrame({'ds': ds_all, 'y': y_all})
sub_idx = (strata.groupby(['ds', 'y'], group_keys=False)
           .apply(lambda g: pd.Series(rng.choice(g.index.to_numpy(),
                                                 size=max(1, int(round(len(g) * SUB_N / n_total))),
                                                 replace=False))))
sub_idx = np.sort(sub_idx.to_numpy())
print('heavy-model subsample:', len(sub_idx), flush=True)

from scipy.stats import spearmanr, pearsonr
import shap

BINS = [-0.5, 0.5, 1.5, 2.5, 3.5, 5.5, 10.5, 20.5, 50.5, 998.5, 1000]
LABELS = ['0 (in domain)', '1', '2', '3', '4-5', '6-10', '11-20', '21-50', '51-998', '999 (no domain)']

all_raw = []
all_summary = []
all_binned = []

for mname in MODELS:
    t0 = time.time()
    with open(os.path.join(MODEL_DIR, f'model_{mname}.pkl'), 'rb') as f:
        model = pickle.load(f)
    try:
        expl = shap.TreeExplainer(model)
        if mname in HEAVY:
            X_use, ds_use, idx_use = X_all[sub_idx], ds_all[sub_idx], sub_idx
        else:
            X_use, ds_use = X_all, ds_all
        sv = expl.shap_values(X_use, check_additivity=False)
        if isinstance(sv, list):
            sv = sv[-1] if len(sv) > 1 else sv[0]
        sv = np.asarray(sv)
        if sv.ndim == 3:          # (n, features, classes) for sklearn forests
            sv_nd = sv[:, j_nd, -1]
        elif sv.ndim == 2:
            sv_nd = sv[:, j_nd]
        else:
            raise ValueError(f'unexpected shap shape {sv.shape}')
    except Exception as e:
        print(f'  {mname}: TreeExplainer failed ({type(e).__name__}: {e}); skipped', flush=True)
        continue
    print(f'  {mname}: SHAP done in {time.time() - t0:.0f}s (n={len(sv_nd)})', flush=True)

    raw = pd.DataFrame({'dataset': ds_use, 'near_dom': X_use[:, j_nd],
                        'plddt_center': X_use[:, j_pl], 'shap_near_dom': sv_nd})
    raw['model'] = mname
    raw['n_pooled_total'] = n_total
    all_raw.append(raw)
    raw.to_csv(os.path.join(OUT, f'near_dom_shap_raw_{mname}.csv'), index=False, float_format='%.6f')

    for tag in list(VAL_FILES) + ['pooled']:
        sub = raw if tag == 'pooled' else raw[raw['dataset'] == tag]
        x, yy = sub['near_dom'].values, sub['shap_near_dom'].values
        sp = spearmanr(x, yy).statistic
        pe = pearsonr(x, yy).statistic
        all_summary.append({'model': mname, 'dataset': tag, 'n': len(sub),
                            'spearman_rho': sp, 'pearson_r': pe,
                            'mean_shap_nd0': float(yy[x == 0].mean()) if (x == 0).any() else np.nan,
                            'mean_shap_nd_gt20': float(yy[x > 20].mean()) if (x > 20).any() else np.nan})

    b = pd.cut(raw['near_dom'], bins=BINS, labels=LABELS)
    g = raw.groupby(b, observed=False)['shap_near_dom'].agg(['mean', 'std', 'count', 'sem'])
    g['model'] = mname
    all_binned.append(g.reset_index().rename(columns={'': 'bin'}))

    # running overall saves (so a late crash loses nothing)
    pd.concat(all_raw, ignore_index=True).to_csv(os.path.join(OUT, 'near_dom_shap_raw.csv'),
                                                 index=False, float_format='%.6f')
    pd.DataFrame(all_summary).to_csv(os.path.join(OUT, 'near_dom_dependence_summary.csv'),
                                     index=False, float_format='%.6f')
    pd.concat(all_binned, ignore_index=True).to_csv(os.path.join(OUT, 'near_dom_binned.csv'),
                                                    index=False, float_format='%.6f')

# ---------------- figure (XGBoost) ----------------
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

xg = pd.concat(all_raw, ignore_index=True)
xg = xg[xg['model'] == 'XGBoost']
bin_xg = pd.concat(all_binned, ignore_index=True)
bin_xg = bin_xg[bin_xg['model'] == 'XGBoost']

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
ax = axes[0]
rng = np.random.default_rng(0)
idx = rng.choice(len(xg), size=min(4000, len(xg)), replace=False)
sc = ax.scatter(xg['near_dom'].values[idx] + rng.uniform(-0.3, 0.3, len(idx)),
                xg['shap_near_dom'].values[idx], s=4, alpha=0.25,
                c=np.clip(xg['plddt_center'].values[idx], 0, 100), cmap='viridis')
plt.colorbar(sc, ax=ax, label='pLDDT at site')
ax.set_xlabel('near_dom: distance to nearest annotated domain (residues)')
ax.set_ylabel('SHAP value of near_dom')
ax.set_title('a  SHAP dependence, XGBoost (validation, pooled)')
ax.axhline(0, color='grey', lw=0.6)
ax.set_xlim(-2, 105)

ax = axes[1]
gg = bin_xg.dropna(subset=['mean'])
xs = np.arange(len(gg))
ax.errorbar(xs, gg['mean'], yerr=1.96 * gg['sem'], fmt='o-', color='#1f77b4', capsize=3)
ax.set_xticks(xs)
ax.set_xticklabels(gg.iloc[:, 0].astype(str), rotation=30, ha='right', fontsize=8)
ax.set_xlabel('near_dom bin (residues)')
ax.set_ylabel('mean SHAP value of near_dom (95% CI)')
ax.set_title('b  Binned mean SHAP, XGBoost')
ax.axhline(0, color='grey', lw=0.6)
fig.tight_layout()
fig.savefig(os.path.join(OUT, 'figS2_near_dom_dependence.png'), dpi=300)
print('figure saved', flush=True)

print('\n=== summary (spearman rho) ===', flush=True)
s = pd.DataFrame(all_summary)
print(s.pivot_table(index='model', columns='dataset', values='spearman_rho').to_string(), flush=True)
print('\n=== XGBoost binned ===', flush=True)
print(bin_xg.to_string(index=False), flush=True)
print('\ndone', flush=True)
