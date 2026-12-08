# -*- coding: utf-8 -*-
"""
Feature Engineering Functions for ADPr Prediction

337 features across 8 blocks:
    20  amino-acid composition        aa_{A..V}_freq      (denominator = 20-AA count sum)
    20  window residue composition    w{A..V}
    16  physicochemical statistics    mean/std/median/min/max_hydrophobicity,
                                      mean/std/median/min/max_volume,
                                      net_charge, positive_charged_ratio,
                                      negative_charged_ratio, mean_polarity,
                                      mean_flexibility, polar_aa_ratio
   255  positional physicochemical    pos_{0..50}_{hydrophobicity,volume,charge,polarity,flexibility}
    14  BLOSUM62 conservation         blosum_*
     4  central-residue descriptors   center_charged/polar/hydro/consec
     3  AlphaFold pLDDT               plddt_center/win5/win5_std
     5  InterPro domains              n_dom, in_dom, n_dom_types, near_dom, dom_overlap
                                       20+20+16+255+14+4+3+5 = 337

"""
import numpy as np
import json
import os
from collections import Counter

# ========== BLOSUM62 Matrix ==========
BLOSUM62 = {}
for line in """A 4 -1 -2 -2 0 -1 -1 0 -2 -1 -1 -1 -1 -2 -1 1 0 -3 -2 0
R -1 5 0 -2 -3 1 0 -2 0 -3 -2 2 -1 -3 -2 -1 -1 -2 -2 -3
N -2 0 6 1 -2 0 0 0 1 -3 -3 0 -2 -3 -2 1 0 -4 -2 -3
D -2 -2 1 6 -2 0 2 -1 -1 -3 -4 -1 -3 -3 -1 0 -1 -4 -3 -3
C 0 -3 -2 -2 9 -3 -4 -3 -3 -1 -1 -3 -1 -2 -3 -1 -1 -2 -2 -1
Q -1 1 0 0 -3 5 2 -2 0 -3 -2 1 0 -3 -1 0 -1 -2 -1 -2
E -1 0 0 2 -4 2 5 -2 0 -3 -3 1 -2 -3 -1 0 -1 -3 -2 -2
G 0 -2 0 -1 -3 -2 -2 6 -2 -4 -4 -2 -3 -3 -2 0 -2 -2 -3 -3
H -2 0 1 -1 -3 0 0 -2 8 -3 -3 -1 -2 -1 -2 -1 -2 -2 2 -3
I -1 -3 -3 -3 -1 -3 -3 -4 -3 4 2 -3 1 0 -3 -2 -1 -3 -1 3
L -1 -2 -3 -4 -1 -2 -3 -4 -3 2 4 -2 2 0 -3 -2 -1 -2 -1 1
K -1 2 0 -1 -3 1 1 -2 -1 -3 -2 5 -1 -3 -1 0 -1 -3 -2 -2
M -1 -1 -2 -3 -1 0 -2 -3 -2 1 2 -1 5 0 -2 -1 -1 -2 -1 1
F -2 -3 -3 -3 -2 -3 -3 -3 -1 0 0 -3 0 6 -4 -3 -2 1 3 -1
P -1 -2 -2 -1 -3 -1 -1 -2 -2 -3 -3 -1 -2 -4 7 -1 -1 -4 -3 -2
S 1 -1 1 0 -1 0 0 0 -1 -2 -2 0 -1 -3 -1 4 1 -3 -2 -2
T 0 -1 0 -1 -1 -1 -1 -2 -2 -1 -1 -1 -1 -2 -1 1 5 -2 -2 0
W -3 -2 -4 -4 -2 -2 -3 -2 -2 -3 -2 -3 -2 1 -4 -3 -2 11 2 -3
Y -2 -2 -2 -3 -2 -1 -2 -3 2 -1 -1 -2 -1 3 -3 -2 -2 2 7 -2
V 0 -3 -3 -3 -1 -2 -2 -3 -3 3 1 -2 1 -1 -2 -2 0 -3 -2 4""".strip().split('\n'):
    parts = line.split()
    # NOTE (revision 2): the numeric rows above follow the canonical BLOSUM62 residue
    # order ARNDCQEGHILKMFPSTWYV; column labels must use the same order. The original
    # release used the alphabetical order ACDEFGHIKLMNPQRSTVWY here, which mislabelled
    # the scores for 260 of the 400 residue pairs (e.g. R->R returned -2 instead of +5).
    BLOSUM62[parts[0]] = {a: int(parts[i+1]) for i, a in enumerate('ARNDCQEGHILKMFPSTWYV')}

STANDARD_AA = 'ACDEFGHIKLMNPQRSTVWY'

# Amino-acid property scales as used by build_high_quality_dataset.py
# (flexibility values differ from the previous version of this file).
AA_PROPERTIES = {
    'A': {'hydrophobicity': 1.8, 'volume': 88.6, 'charge': 0, 'polarity': 0, 'flexibility': 0.36},
    'R': {'hydrophobicity': -4.5, 'volume': 173.4, 'charge': 1, 'polarity': 1, 'flexibility': 0.53},
    'N': {'hydrophobicity': -3.5, 'volume': 114.1, 'charge': 0, 'polarity': 1, 'flexibility': 0.46},
    'D': {'hydrophobicity': -3.5, 'volume': 111.1, 'charge': -1, 'polarity': 1, 'flexibility': 0.51},
    'C': {'hydrophobicity': 2.5, 'volume': 108.5, 'charge': 0, 'polarity': 0, 'flexibility': 0.35},
    'Q': {'hydrophobicity': -3.5, 'volume': 143.8, 'charge': 0, 'polarity': 1, 'flexibility': 0.49},
    'E': {'hydrophobicity': -3.5, 'volume': 138.4, 'charge': -1, 'polarity': 1, 'flexibility': 0.50},
    'G': {'hydrophobicity': -0.4, 'volume': 60.1, 'charge': 0, 'polarity': 0, 'flexibility': 0.54},
    'H': {'hydrophobicity': -3.2, 'volume': 153.2, 'charge': 0.5, 'polarity': 1, 'flexibility': 0.39},
    'I': {'hydrophobicity': 4.5, 'volume': 166.7, 'charge': 0, 'polarity': 0, 'flexibility': 0.46},
    'L': {'hydrophobicity': 3.8, 'volume': 166.7, 'charge': 0, 'polarity': 0, 'flexibility': 0.37},
    'K': {'hydrophobicity': -3.9, 'volume': 168.6, 'charge': 1, 'polarity': 1, 'flexibility': 0.47},
    'M': {'hydrophobicity': 1.9, 'volume': 162.9, 'charge': 0, 'polarity': 0, 'flexibility': 0.30},
    'F': {'hydrophobicity': 2.8, 'volume': 189.9, 'charge': 0, 'polarity': 0, 'flexibility': 0.31},
    'P': {'hydrophobicity': -1.6, 'volume': 112.7, 'charge': 0, 'polarity': 0, 'flexibility': 0.51},
    'S': {'hydrophobicity': -0.8, 'volume': 89.0, 'charge': 0, 'polarity': 1, 'flexibility': 0.51},
    'T': {'hydrophobicity': -0.7, 'volume': 116.1, 'charge': 0, 'polarity': 1, 'flexibility': 0.44},
    'W': {'hydrophobicity': -0.9, 'volume': 227.8, 'charge': 0, 'polarity': 0, 'flexibility': 0.31},
    'Y': {'hydrophobicity': -1.3, 'volume': 193.6, 'charge': 0, 'polarity': 1, 'flexibility': 0.42},
    'V': {'hydrophobicity': 4.2, 'volume': 140.0, 'charge': 0, 'polarity': 0, 'flexibility': 0.39},
    'X': {'hydrophobicity': 0, 'volume': 0, 'charge': 0, 'polarity': 0, 'flexibility': 0},
    '_': {'hydrophobicity': 0, 'volume': 0, 'charge': 0, 'polarity': 0, 'flexibility': 0},
}


def _bl(a1, a2):
    """Get BLOSUM62 score between two amino acids"""
    return BLOSUM62.get(a1, {}).get(a2, 0)


# ========== Amino-acid composition (20 features, block 1) ==========
def aa_frequency_features(sequence_window):
    """20 aa_{A}_freq features; the denominator is the sum of the 20 standard-AA
    counts (non-standard characters such as X are not counted), exactly as in
    build_high_quality_dataset.py.calculate_aa_frequency."""
    freq = {}
    total = 0
    for aa in STANDARD_AA:
        count = sequence_window.count(aa)
        freq['aa_%s_freq' % aa] = count
        total += count
    if total > 0:
        for aa in STANDARD_AA:
            freq['aa_%s_freq' % aa] = freq['aa_%s_freq' % aa] / total
    return freq


# ========== Physicochemical statistics (16 features, block 3) ==========
def physicochemical_stats(sequence_window):
    """16 whole-window statistics, exactly as in
    build_high_quality_dataset.py.calculate_physicochemical_stats.
    X and _ are excluded from the statistics."""
    features = {}
    hydrophobicities, volumes, charges, polarities, flexibilities = [], [], [], [], []
    for aa in sequence_window:
        if aa in AA_PROPERTIES and aa not in ['X', '_']:
            props = AA_PROPERTIES[aa]
            hydrophobicities.append(props['hydrophobicity'])
            volumes.append(props['volume'])
            charges.append(props['charge'])
            polarities.append(props['polarity'])
            flexibilities.append(props['flexibility'])

    features['mean_hydrophobicity'] = np.mean(hydrophobicities) if hydrophobicities else 0
    features['std_hydrophobicity'] = np.std(hydrophobicities) if len(hydrophobicities) > 1 else 0
    features['mean_volume'] = np.mean(volumes) if volumes else 0
    features['std_volume'] = np.std(volumes) if len(volumes) > 1 else 0
    features['net_charge'] = np.sum(charges)

    features['mean_polarity'] = np.mean(polarities) if polarities else 0
    features['mean_flexibility'] = np.mean(flexibilities) if flexibilities else 0

    features['median_hydrophobicity'] = np.median(hydrophobicities) if hydrophobicities else 0
    features['min_hydrophobicity'] = np.min(hydrophobicities) if hydrophobicities else 0
    features['max_hydrophobicity'] = np.max(hydrophobicities) if hydrophobicities else 0

    features['median_volume'] = np.median(volumes) if volumes else 0
    features['min_volume'] = np.min(volumes) if volumes else 0
    features['max_volume'] = np.max(volumes) if volumes else 0

    total_aa = len([aa for aa in sequence_window if aa in STANDARD_AA])
    if total_aa > 0:
        features['positive_charged_ratio'] = len([c for c in charges if c > 0]) / total_aa
        features['negative_charged_ratio'] = len([c for c in charges if c < 0]) / total_aa
        features['polar_aa_ratio'] = np.sum(polarities) / total_aa
    else:
        features['positive_charged_ratio'] = 0
        features['negative_charged_ratio'] = 0
        features['polar_aa_ratio'] = 0
    return features


# ========== Positional physicochemical features (255 features, block 4) ==========
def positional_features(sequence_window):
    """51 positions x 5 properties, named pos_{i}_{hydrophobicity,volume,charge,
    polarity,flexibility}; X and _ contribute 0, exactly as in
    build_high_quality_dataset.py.calculate_position_features."""
    features = {}
    for i, aa in enumerate(sequence_window):
        prefix = 'pos_%d' % i
        if aa in AA_PROPERTIES:
            props = AA_PROPERTIES[aa]
            features['%s_hydrophobicity' % prefix] = props['hydrophobicity']
            features['%s_volume' % prefix] = props['volume']
            features['%s_charge' % prefix] = props['charge']
            features['%s_polarity' % prefix] = props['polarity']
            features['%s_flexibility' % prefix] = props['flexibility']
        else:
            for prop in ('hydrophobicity', 'volume', 'charge', 'polarity', 'flexibility'):
                features['%s_%s' % (prefix, prop)] = 0
    return features


# ========== Window composition + BLOSUM62 + central residue (blocks 2/5/6) ==========
def blosum_features(seq, pos):
    """38 features in three blocks:
       20 window residue composition (w{A..V}), 14 BLOSUM62 (blosum_*),
       4 central-residue descriptors (center_*); follows step7v4_merge_cached.py."""
    f = {}
    c = pos - 1  # 0-based
    if not seq or c < 0 or c >= len(seq):
        return {k: np.nan for k in ['blosum_mean', 'blosum_std', 'blosum_sum', 'blosum_max', 'blosum_min',
                                    'blosum_center', 'blosum_hi_ratio', 'blosum_lo_ratio', 'blosum_upstream',
                                    'blosum_downstream', 'blosum_asym', 'blosum_c3', 'blosum_outer',
                                    'blosum_c3_outer', 'center_charged', 'center_polar', 'center_hydro',
                                    'center_consec'] + ['w%s' % a for a in STANDARD_AA]}
    caa = seq[c]
    s, e = max(0, c - 25), min(len(seq), c + 26)
    win = seq[s:e]
    off = c - s

    sc = [_bl(a, caa) for a in win]
    f['blosum_mean'] = np.mean(sc)
    f['blosum_std'] = np.std(sc)
    f['blosum_sum'] = np.sum(sc)
    f['blosum_max'] = np.max(sc)
    f['blosum_min'] = np.min(sc)
    f['blosum_center'] = sc[off]
    f['blosum_hi_ratio'] = np.mean([1 if v >= 3 else 0 for v in sc])
    f['blosum_lo_ratio'] = np.mean([1 if v <= -1 else 0 for v in sc])
    up = sc[:off] if off > 0 else [0]
    dn = sc[off + 1:] if off < len(sc) - 1 else [0]
    f['blosum_upstream'] = np.mean(up)
    f['blosum_downstream'] = np.mean(dn)
    f['blosum_asym'] = np.mean(up) - np.mean(dn)
    inn = sc[max(0, off - 3):off + 4]
    out = sc[:max(0, off - 3)] + sc[off + 4:]
    f['blosum_c3'] = np.mean(inn)
    f['blosum_outer'] = np.mean(out) if out else 0
    f['blosum_c3_outer'] = np.mean(inn) - (np.mean(out) if out else 0)

    f['center_charged'] = 1 if caa in 'DEKRH' else 0
    f['center_polar'] = 1 if caa in 'STNQCY' else 0
    f['center_hydro'] = 1 if caa in 'AILVWFM' else 0

    cc = Counter(win)
    for a in STANDARD_AA:
        f['w%s' % a] = cc.get(a, 0) / len(win)

    mc = 1
    co = 1
    for i in range(off + 1, len(win)):
        if win[i] == caa:
            co += 1
            mc = max(mc, co)
        else:
            co = 1
    co = 1
    for i in range(off - 1, -1, -1):
        if win[i] == caa:
            co += 1
            mc = max(mc, co)
        else:
            break
    f['center_consec'] = mc
    return f


# ========== AlphaFold pLDDT (3 features, block 7) ==========
def plddt_features(plddt_data, pos):
    if not plddt_data or not plddt_data.get('residueNumber'):
        return {k: np.nan for k in ['plddt_center', 'plddt_win5', 'plddt_win5_std']}
    plddt = dict(zip(plddt_data['residueNumber'], plddt_data['confidenceScore']))
    f = {}
    f['plddt_center'] = plddt.get(pos, np.nan)
    w5 = [plddt.get(r) for r in range(pos - 5, pos + 6) if r in plddt]
    f['plddt_win5'] = np.mean(w5) if w5 else np.nan
    f['plddt_win5_std'] = np.std(w5) if w5 else np.nan
    return f


# ========== InterPro domains (5 features, block 8) ==========
def domain_features(domains, pos):
    if not domains:
        return {'n_dom': 0, 'in_dom': 0, 'n_dom_types': 0, 'near_dom': 999, 'dom_overlap': 0}
    f = {}
    f['n_dom'] = len(domains)
    f['in_dom'] = 1 if any(d['start'] <= pos <= d['end'] for d in domains) else 0
    f['n_dom_types'] = len(set(d['type'] for d in domains))
    md = 999
    for d in domains:
        if pos < d['start']:
            dist = d['start'] - pos
        elif pos > d['end']:
            dist = pos - d['end']
        else:
            dist = 0
        md = min(md, dist)
    f['near_dom'] = md
    f['dom_overlap'] = sum(1 for d in domains if d['start'] <= pos <= d['end'])
    return f


def _window_of(row, seqs):
    """Sequence window for one row: use the stored 51-aa window when present,
    otherwise cut it from the full sequence."""
    w = row.get('sequence_window')
    if isinstance(w, str) and len(w) > 0:
        return w
    seq = seqs.get(row['protein_id'])
    c = int(row['position']) - 1
    if not seq or c < 0 or c >= len(seq):
        return ''
    return seq[max(0, c - 25):min(len(seq), c + 26)]


def extract_all_features(df, seqs, cache_dir):
    """
    Extract all 337 features for a dataset.

    Parameters
    ----------
    df : pandas.DataFrame with protein_id, position (and preferably sequence_window)
    seqs : dict mapping protein_id -> full sequence
    cache_dir : directory with cached af_plddt_{pid}.json / interpro_{pid}.json

    Returns
    -------
    pandas.DataFrame with the 337 feature columns appended
    (20 aa_freq + 16 physico + 255 positional + 38 blosum/center/window
     + 3 pLDDT + 5 InterPro).
    """
    import pandas as pd

    windows = [ _window_of(row, seqs) for _, row in df.iterrows() ]

    aa_f = [aa_frequency_features(w) for w in windows]
    ph_f = [physicochemical_stats(w) for w in windows]
    po_f = [positional_features(w) for w in windows]

    bfeats = [blosum_features(seqs.get(row['protein_id']), row['position']) for _, row in df.iterrows()]

    pfeats = []
    for _, row in df.iterrows():
        cache = os.path.join(cache_dir, 'af_plddt_%s.json' % row['protein_id'])
        plddt_data = None
        if os.path.exists(cache):
            with open(cache) as f:
                plddt_data = json.load(f)
        pfeats.append(plddt_features(plddt_data, row['position']))

    dfeats = []
    for _, row in df.iterrows():
        cache = os.path.join(cache_dir, 'interpro_%s.json' % row['protein_id'])
        doms = []
        if os.path.exists(cache):
            with open(cache) as f:
                doms = json.load(f)
        dfeats.append(domain_features(doms, row['position']))

    return pd.concat([df.reset_index(drop=True),
                      pd.DataFrame(aa_f).reset_index(drop=True),
                      pd.DataFrame(ph_f).reset_index(drop=True),
                      pd.DataFrame(po_f).reset_index(drop=True),
                      pd.DataFrame(bfeats).reset_index(drop=True),
                      pd.DataFrame(pfeats).reset_index(drop=True),
                      pd.DataFrame(dfeats).reset_index(drop=True)], axis=1)


if __name__ == '__main__':
    print("Feature Engineering Functions Loaded (revised)")
    print("8 blocks: 20 aa_freq + 20 window + 16 physico + 255 positional "
          "+ 14 BLOSUM62 + 4 central + 3 pLDDT + 5 InterPro = 337")
