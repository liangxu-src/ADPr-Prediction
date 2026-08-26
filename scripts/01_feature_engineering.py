# -*- coding: utf-8 -*-
"""
Feature Engineering Functions for ADPr Prediction
337 features across 6 categories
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
    BLOSUM62[parts[0]] = {a: int(parts[i+1]) for i, a in enumerate('ACDEFGHIKLMNPQRSTVWY')}

STANDARD_AA = 'ACDEFGHIKLMNPQRSTVWY'

def _bl(a1, a2):
    """Get BLOSUM62 score between two amino acids"""
    return BLOSUM62.get(a1, {}).get(a2, 0)


def blosum_features(seq, pos):
    """
    Extract BLOSUM62-derived conservation features (38 features)
    
    Parameters:
    -----------
    seq : str
        Protein sequence
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 38 BLOSUM62 features
    """
    f = {}
    c = pos - 1  # Convert to 0-based
    
    if not seq or c < 0 or c >= len(seq):
        return {k: np.nan for k in [
            'blosum_mean', 'blosum_std', 'blosum_sum', 'blosum_max', 'blosum_min',
            'blosum_center', 'blosum_hi_ratio', 'blosum_lo_ratio',
            'blosum_upstream', 'blosum_downstream', 'blosum_asym',
            'blosum_c3', 'blosum_outer', 'blosum_c3_outer',
            'center_charged', 'center_polar', 'center_hydro', 'center_consec'
        ] + [f'w{a}' for a in STANDARD_AA]}
    
    caa = seq[c]
    s, e = max(0, c-25), min(len(seq), c+26)
    win = seq[s:e]
    off = c - s
    
    # BLOSUM62 scores against center residue
    sc = [_bl(a, caa) for a in win]
    
    # Basic statistics
    f['blosum_mean'] = np.mean(sc)
    f['blosum_std'] = np.std(sc)
    f['blosum_sum'] = np.sum(sc)
    f['blosum_max'] = np.max(sc)
    f['blosum_min'] = np.min(sc)
    f['blosum_center'] = sc[off]
    
    # High/low score ratios
    f['blosum_hi_ratio'] = np.mean([1 if s >= 3 else 0 for s in sc])
    f['blosum_lo_ratio'] = np.mean([1 if s <= -1 else 0 for s in sc])
    
    # Upstream/downstream comparison
    up = sc[:off] if off > 0 else [0]
    dn = sc[off+1:] if off < len(sc)-1 else [0]
    f['blosum_upstream'] = np.mean(up)
    f['blosum_downstream'] = np.mean(dn)
    f['blosum_asym'] = np.mean(up) - np.mean(dn)
    
    # Center vs outer comparison
    inn = sc[max(0, off-3):off+4]
    out = sc[:max(0, off-3)] + sc[off+4:]
    f['blosum_c3'] = np.mean(inn)
    f['blosum_outer'] = np.mean(out) if out else 0
    f['blosum_c3_outer'] = np.mean(inn) - (np.mean(out) if out else 0)
    
    # Center residue properties
    f['center_charged'] = 1 if caa in 'DEKRH' else 0
    f['center_polar'] = 1 if caa in 'STNQCY' else 0
    f['center_hydro'] = 1 if caa in 'AILVWFM' else 0
    
    # Amino acid frequencies in window
    cc = Counter(win)
    for a in STANDARD_AA:
        f[f'w{a}'] = cc.get(a, 0) / len(win)
    
    # Consecutive same residue count
    mc = 1
    co = 1
    for i in range(off+1, len(win)):
        if win[i] == caa:
            co += 1
            mc = max(mc, co)
        else:
            co = 1
    co = 1
    for i in range(off-1, -1, -1):
        if win[i] == caa:
            co += 1
            mc = max(mc, co)
        else:
            break
    f['center_consec'] = mc
    
    return f


def plddt_features(plddt_data, pos):
    """
    Extract AlphaFold pLDDT confidence features (3 features)
    
    Parameters:
    -----------
    plddt_data : dict
        AlphaFold pLDDT data with residueNumber and confidenceScore
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 3 pLDDT features
    """
    if not plddt_data or not plddt_data.get('residueNumber'):
        return {k: np.nan for k in ['plddt_center', 'plddt_win5', 'plddt_win5_std']}
    
    plddt = dict(zip(plddt_data['residueNumber'], plddt_data['confidenceScore']))
    f = {}
    
    f['plddt_center'] = plddt.get(pos, np.nan)
    
    w5 = [plddt.get(r) for r in range(pos-5, pos+6) if r in plddt]
    f['plddt_win5'] = np.mean(w5) if w5 else np.nan
    f['plddt_win5_std'] = np.std(w5) if w5 else np.nan
    
    return f


def domain_features(domains, pos):
    """
    Extract InterPro protein domain features (5 features)
    
    Parameters:
    -----------
    domains : list
        List of domain dicts with start, end, type keys
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 5 InterPro domain features
    """
    if not domains:
        return {'n_dom': 0, 'in_dom': 0, 'n_dom_types': 0, 'near_dom': 999, 'dom_overlap': 0}
    
    f = {}
    f['n_dom'] = len(domains)
    f['in_dom'] = 1 if any(d['start'] <= pos <= d['end'] for d in domains) else 0
    f['n_dom_types'] = len(set(d['type'] for d in domains))
    
    # Distance to nearest domain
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


def extract_all_features(df, seqs, cache_dir):
    """
    Extract all 337 features for a dataset
    
    Parameters:
    -----------
    df : pandas.DataFrame
        DataFrame with protein_id and position columns
    seqs : dict
        Dictionary mapping protein_id to sequence
    cache_dir : str
        Directory containing cached pLDDT and InterPro data
    
    Returns:
    --------
    pandas.DataFrame : DataFrame with all 337 features added
    """
    import pandas as pd
    
    bfeats = [blosum_features(seqs.get(row['protein_id']), row['position']) for _, row in df.iterrows()]
    bdf = pd.DataFrame(bfeats)
    
    pfeats = []
    for _, row in df.iterrows():
        pid = row['protein_id']
        cache = os.path.join(cache_dir, f'af_plddt_{pid}.json')
        plddt_data = None
        if os.path.exists(cache):
            with open(cache) as f:
                plddt_data = json.load(f)
        pfeats.append(plddt_features(plddt_data, row['position']))
    pdf = pd.DataFrame(pfeats)
    
    dfeats = []
    for _, row in df.iterrows():
        pid = row['protein_id']
        cache = os.path.join(cache_dir, f'interpro_{pid}.json')
        doms = []
        if os.path.exists(cache):
            with open(cache) as f:
                doms = json.load(f)
        dfeats.append(domain_features(doms, row['position']))
    ddf = pd.DataFrame(dfeats)
    
    return pd.concat([df.reset_index(drop=True), 
                      bdf.reset_index(drop=True),
                      pdf.reset_index(drop=True), 
                      ddf.reset_index(drop=True)], axis=1)


# ========== Amino Acid Composition Features (20 features) ==========
def aa_composition_features(seq, pos):
    """
    Extract amino acid composition features (20 features)
    
    Parameters:
    -----------
    seq : str
        Protein sequence
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 20 amino acid frequency features
    """
    f = {}
    c = pos - 1  # 0-based
    
    if not seq or c < 0 or c >= len(seq):
        return {f'aa_{a}': np.nan for a in STANDARD_AA}
    
    s, e = max(0, c-25), min(len(seq), c+26)
    win = seq[s:e]
    cc = Counter(win)
    
    for a in STANDARD_AA:
        f[f'aa_{a}'] = cc.get(a, 0) / len(win)
    
    return f


# ========== Physicochemical Properties (15 features) ==========
# Amino acid property scales
HYDROPHOBICITY = {
    'A': 1.8, 'R': -4.5, 'N': -3.5, 'D': -3.5, 'C': 2.5,
    'Q': -3.5, 'E': -3.5, 'G': -0.4, 'H': -3.2, 'I': 4.5,
    'L': 3.8, 'K': -3.9, 'M': 1.9, 'F': 2.8, 'P': -1.6,
    'S': -0.8, 'T': -0.7, 'W': -0.9, 'Y': -1.3, 'V': 4.2
}

VOLUME = {
    'A': 88.6, 'R': 173.4, 'N': 114.1, 'D': 111.1, 'C': 108.5,
    'Q': 143.8, 'E': 138.4, 'G': 60.1, 'H': 153.2, 'I': 166.7,
    'L': 166.7, 'K': 168.6, 'M': 162.9, 'F': 189.9, 'P': 112.7,
    'S': 89.0, 'T': 116.1, 'W': 227.8, 'Y': 193.6, 'V': 140.0
}

CHARGE = {
    'A': 0, 'R': 1, 'N': 0, 'D': -1, 'C': 0,
    'Q': 0, 'E': -1, 'G': 0, 'H': 0.5, 'I': 0,
    'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0,
    'S': 0, 'T': 0, 'W': 0, 'Y': 0, 'V': 0
}

POLARITY = {
    'A': 0, 'R': 1, 'N': 1, 'D': 1, 'C': 0,
    'Q': 1, 'E': 1, 'G': 0, 'H': 1, 'I': 0,
    'L': 0, 'K': 1, 'M': 0, 'F': 0, 'P': 0,
    'S': 1, 'T': 1, 'W': 0, 'Y': 1, 'V': 0
}

FLEXIBILITY = {
    'A': 0.360, 'R': 0.529, 'N': 0.431, 'D': 0.509, 'C': 0.345,
    'Q': 0.494, 'E': 0.497, 'G': 0.544, 'H': 0.391, 'I': 0.326,
    'L': 0.334, 'K': 0.484, 'M': 0.364, 'F': 0.313, 'P': 0.438,
    'S': 0.417, 'T': 0.400, 'W': 0.326, 'Y': 0.337, 'V': 0.330
}


def physicochemical_features(seq, pos):
    """
    Extract physicochemical property features (15 features)
    5 properties × 5 statistics (mean, std, median, min, max)
    
    Parameters:
    -----------
    seq : str
        Protein sequence
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 15 physicochemical features
    """
    f = {}
    c = pos - 1
    
    if not seq or c < 0 or c >= len(seq):
        props = ['hydro', 'volume', 'charge', 'polar', 'flex']
        stats = ['mean', 'std', 'median', 'min', 'max']
        return {f'{p}_{s}': np.nan for p in props for s in stats}
    
    s, e = max(0, c-25), min(len(seq), c+26)
    win = seq[s:e]
    
    scales = [
        ('hydro', HYDROPHOBICITY),
        ('volume', VOLUME),
        ('charge', CHARGE),
        ('polar', POLARITY),
        ('flex', FLEXIBILITY)
    ]
    
    for name, scale in scales:
        vals = [scale.get(a, 0) for a in win]
        f[f'{name}_mean'] = np.mean(vals)
        f[f'{name}_std'] = np.std(vals)
        f[f'{name}_median'] = np.median(vals)
        f[f'{name}_min'] = np.min(vals)
        f[f'{name}_max'] = np.max(vals)
    
    return f


# ========== Positional Features (255 features) ==========
def positional_features(seq, pos):
    """
    Extract positional features (255 features)
    5 physicochemical properties × 51 positions
    
    Parameters:
    -----------
    seq : str
        Protein sequence
    pos : int
        1-based position of modification site
    
    Returns:
    --------
    dict : 255 positional features
    """
    f = {}
    c = pos - 1
    
    if not seq or c < 0 or c >= len(seq):
        for i in range(51):
            for prop in ['hydro', 'volume', 'charge', 'polar', 'flex']:
                f[f'pos_{i}_{prop}'] = np.nan
        return f
    
    s, e = max(0, c-25), min(len(seq), c+26)
    win = seq[s:e]
    offset = c - s
    
    scales = [
        ('hydro', HYDROPHOBICITY),
        ('volume', VOLUME),
        ('charge', CHARGE),
        ('polar', POLARITY),
        ('flex', FLEXIBILITY)
    ]
    
    for i, aa in enumerate(win):
        for prop_name, scale in scales:
            f[f'pos_{i}_{prop_name}'] = scale.get(aa, 0)
    
    return f


if __name__ == '__main__':
    print("Feature Engineering Functions Loaded")
    print(f"Total features: 20 (AA) + 15 (physico) + 255 (positional) + 38 (BLOSUM62) + 3 (pLDDT) + 5 (InterPro) = 337")
