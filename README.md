# ADP-Ribosylation Prediction Model (v3)

## Overview

This folder contains the final training and validation code for the ADPr prediction model using 337 interpretable features across 6 categories.

## Feature Categories (337 total)

| Category                   | Features | Description                                                          |
| -------------------------- | -------- | -------------------------------------------------------------------- |
| Amino acid composition     | 20       | Frequency of each AA type in 51-residue window                       |
| Physicochemical properties | 15       | Hydrophobicity, volume, charge, polarity, flexibility (5 stats each) |
| Positional features        | 255      | 5 physicochemical properties × 51 window positions                  |
| BLOSUM62 conservation      | 38       | Evolutionary conservation patterns                                   |
| AlphaFold pLDDT            | 3        | Structural confidence scores                                         |
| InterPro domain            | 5        | Distance to/overlap with functional domains                          |

## Training Data

- **Source**: 2018-cell_report, 2019-mcp, 2020-cell_report (human only)
- **Samples**: 10,974 (5,487 positive / 5,487 negative)
- **Negative samples**: Phosphorylation sites from mmc6.xlsx (2018-cell_report)
- **Window size**: 51 residues (±25 around modification site)

## Validation Datasets

| Dataset      | Samples | Source                                    |
| ------------ | ------- | ----------------------------------------- |
| 2021-cells   | 4,638   | Buch-Larsen SC et al. (cell-level ADPr)  |
| 2021-nc-HPF1 | 10,232  | Hendriks IA et al. (HPF1-dependent ADPr) |
| 2016-nc      | 1,676   | Martello R et al. (nucleolar ADPr)       |

## Scripts

| Script                        | Description                                             |
| ----------------------------- | ------------------------------------------------------- |
| `01_feature_engineering.py` | Feature extraction functions (BLOSUM62, pLDDT, domains) |
| `02_train_models.py`        | Train 13 classifiers with default hyperparameters       |
| `03_evaluate_models.py`     | Evaluate all models on 3 validation datasets            |
| `04_ensemble_comparison.py` | Compare 5 ensemble strategies                           |
| `05_shap_analysis.py`       | SHAP feature importance and interpretability            |
