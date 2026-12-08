# ADP-Ribosylation Prediction Model — pipeline scripts

## Overview

This folder contains the final training and validation code for the ADPr prediction model using 337
interpretable features in 8 blocks.

## Feature Categories (337 total, 8 blocks)

| Block | Features | Description |
| --------------------------------- | -------- | ------------------------------------------------------------------------ |
| Amino-acid composition | 20 | `aa_{A..V}_freq`;  the 20 standard-AA counts |
| Window residue composition | 20 | `w{A..V}`; frequency of each standard AA in the 51-residue window |
| Physicochemical statistics | 16 | mean/std/median/min/max of hydrophobicity and volume, `net_charge`, positive/negative charged ratio, `mean_polarity`, `mean_flexibility`, `polar_aa_ratio` |
| Positional physicochemical | 255 | `pos_{0..50}_{hydrophobicity,volume,charge,polarity,flexibility}` |
| BLOSUM62 conservation | 14 | window BLOSUM62 scores against the central residue: mean, std, sum, max, min, center, hi/lo ratio, upstream, downstream, asymmetry, center-3, outer, center-3 vs outer |
| Central-residue descriptors | 4 | `center_charged`, `center_polar`, `center_hydro`, `center_consec` |
| AlphaFold pLDDT | 3 | `plddt_center`, `plddt_win5` (mean over ±5 residues), `plddt_win5_std` |
| InterPro domain | 5 | `n_dom`, `in_dom`, `n_dom_types`, `near_dom`, `dom_overlap` |

## Training Data

- **Source**: 2018-cell_report, 2019-mcp, 2020-cell_report (human only)
- **Candidate pool**: 21,540 sites (5,487 ADPr positive / 16,053 phosphorylation-derived negative)
- **Training set**: 1:1 balanced 10,974 (5,487/5,487)
- **Window size**: 51 residues (±25 around the modification site)

## Validation Datasets

| Dataset | Samples | Source |
| ------------ | ------- | ---------------------------------------- |
| 2021-Cells | 4,638 | Buch-Larsen SC et al. (cell-level ADPr) |
| 2021-nc-HPF1 | 10,232 | Hendriks IA et al. (HPF1-dependent ADPr) |
| 2016-nc | 1,676 | Martello R et al. (nucleolar ADPr) |

## Scripts

| Script | Description |
| ---------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `01_feature_engineering.py` | Feature-construction functions for the 337 features in 8 blocks. |
| `02_train_models.py` | Train the 13 classifiers on the balanced 10,974-site set with fixed hyperparameters (seed 42). |
| `03_evaluate_models.py` | Score the trained models on the three validation datasets. |
| `04_ensemble_comparison.py` | Compare the five ensemble strategies: average, weighted, median, top-3 and top-5 averages. |
| `05_shap_analysis.py` | Compute SHAP values and feature importances for the fitted models. |
| `06_a-feature_block_ablation.py` | Refit XGBoost with one feature block removed at a time to score each block's contribution on the validation sets. |
| `06_b-reduced_validation.py` | Re-score the published model without retraining on the overlap-controlled and protein-disjoint evaluation sets. |
| `07_central_residue_ablation.py` | Test whether central-residue identity drives the predictions. |
| `08_independence.py` | Recompute the protein-disjoint and full-candidate-pool protocols from the original data. |
| `09_lr_baseline.py` | Logistic-regression baseline under the published pipeline for the 20-, 30- and 337-feature sets. |
| `10_shap_dependence.py` | Directional SHAP dependence of `near_dom` across the six tree-based models on the pooled validation samples. |

