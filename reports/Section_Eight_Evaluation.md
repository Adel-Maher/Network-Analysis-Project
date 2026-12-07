# Section 8 Report — Model Execution and Performance Evaluation

## Setup

Binary node classification of the `mature` label on the ENGB Twitch network (7,126 users). Positive class is `mature=True` (encoded 1); `node_id` is used only for alignment.

| Item | Value |
|---|---|
| Predictors | 3,173 Before-SNA; 3,180 After-SNA (+7 network columns) |
| Split | Stratified 80/20, `random_state=42` — 5,700 train / 1,426 test (778 `True`, 648 `False`) |
| Selection | 5-fold cross-validation on Before-SNA training nodes, positive-class F1 |
| Selected model | Logistic Regression, `C=0.1`, no class weighting (CV F1 0.6482 ± 0.0124) |
| Comparison model | Random Forest, 100 trees, leaf 2, balanced subsample (CV F1 0.6311 ± 0.0159) |
| Preprocessing | Fitted inside each pipeline on training folds only; `community_id` one-hot encoded; continuous columns scaled |

**Reproduction note.** Section 7's artifacts were not in the repository and were regenerated from the written specification. The archived notebook deviated from that specification (cross-validated on After-SNA, selected by ROC-AUC, smaller hyperparameter grid, scaled the binary attributes); the reproduction follows the report. The scaling correction alone raises Logistic Regression ROC-AUC from 0.55 to 0.63, which is why the selected family is Logistic Regression here rather than Random Forest.

## Held-out results

All four experiments use the same test nodes; precision, recall, and F1 are for `mature=True`, and macro-F1 treats both classes equally.

| Model | Feature set | Accuracy | Precision | Recall | F1 | ROC-AUC | macro-F1 |
|---|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | Before-SNA | 0.5968 | 0.6201 | 0.6735 | 0.6457 | 0.6325 | 0.5889 |
| Logistic Regression | After-SNA | **0.6038** | 0.6279 | 0.6722 | **0.6493** | 0.6379 | 0.5970 |
| Random Forest | Before-SNA | 0.5996 | 0.6332 | 0.6324 | 0.6328 | 0.6473 | 0.5963 |
| Random Forest | After-SNA | 0.6066 | **0.6456** | 0.6183 | 0.6316 | **0.6489** | 0.6048 |
| Majority baseline | — | 0.5456 | 0.5456 | 1.0000 | 0.7060 | — | 0.3530 |

The baseline predicts `True` for every node, so its positive-class F1 (0.706) is higher than either model's while its accuracy is 5.1–6.1 points lower and it never predicts `False`. Accuracy, balanced accuracy (≈0.59–0.61 for the models, 0.50 for chance) and ROC-AUC are the meaningful comparisons; F1 should not be read alone.

## Before-SNA vs After-SNA

| Model | Accuracy | Precision | Recall | F1 | ROC-AUC | macro-F1 |
|---|---:|---:|---:|---:|---:|---:|
| Logistic Regression | +0.0070 | +0.0077 | −0.0013 | +0.0036 | +0.0054 | +0.0081 |
| Random Forest | +0.0070 | +0.0124 | −0.0141 | −0.0011 | +0.0016 | +0.0085 |

No change exceeds 1.5 points, every other change is below 0.9 points, and the sign of the F1 change differs between the two models. With 1,426 test nodes the 95% confidence interval on accuracy is ±2.5 points — wider than every observed difference.

| Paired comparison | Correct only in first / second | McNemar p |
|---|---:|---:|
| Logistic Regression, Before vs After | 44 / 54 | 0.363 |
| Random Forest, Before vs After | 116 / 126 | 0.563 |
| Random Forest vs Logistic Regression (Before) | 144 / 140 | 0.859 |

## Findings

- **The network features add no measurable predictive value.** Differences are within the uncertainty of a single split, F1 moves in opposite directions for the two models, and the paired tests find no significant change (p = 0.363 and 0.563).
- **The models do learn, but modestly.** They exceed majority-class accuracy by 5.1–6.1 points and reach ROC-AUC 0.63–0.65 and balanced accuracy ≈ 0.59–0.61.
- **Model choice is criterion-dependent.** Logistic Regression wins on positive-class F1 and accuracy, Random Forest on ROC-AUC; on the held-out set the two are statistically indistinguishable (p = 0.859).
- **Most of the signal is not structural.** Seven structural columns against 3,173 profile attributes is a small perturbation of the input space; Section 9 identifies which features actually carry the signal.

## Limitations

- **Single split.** One 80/20 split gives ±2.5-point confidence intervals on accuracy; effects below that size cannot be resolved.
- **Transductive setup.** Graph metrics use the full friendship graph including test nodes, so results apply to existing users whose network position is known.
- **Fixed threshold, high dimensionality.** Probabilities are thresholded at 0.5 (no threshold tuning), and 3,173 predictors are fit against 5,700 training rows.

## Artifacts

- `data/twitch/ENGB/processed/section7_outputs/` — `ml_split_ids.csv`, `model_selection_cv.csv`, `model_config.json`
- `data/twitch/ENGB/processed/section8_outputs/` — metrics, baseline, Before/After delta, predictions, ROC coordinates, confusion counts
- `images/section8_roc_curves.png`, `images/section8_confusion_matrices.png`
- Code: `notebooks/PartB_ML.ipynb` (Sections 6–8), reproducible with `random_state=42`

Section 9 should use `section8_predictions.csv` and the metric tables to explain why the structural features do not help and which features do; feature importance and interpretation are its remaining work.
