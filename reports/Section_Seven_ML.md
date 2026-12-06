Section 7 Report - ML Model Selection and Experimental Setup

## Scope

This section defines the machine-learning experiment for the ENGB Twitch social network. The project predicts whether a streamer uses explicit language, represented by the binary target `mature`. Section 6 prepares the feature tables; Section 8 is responsible for running the selected model and reporting its measured performance; Section 9 interprets the results and feature importance.

The work in this section establishes the prediction task, feature sets, candidate models, validation method, split, selection criterion, and safeguards against information leakage. Model scores are intentionally not reported here because they must come from running the experiment on the project data.

## Prediction task

The task is binary node classification. Each example represents one Twitch user (node). The model input is the user's available attributes and, in the After-SNA condition, network-derived measures. The output is the predicted `mature` label:

- `False` is encoded as 0.
- `True` is encoded as 1 and is the positive class.

The ENGB network is an undirected mutual-friendship graph. This experiment uses the observed graph structure for the full node set while withholding the target labels of the test users. It is therefore a **transductive node-classification setup**: the graph is known at prediction time, but labels for the test users are not. This setup does not estimate performance on new users whose network positions are unknown.

## Feature sets

The comparison uses two feature sets with the same users and target.

| Condition | Model inputs |
|---|---|
| Before SNA | 3,170 binary node attributes (`feature_0` to `feature_3169`), plus `days`, `views`, and `partner` |
| After SNA | The Before-SNA inputs plus `degree`, `degree_centrality`, `betweenness_centrality`, `closeness_centrality`, `pagerank`, `clustering_coefficient`, and `community_id` |

The two feature tables contain 3,173 and 3,180 predictors respectively, excluding identifiers and the target. `node_id` is retained only to align features and labels and is excluded from model inputs. `mature` is the target and is excluded from both feature sets. `community_id` is categorical and is one-hot encoded rather than treated as an ordered numeric value.

The network metrics are created from the ENGB friendship graph in the existing Section 4/Section 6 workflow. They are computed without using the `mature` labels. Pair-level measures such as common neighbors and Jaccard similarity are not included because the selected task is node classification, not link prediction.

## Train/test split and validation

A single stratified 80/20 train/test split is created with random seed 42. The resulting user IDs are saved in `data/twitch/ENGB/processed/section7_outputs/ml_split_ids.csv`. That file must be reused by every model and both feature-set conditions.

The existing R preprocessing pipeline reports a majority-class baseline but does not save its train/test user IDs. To keep the new comparison paired, the majority-class reference is recalculated using the training labels from the saved split. The old baseline score should not be compared as if it used the same test users.

Model selection uses five-fold stratified cross-validation on the training data only. The held-out test set is not used to choose a model, tune settings, or select features. Preprocessing is included inside each model pipeline so that scaling and categorical encoding are fitted within each training fold.

## Candidate models and search settings

Two candidate classifiers are compared:

| Candidate | Preprocessing | Settings considered |
|---|---|---|
| Logistic Regression | Standardize continuous columns; pass binary columns through; one-hot encode `community_id` | `C` = 0.1, 1, or 10; class weighting = none or balanced; maximum iterations = 3,000 |
| Random Forest | Pass numeric/binary columns through; one-hot encode `community_id`; no scaling | 100 trees; maximum depth = unrestricted or 20; minimum leaf size = 2 or 5; class weighting = balanced subsample |

Logistic Regression provides a regularized linear baseline for the high-dimensional binary attributes. Random Forest is included as a nonlinear comparison that can represent interactions between input features. The experiment does not assume in advance that either model will perform better. The class-weight options are evaluated during training because class balance should be handled based on evidence rather than assumed.

The primary model-selection score is F1 for the positive class (`mature=True`). F1 balances precision and recall for the positive class and is used alongside other evaluation measures in Section 8. The candidate and settings with the highest mean cross-validated F1 on the Before-SNA training features are selected. Cross-validation mean and standard deviation, plus the selected settings, are written to `data/twitch/ENGB/processed/section7_outputs/model_selection_cv.csv` and `model_config.json`.

## Paired Before-SNA / After-SNA comparison

After the candidate comparison, the selected model family and settings are held fixed. That configuration is fitted separately on the Before-SNA and After-SNA training feature tables, using the same training users, and evaluated on the same held-out users. The intended difference between these two conditions is the addition of the seven network-derived columns.

Section 8 reports accuracy, precision, recall, F1 for `mature=True`, ROC-AUC, and confusion matrices for both conditions, as well as the majority-class reference. It also reports the After-SNA minus Before-SNA change for each metric. Scores and changes must be copied from the generated outputs after the notebook is run; no sample README values are treated as measured project results.

## Leakage controls and reproducibility

The experiment follows these controls:

1. `mature` is separated from the model inputs before fitting.
2. `node_id` is used only as a join key and is excluded from the predictors.
3. Baseline and After-SNA records are joined and checked by `node_id`; duplicate, missing, or unmatched IDs stop the run.
4. The one stratified split is saved and reused for both feature sets and all models.
5. Cross-validation and model selection use training data only.
6. Learned preprocessing is contained within each scikit-learn pipeline, so each fold fits transformations using its training portion.
7. The test set is reserved for final evaluation.
8. The experiment documents that graph features use the full observed graph, making the result transductive rather than inductive.

## Handoff and generated files

The implementation is in `notebooks/PartB_ML_Model_Selection_Setup.ipynb`. It expects the cleaned baseline table and the Section 6 After-SNA table under `data/twitch/ENGB/processed/`.

The notebook creates the following outputs under `data/twitch/ENGB/processed/section7_outputs/`:

- `ml_split_ids.csv` - saved train/test user IDs for Sections 7 and 8.
- `model_selection_cv.csv` - candidate-model cross-validation comparison.
- `model_config.json` - task, split, validation, and selected-model specification.
- `test_metrics.csv` - final held-out evaluation results for Section 8.
- Confusion-matrix CSV files and `roc_before_after.png` - evaluation outputs for Section 8.

The Section 8 owner should use the same split and model configuration when reporting execution results. The Section 9 owner should base analytical and feature-importance claims on the actual model outputs, not on example statements in the README.
