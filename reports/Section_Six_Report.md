# Section 6 Report — After SNA Feature Engineering

## Scope and method

This section prepares the ENGB Twitch node-classification data for the machine-learning stages that follow. It combines the Section 2 baseline attributes with the node-level network metrics from Sections 3–5, matching records by `node_id`.

The implementation uses **pandas** to load and merge the CSV files. The baseline comes from `before_sna_cleaned.csv`; `node_id` is retained as a row key and `mature` is excluded from the feature table because it is the prediction target. Network metrics are read from `ENGB_advanced_node_metrics.csv`, and `community_id` is read from `ENGB_communities.csv`.

The output includes degree, degree centrality, betweenness centrality, closeness centrality, PageRank, clustering coefficient, and community ID. **NetworkX** rebuilds an undirected graph from the Section 3 edge list and checks that its degree values match the saved advanced metrics. **NumPy** supports the numeric and degree consistency checks, and **scikit-learn** validates that the baseline and network feature arrays contain numeric, finite values before saving.

Pair-level measures such as common neighbors and Jaccard similarity are not included because this project performs node classification rather than link prediction.

## Reproducible execution

Run the merge from the repository root with:

```sh
python src/after_sna_feature_engineering.py
```

The notebook version is available at `notebooks/PartB_ML.ipynb`. It calls the reusable script and displays a preview of the saved feature table.

Before saving, the script checks required columns, unique and non-empty node IDs, exact node coverage across the baseline, metrics, and community tables, valid edge endpoints, finite numeric features, and agreement between NetworkX degrees and the saved degree column. The output retains the baseline node order and excludes `mature`.

The required packages (`pandas`, `numpy`, `networkx`, and `scikit-learn`) are already listed in `requirements.txt`.

## Output

The generated file is:

- `data/twitch/ENGB/processed/after_sna_features.csv` — one row per user, containing the baseline attributes and node-level network features.

The ENGB output contains **7,126 users** and **3,181 columns**: `node_id` plus **3,180 feature columns**. The `mature` target is not included; target labels remain in `before_sna_target.csv`.

## Use in Section 7

Section 7 can join `after_sna_features.csv` with `before_sna_target.csv` by `node_id`. Drop `node_id` before model fitting, and treat `community_id` as a categorical feature. The graph metrics use the available friendship graph without using the `mature` labels; this is a transductive node-classification setup because graph structure is available for the full node set.

This section produces the feature table only. Model selection, training, and performance evaluation are handled in the following sections.
