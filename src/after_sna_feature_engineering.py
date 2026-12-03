"""Build the ENGB Twitch After SNA feature table.

Run from the repository root with:
    python src/after_sna_feature_engineering.py

The output keeps ``node_id`` for row alignment and excludes the ``mature`` target.
"""

from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd
from sklearn.utils.validation import check_array


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "twitch" / "ENGB" / "processed"
NETWORK_DIR = PROCESSED_DIR / "network_analysis"

BASELINE_FILE = PROCESSED_DIR / "before_sna_cleaned.csv"
EDGES_FILE = NETWORK_DIR / "ENGB_edge_list.csv"
NETWORK_METRICS_FILE = NETWORK_DIR / "ENGB_advanced_node_metrics.csv"
COMMUNITIES_FILE = NETWORK_DIR / "ENGB_communities.csv"
OUTPUT_FILE = PROCESSED_DIR / "after_sna_features.csv"

NETWORK_METRIC_COLUMNS = (
    "degree",
    "degree_centrality",
    "betweenness_centrality",
    "closeness_centrality",
    "pagerank",
    "clustering_coefficient",
)
COMMUNITY_COLUMNS = ("community_id",)


def _validate_required_columns(data, required_columns, file_name):
    """Stop early when an input CSV does not contain required fields."""
    missing_columns = set(required_columns).difference(data.columns)
    if missing_columns:
        raise ValueError(
            f"{file_name} is missing required columns: "
            f"{', '.join(sorted(missing_columns))}"
        )


def _validate_node_ids(data, file_name):
    """Require each input table to contain one non-empty row per node ID."""
    if data["node_id"].isna().any():
        raise ValueError(f"Missing node_id values found in {file_name}.")

    data["node_id"] = data["node_id"].astype("string").str.strip()
    if data["node_id"].eq("").any():
        raise ValueError(f"Blank node_id values found in {file_name}.")
    if data["node_id"].duplicated().any():
        raise ValueError(f"Duplicate node_id values found in {file_name}.")


def _validate_node_coverage(baseline_ids, input_ids, file_name):
    """Require a network table to describe exactly the baseline node set."""
    missing_ids = baseline_ids.difference(input_ids)
    extra_ids = input_ids.difference(baseline_ids)

    if missing_ids or extra_ids:
        details = []
        if missing_ids:
            details.append(f"missing {len(missing_ids)} baseline nodes")
        if extra_ids:
            details.append(f"contains {len(extra_ids)} unknown nodes")
        raise ValueError(f"{file_name} {', '.join(details)}.")


def _validate_numeric_features(data, columns, file_name):
    """Use scikit-learn validation to reject non-numeric or non-finite values."""
    try:
        check_array(data.loc[:, columns].to_numpy(), dtype="numeric")
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Invalid numeric feature values found in {file_name}."
        ) from error


def _validate_graph_degrees(baseline_ids, edges, network_metrics):
    """Check saved degree values against an undirected NetworkX graph."""
    graph = nx.Graph()
    graph.add_nodes_from(baseline_ids)
    graph.add_edges_from(edges[["from", "to"]].itertuples(index=False, name=None))

    graph_degrees = np.fromiter(
        (graph.degree(node_id) for node_id in baseline_ids),
        dtype=np.int64,
        count=len(baseline_ids),
    )
    saved_degrees = (
        network_metrics.set_index("node_id")
        .loc[list(baseline_ids), "degree"]
        .to_numpy(dtype=np.int64)
    )

    if not np.array_equal(graph_degrees, saved_degrees):
        raise ValueError(
            "Degree values in the advanced metrics file do not match "
            "the ENGB edge list."
        )


def create_after_sna_features():
    """Merge baseline attributes with node-level network features and save CSV."""
    print("[1/5] Loading and validating ENGB input files...")

    for file_path in (
        BASELINE_FILE,
        EDGES_FILE,
        NETWORK_METRICS_FILE,
        COMMUNITIES_FILE,
    ):
        if not file_path.exists():
            raise FileNotFoundError(f"Required input file was not found: {file_path}")

    baseline = pd.read_csv(BASELINE_FILE, dtype={"node_id": "string"})
    edges = pd.read_csv(EDGES_FILE, dtype={"from": "string", "to": "string"})
    network_metrics = pd.read_csv(
        NETWORK_METRICS_FILE, dtype={"node_id": "string"}
    )
    communities = pd.read_csv(COMMUNITIES_FILE, dtype={"node_id": "string"})

    _validate_required_columns(
        baseline, ("node_id", "mature"), BASELINE_FILE.name
    )
    _validate_required_columns(edges, ("from", "to"), EDGES_FILE.name)
    _validate_required_columns(
        network_metrics,
        ("node_id", *NETWORK_METRIC_COLUMNS),
        NETWORK_METRICS_FILE.name,
    )
    _validate_required_columns(
        communities,
        ("node_id", *COMMUNITY_COLUMNS),
        COMMUNITIES_FILE.name,
    )

    for data, file_name in (
        (baseline, BASELINE_FILE.name),
        (network_metrics, NETWORK_METRICS_FILE.name),
        (communities, COMMUNITIES_FILE.name),
    ):
        _validate_node_ids(data, file_name)

    if edges[["from", "to"]].isna().any().any():
        raise ValueError(f"Missing edge endpoints found in {EDGES_FILE.name}.")
    edges["from"] = edges["from"].astype("string").str.strip()
    edges["to"] = edges["to"].astype("string").str.strip()
    if edges[["from", "to"]].eq("").any().any():
        raise ValueError(f"Blank edge endpoints found in {EDGES_FILE.name}.")

    baseline_ids = set(baseline["node_id"])
    network_ids = set(network_metrics["node_id"])
    community_ids = set(communities["node_id"])

    _validate_node_coverage(baseline_ids, network_ids, NETWORK_METRICS_FILE.name)
    _validate_node_coverage(baseline_ids, community_ids, COMMUNITIES_FILE.name)

    edge_ids = set(edges["from"]).union(edges["to"])
    unknown_edge_ids = edge_ids.difference(baseline_ids)
    if unknown_edge_ids:
        raise ValueError(
            f"{EDGES_FILE.name} contains {len(unknown_edge_ids)} unknown node IDs."
        )

    print("[2/5] Validating baseline and network feature values...")
    baseline_columns = [
        column for column in baseline.columns if column not in {"node_id", "mature"}
    ]
    if not baseline_columns:
        raise ValueError("No baseline feature columns were found.")
    if baseline[baseline_columns].isna().any().any():
        raise ValueError("Missing baseline feature values were found.")

    for column in NETWORK_METRIC_COLUMNS:
        network_metrics[column] = pd.to_numeric(
            network_metrics[column], errors="coerce"
        )
    _validate_numeric_features(
        network_metrics, NETWORK_METRIC_COLUMNS, NETWORK_METRICS_FILE.name
    )
    _validate_numeric_features(baseline, baseline_columns, BASELINE_FILE.name)

    degree_values = network_metrics["degree"].to_numpy(dtype=np.float64)
    if not np.equal(degree_values, np.floor(degree_values)).all():
        raise ValueError("Degree values must be whole numbers.")

    communities["community_id"] = pd.to_numeric(
        communities["community_id"], errors="coerce"
    )
    community_values = communities["community_id"].to_numpy(dtype=np.float64)
    if (
        not np.isfinite(community_values).all()
        or not np.equal(community_values, np.floor(community_values)).all()
        or (community_values < 1).any()
    ):
        raise ValueError("Community IDs must be finite positive integers.")
    communities["community_id"] = communities["community_id"].astype("int64")

    print("[3/5] Comparing NetworkX graph degrees with saved metrics...")
    _validate_graph_degrees(baseline["node_id"].tolist(), edges, network_metrics)

    print("[4/5] Merging features by node_id...")
    baseline_features = baseline.drop(columns=["mature"])
    network_features = network_metrics[
        ["node_id", *NETWORK_METRIC_COLUMNS]
    ].merge(
        communities[["node_id", *COMMUNITY_COLUMNS]],
        on="node_id",
        how="inner",
        validate="one_to_one",
    )

    after_sna_features = baseline_features.merge(
        network_features,
        on="node_id",
        how="left",
        validate="one_to_one",
        sort=False,
    )

    if len(after_sna_features) != len(baseline):
        raise ValueError("The After SNA table does not preserve all baseline nodes.")
    if not after_sna_features["node_id"].equals(baseline["node_id"]):
        raise ValueError("Node order changed while merging the feature tables.")
    if after_sna_features.isna().any().any():
        raise ValueError("Missing values were found in the After SNA feature table.")
    if "mature" in after_sna_features.columns:
        raise ValueError("The target column mature must not be included in X.")

    print("[5/5] Saving the ML-ready feature table...")
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    temporary_output = OUTPUT_FILE.with_suffix(".csv.tmp")
    after_sna_features.to_csv(temporary_output, index=False, encoding="utf-8")
    temporary_output.replace(OUTPUT_FILE)

    print("After SNA feature table created.")
    print(f"Nodes: {len(after_sna_features)}")
    print(f"Features: {len(after_sna_features.columns) - 1}")
    print(f"Target included: {'mature' in after_sna_features.columns}")
    print(f"Output: {OUTPUT_FILE.relative_to(PROJECT_ROOT)}")

    return OUTPUT_FILE


if __name__ == "__main__":
    create_after_sna_features()
