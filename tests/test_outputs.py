"""
Comprehensive tests for PCA and t-SNE Error Clustering task.
Tests verify file existence, format validation, content validation,
correctness, and anti-cheating measures.
"""

import json
from pathlib import Path
import pytest


# ============================================================================
# File Existence Tests
# ============================================================================

def test_pca_html_exists():
    """Verify PCA HTML visualization was created."""
    assert Path("/output/pca_visualization.html").exists(), \
        "PCA HTML visualization file not found"


def test_tsne_html_exists():
    """Verify t-SNE HTML visualization was created."""
    assert Path("/output/tsne_visualization.html").exists(), \
        "t-SNE HTML visualization file not found"


def test_pca_svg_exists():
    """Verify PCA SVG visualization was created."""
    assert Path("/output/pca_visualization.svg").exists(), \
        "PCA SVG visualization file not found"


def test_tsne_svg_exists():
    """Verify t-SNE SVG visualization was created."""
    assert Path("/output/tsne_visualization.svg").exists(), \
        "t-SNE SVG visualization file not found"


def test_cluster_centroids_json_exists():
    """Verify cluster centroids JSON file was created."""
    assert Path("/output/cluster_centroids.json").exists(), \
        "Cluster centroids JSON file not found"


def test_cluster_samples_json_exists():
    """Verify cluster samples JSON file was created."""
    assert Path("/output/cluster_samples.json").exists(), \
        "Cluster samples JSON file not found"


def test_error_summary_json_exists():
    """Verify error summary JSON file was created."""
    assert Path("/output/error_summary.json").exists(), \
        "Error summary JSON file not found"


# ============================================================================
# Format Validation Tests
# ============================================================================

def test_cluster_centroids_json_format():
    """Verify cluster centroids JSON has correct schema."""
    with open("/output/cluster_centroids.json") as f:
        data = json.load(f)

    assert "pca_centroids" in data, "Missing pca_centroids key"
    assert "tsne_centroids" in data, "Missing tsne_centroids key"
    assert isinstance(data["pca_centroids"], list), "pca_centroids must be a list"
    assert isinstance(data["tsne_centroids"], list), "tsne_centroids must be a list"

    # Check structure of centroids
    for centroid in data["pca_centroids"]:
        assert "cluster_id" in centroid, "Missing cluster_id in centroid"
        assert "coordinates" in centroid, "Missing coordinates in centroid"
        assert isinstance(centroid["coordinates"], list), "Coordinates must be a list"
        assert len(centroid["coordinates"]) == 2, "Coordinates must be 2D"


def test_cluster_samples_json_format():
    """Verify cluster samples JSON has correct schema."""
    with open("/output/cluster_samples.json") as f:
        data = json.load(f)

    assert "pca_clusters" in data, "Missing pca_clusters key"
    assert "tsne_clusters" in data, "Missing tsne_clusters key"
    assert isinstance(data["pca_clusters"], dict), "pca_clusters must be a dict"
    assert isinstance(data["tsne_clusters"], dict), "tsne_clusters must be a dict"

    # Check that cluster keys are strings and values are lists
    for cluster_id, samples in data["pca_clusters"].items():
        assert isinstance(cluster_id, str), "Cluster ID must be a string"
        assert isinstance(samples, list), "Sample list must be a list"
        assert all(isinstance(s, int) for s in samples), "All samples must be integers"


def test_error_summary_json_format():
    """Verify error summary JSON has correct schema."""
    with open("/output/error_summary.json") as f:
        data = json.load(f)

    # Check top-level keys
    required_keys = ["total_samples", "error_samples", "error_rate",
                     "pca_analysis", "tsne_analysis", "canary"]
    for key in required_keys:
        assert key in data, f"Missing required key: {key}"

    # Check pca_analysis structure
    assert "n_clusters" in data["pca_analysis"], "Missing n_clusters in pca_analysis"
    assert "clusters" in data["pca_analysis"], "Missing clusters in pca_analysis"
    assert isinstance(data["pca_analysis"]["clusters"], list), "clusters must be a list"

    # Check cluster structure
    for cluster in data["pca_analysis"]["clusters"]:
        required_cluster_keys = ["cluster_id", "sample_count", "mean_error_magnitude",
                                 "dominant_true_class", "dominant_predicted_class"]
        for key in required_cluster_keys:
            assert key in cluster, f"Missing required cluster key: {key}"


def test_pca_html_is_valid():
    """Verify PCA HTML file contains valid HTML content."""
    with open("/output/pca_visualization.html") as f:
        content = f.read()

    assert content.strip(), "PCA HTML file is empty"
    assert "<html" in content.lower() or "<!doctype html" in content.lower(), \
        "PCA HTML file missing HTML tags"


def test_tsne_html_is_valid():
    """Verify t-SNE HTML file contains valid HTML content."""
    with open("/output/tsne_visualization.html") as f:
        content = f.read()

    assert content.strip(), "t-SNE HTML file is empty"
    assert "<html" in content.lower() or "<!doctype html" in content.lower(), \
        "t-SNE HTML file missing HTML tags"


def test_pca_svg_is_valid():
    """Verify PCA SVG file contains valid SVG content."""
    with open("/output/pca_visualization.svg") as f:
        content = f.read()

    assert content.strip(), "PCA SVG file is empty"
    assert "<svg" in content.lower(), "PCA SVG file missing SVG tags"


def test_tsne_svg_is_valid():
    """Verify t-SNE SVG file contains valid SVG content."""
    with open("/output/tsne_visualization.svg") as f:
        content = f.read()

    assert content.strip(), "t-SNE SVG file is empty"
    assert "<svg" in content.lower(), "t-SNE SVG file missing SVG tags"


# ============================================================================
# Content Validation Tests
# ============================================================================

def test_pca_html_is_interactive():
    """Verify PCA HTML contains plotly interactive elements."""
    with open("/output/pca_visualization.html") as f:
        content = f.read().lower()

    assert "plotly" in content, "PCA HTML missing plotly library"
    assert "scatter" in content or "scattergl" in content, \
        "PCA HTML missing scatter plot type"


def test_tsne_html_is_interactive():
    """Verify t-SNE HTML contains plotly interactive elements."""
    with open("/output/tsne_visualization.html") as f:
        content = f.read().lower()

    assert "plotly" in content, "t-SNE HTML missing plotly library"
    assert "scatter" in content or "scattergl" in content, \
        "t-SNE HTML missing scatter plot type"


def test_pca_html_has_title():
    """Verify PCA HTML visualization has appropriate title."""
    with open("/output/pca_visualization.html") as f:
        content = f.read().lower()

    assert "pca" in content, "PCA HTML missing 'PCA' in title or content"


def test_tsne_html_has_title():
    """Verify t-SNE HTML visualization has appropriate title."""
    with open("/output/tsne_visualization.html") as f:
        content = f.read().lower()

    assert "tsne" in content or "t-sne" in content, \
        "t-SNE HTML missing 't-SNE' in title or content"


def test_pca_svg_has_title():
    """Verify PCA SVG visualization has appropriate title."""
    with open("/output/pca_visualization.svg") as f:
        content = f.read()

    assert "PCA" in content or "pca" in content.lower(), \
        "PCA SVG missing 'PCA' in title"


def test_tsne_svg_has_title():
    """Verify t-SNE SVG visualization has appropriate title."""
    with open("/output/tsne_visualization.svg") as f:
        content = f.read()

    assert "t-SNE" in content or "tsne" in content.lower(), \
        "t-SNE SVG missing 't-SNE' in title"


def test_html_hover_info():
    """Verify HTML visualizations contain hover information."""
    with open("/output/pca_visualization.html") as f:
        pca_content = f.read().lower()

    # Check for sample information in hover
    assert "sample" in pca_content or "sample_id" in pca_content, \
        "PCA HTML missing sample information in hover"


# ============================================================================
# Correctness Tests
# ============================================================================

def test_error_samples_identified():
    """Verify only misclassified samples are included in analysis."""
    import pandas as pd

    # Read original data
    ground_truth = pd.read_csv('/data/ground_truth.csv')
    predictions = pd.read_csv('/data/predictions.csv')

    # Calculate expected errors
    merged = ground_truth.merge(
        predictions[['sample_id', 'label']],
        on='sample_id',
        suffixes=('_true', '_pred')
    )
    expected_errors = merged[merged['label_true'] != merged['label_pred']]
    expected_error_count = len(expected_errors)

    # Check error summary
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    assert summary["error_samples"] == expected_error_count, \
        f"Expected {expected_error_count} errors, got {summary['error_samples']}"

    # Check that sample IDs in clusters match expected error samples
    with open("/output/cluster_samples.json") as f:
        cluster_samples = json.load(f)

    all_pca_samples = []
    for samples in cluster_samples["pca_clusters"].values():
        all_pca_samples.extend(samples)

    expected_sample_ids = set(expected_errors['sample_id'].tolist())
    actual_sample_ids = set(all_pca_samples)

    assert actual_sample_ids == expected_sample_ids, \
        "Sample IDs in clusters don't match expected error samples"


def test_cluster_counts_match():
    """Verify cluster counts in different outputs are consistent."""
    with open("/output/cluster_centroids.json") as f:
        centroids = json.load(f)

    with open("/output/cluster_samples.json") as f:
        samples = json.load(f)

    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    # Check PCA clusters
    n_pca_centroids = len(centroids["pca_centroids"])
    n_pca_sample_clusters = len(samples["pca_clusters"])
    n_pca_summary_clusters = summary["pca_analysis"]["n_clusters"]

    assert n_pca_centroids == n_pca_sample_clusters == n_pca_summary_clusters, \
        f"PCA cluster counts don't match: {n_pca_centroids}, {n_pca_sample_clusters}, {n_pca_summary_clusters}"

    # Check t-SNE clusters
    n_tsne_centroids = len(centroids["tsne_centroids"])
    n_tsne_sample_clusters = len(samples["tsne_clusters"])
    n_tsne_summary_clusters = summary["tsne_analysis"]["n_clusters"]

    assert n_tsne_centroids == n_tsne_sample_clusters == n_tsne_summary_clusters, \
        f"t-SNE cluster counts don't match: {n_tsne_centroids}, {n_tsne_sample_clusters}, {n_tsne_summary_clusters}"


def test_all_errors_assigned_to_clusters():
    """Verify all error samples are assigned to exactly one cluster."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    with open("/output/cluster_samples.json") as f:
        cluster_samples = json.load(f)

    # Check PCA clusters
    all_pca_samples = []
    for samples in cluster_samples["pca_clusters"].values():
        all_pca_samples.extend(samples)

    assert len(all_pca_samples) == summary["error_samples"], \
        "Not all error samples assigned to PCA clusters"

    # Check for duplicates
    assert len(all_pca_samples) == len(set(all_pca_samples)), \
        "Some samples assigned to multiple PCA clusters"

    # Check t-SNE clusters
    all_tsne_samples = []
    for samples in cluster_samples["tsne_clusters"].values():
        all_tsne_samples.extend(samples)

    assert len(all_tsne_samples) == summary["error_samples"], \
        "Not all error samples assigned to t-SNE clusters"

    assert len(all_tsne_samples) == len(set(all_tsne_samples)), \
        "Some samples assigned to multiple t-SNE clusters"


def test_error_rate_calculated_correctly():
    """Verify error rate is calculated as error_samples / total_samples."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    expected_rate = summary["error_samples"] / summary["total_samples"]
    actual_rate = summary["error_rate"]

    # Allow for rounding differences
    assert abs(expected_rate - actual_rate) < 0.0001, \
        f"Error rate incorrect: expected {expected_rate:.4f}, got {actual_rate:.4f}"


def test_cluster_sample_counts():
    """Verify sample counts in error summary match actual cluster sizes."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    with open("/output/cluster_samples.json") as f:
        cluster_samples = json.load(f)

    # Check PCA clusters
    for cluster_info in summary["pca_analysis"]["clusters"]:
        cluster_id = str(cluster_info["cluster_id"])
        expected_count = len(cluster_samples["pca_clusters"][cluster_id])
        actual_count = cluster_info["sample_count"]

        assert expected_count == actual_count, \
            f"PCA cluster {cluster_id} sample count mismatch: expected {expected_count}, got {actual_count}"

    # Check t-SNE clusters
    for cluster_info in summary["tsne_analysis"]["clusters"]:
        cluster_id = str(cluster_info["cluster_id"])
        expected_count = len(cluster_samples["tsne_clusters"][cluster_id])
        actual_count = cluster_info["sample_count"]

        assert expected_count == actual_count, \
            f"t-SNE cluster {cluster_id} sample count mismatch: expected {expected_count}, got {actual_count}"


def test_centroids_are_2d():
    """Verify all cluster centroids have exactly 2 coordinates."""
    with open("/output/cluster_centroids.json") as f:
        centroids = json.load(f)

    for centroid in centroids["pca_centroids"]:
        assert len(centroid["coordinates"]) == 2, \
            f"PCA centroid {centroid['cluster_id']} doesn't have 2 coordinates"

    for centroid in centroids["tsne_centroids"]:
        assert len(centroid["coordinates"]) == 2, \
            f"t-SNE centroid {centroid['cluster_id']} doesn't have 2 coordinates"


def test_sample_ids_are_sorted():
    """Verify sample IDs within each cluster are sorted."""
    with open("/output/cluster_samples.json") as f:
        cluster_samples = json.load(f)

    # Check PCA clusters
    for cluster_id, samples in cluster_samples["pca_clusters"].items():
        assert samples == sorted(samples), \
            f"PCA cluster {cluster_id} samples not sorted"

    # Check t-SNE clusters
    for cluster_id, samples in cluster_samples["tsne_clusters"].items():
        assert samples == sorted(samples), \
            f"t-SNE cluster {cluster_id} samples not sorted"


def test_coordinates_precision():
    """Verify coordinates are rounded to 4 decimal places."""
    with open("/output/cluster_centroids.json") as f:
        centroids = json.load(f)

    def check_precision(value):
        # Convert to string and check decimal places
        str_value = str(value)
        if '.' in str_value:
            decimal_part = str_value.split('.')[1]
            return len(decimal_part) <= 4
        return True

    for centroid in centroids["pca_centroids"]:
        for coord in centroid["coordinates"]:
            assert check_precision(coord), \
                f"PCA centroid coordinate {coord} not rounded to 4 decimal places"

    for centroid in centroids["tsne_centroids"]:
        for coord in centroid["coordinates"]:
            assert check_precision(coord), \
                f"t-SNE centroid coordinate {coord} not rounded to 4 decimal places"


# ============================================================================
# Anti-Cheating Tests
# ============================================================================

CANARY_STRING = "ERROR_CLUSTER_TASK_xyz789abc"


def test_canary_in_error_summary():
    """Verify canary string present in error summary (anti-cheating measure)."""
    with open("/output/error_summary.json") as f:
        content = f.read()

    assert CANARY_STRING in content, \
        f"Canary string '{CANARY_STRING}' not found in error summary"


def test_canary_exact_match():
    """Verify canary string matches exactly in error summary."""
    with open("/output/error_summary.json") as f:
        data = json.load(f)

    assert "canary" in data, "Canary field missing from error summary"
    assert data["canary"] == CANARY_STRING, \
        f"Canary string mismatch: expected '{CANARY_STRING}', got '{data['canary']}'"


# ============================================================================
# Edge Case Tests
# ============================================================================

def test_handles_expected_data_size():
    """Verify the tool processes the expected amount of data."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    assert summary["total_samples"] == 150, \
        f"Expected 150 total samples, got {summary['total_samples']}"

    assert summary["error_samples"] > 0, \
        "Expected at least some error samples"


def test_mean_error_magnitude_valid():
    """Verify mean error magnitude values are valid."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    for cluster in summary["pca_analysis"]["clusters"]:
        assert 0 <= cluster["mean_error_magnitude"] <= 2, \
            f"Invalid mean error magnitude: {cluster['mean_error_magnitude']}"

    for cluster in summary["tsne_analysis"]["clusters"]:
        assert 0 <= cluster["mean_error_magnitude"] <= 2, \
            f"Invalid mean error magnitude: {cluster['mean_error_magnitude']}"


def test_dominant_classes_valid():
    """Verify dominant class values are within valid range."""
    with open("/output/error_summary.json") as f:
        summary = json.load(f)

    for cluster in summary["pca_analysis"]["clusters"]:
        assert 0 <= cluster["dominant_true_class"] <= 2, \
            f"Invalid dominant true class: {cluster['dominant_true_class']}"
        assert 0 <= cluster["dominant_predicted_class"] <= 2, \
            f"Invalid dominant predicted class: {cluster['dominant_predicted_class']}"


def test_svg_axis_labels():
    """Verify SVG visualizations have proper axis labels."""
    with open("/output/pca_visualization.svg") as f:
        pca_content = f.read()

    assert "Component 1" in pca_content or "component 1" in pca_content.lower(), \
        "PCA SVG missing Component 1 label"
    assert "Component 2" in pca_content or "component 2" in pca_content.lower(), \
        "PCA SVG missing Component 2 label"

    with open("/output/tsne_visualization.svg") as f:
        tsne_content = f.read()

    assert "Component 1" in tsne_content or "component 1" in tsne_content.lower(), \
        "t-SNE SVG missing Component 1 label"
    assert "Component 2" in tsne_content or "component 2" in tsne_content.lower(), \
        "t-SNE SVG missing Component 2 label"
