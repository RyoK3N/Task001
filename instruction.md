# Implement Python CLI for PCA and t-SNE Error Clustering with Interactive HTML, SVG, and JSON Outputs

You need to build a Python-based analysis tool that identifies misclassified samples from a machine learning model, reduces their dimensionality using PCA and t-SNE, clusters the errors, and visualizes the results in multiple formats.

## Task Overview

Given ground-truth labels and model predictions, your tool should:
1. Identify samples where predictions don't match ground truth
2. Apply PCA to reduce error samples to 2D space
3. Apply t-SNE to reduce error samples to 2D space (separately)
4. Cluster the error samples in both reduced spaces
5. Generate interactive HTML visualizations with plotly
6. Generate static SVG visualizations with matplotlib
7. Output JSON files containing cluster centroids, sample indices, and error pattern summaries

## Input Files

Your tool must read from these absolute paths:
- **Ground truth**: `/data/ground_truth.csv`
- **Predictions**: `/data/predictions.csv`

Both CSV files have the same structure:
- Column `sample_id`: Integer identifier for each sample (0, 1, 2, ...)
- Columns `feature_0` through `feature_9`: Float values representing 10 features
- Column `label`: Integer class label (0, 1, or 2)

The predictions file contains model predictions that may or may not match the ground truth labels.

## Requirements

### 1. Error Identification
- Compare the `label` column in both files by matching on `sample_id`
- A sample is considered an error if `predictions.label != ground_truth.label`
- Extract only the error samples and their features for further analysis
- If no errors exist, create empty visualizations and minimal JSON outputs

### 2. Dimensionality Reduction

**PCA Requirements:**
- Apply PCA to reduce the 10 features to exactly 2 components
- Use all error samples for fitting
- Set `random_state=42` for reproducibility
- Store the 2D coordinates for visualization

**t-SNE Requirements:**
- Apply t-SNE to reduce the 10 features to exactly 2 components
- Use parameters: `n_components=2`, `perplexity=30`, `random_state=42`
- If fewer than 30 error samples exist, reduce perplexity to `min(30, n_errors - 1)`
- Store the 2D coordinates for visualization

### 3. Clustering

Apply K-Means clustering separately to both PCA and t-SNE embeddings:
- Use `n_clusters=3` (or fewer if less than 3 error samples exist)
- Set `random_state=42` for reproducibility
- Compute cluster centroids in the 2D space
- Track which samples belong to each cluster

### 4. Output Files

Generate these exact files at the specified absolute paths:

**Visualizations:**
- `/output/pca_visualization.html` - Interactive plotly scatter plot of PCA embedding
- `/output/tsne_visualization.html` - Interactive plotly scatter plot of t-SNE embedding
- `/output/pca_visualization.svg` - Static matplotlib scatter plot of PCA embedding
- `/output/tsne_visualization.svg` - Static matplotlib scatter plot of t-SNE embedding

**Data Files:**
- `/output/cluster_centroids.json` - Centroid coordinates for each cluster
- `/output/cluster_samples.json` - Sample indices assigned to each cluster
- `/output/error_summary.json` - Summary statistics and error patterns

## Output Format Specifications

### HTML Visualizations (Plotly)

Each HTML file must contain:
- A 2D scatter plot with points colored by error magnitude
- Error magnitude = absolute difference between predicted and true label
- Interactive features: zoom, pan, hover tooltips
- Hover tooltip should show: sample_id, true_label, predicted_label, cluster_id
- Title indicating "PCA Error Clustering" or "t-SNE Error Clustering"
- Axis labels: "Component 1" and "Component 2"

### SVG Visualizations (Matplotlib)

Each SVG file must contain:
- A 2D scatter plot with points colored by cluster assignment
- Use a distinct color for each cluster
- Include a legend showing cluster IDs
- Title indicating "PCA Error Clustering" or "t-SNE Error Clustering"
- Axis labels: "Component 1" and "Component 2"
- Figure size: 10x8 inches

### cluster_centroids.json

```json
{
  "pca_centroids": [
    {"cluster_id": 0, "coordinates": [x0, y0]},
    {"cluster_id": 1, "coordinates": [x1, y1]},
    {"cluster_id": 2, "coordinates": [x2, y2]}
  ],
  "tsne_centroids": [
    {"cluster_id": 0, "coordinates": [x0, y0]},
    {"cluster_id": 1, "coordinates": [x1, y1]},
    {"cluster_id": 2, "coordinates": [x2, y2]}
  ]
}
```

Coordinates should be rounded to 4 decimal places.

### cluster_samples.json

```json
{
  "pca_clusters": {
    "0": [sample_id1, sample_id2, ...],
    "1": [sample_id3, sample_id4, ...],
    "2": [sample_id5, sample_id6, ...]
  },
  "tsne_clusters": {
    "0": [sample_id1, sample_id2, ...],
    "1": [sample_id3, sample_id4, ...],
    "2": [sample_id5, sample_id6, ...]
  }
}
```

Sample IDs should be sorted within each cluster list.

### error_summary.json

```json
{
  "total_samples": 150,
  "error_samples": 30,
  "error_rate": 0.2,
  "pca_analysis": {
    "n_clusters": 3,
    "clusters": [
      {
        "cluster_id": 0,
        "sample_count": 10,
        "mean_error_magnitude": 0.85,
        "dominant_true_class": 1,
        "dominant_predicted_class": 2
      }
    ]
  },
  "tsne_analysis": {
    "n_clusters": 3,
    "clusters": [
      {
        "cluster_id": 0,
        "sample_count": 12,
        "mean_error_magnitude": 0.75,
        "dominant_true_class": 0,
        "dominant_predicted_class": 1
      }
    ]
  },
  "canary": "ERROR_CLUSTER_TASK_xyz789abc"
}
```

Requirements:
- `error_rate` rounded to 4 decimal places
- `mean_error_magnitude` rounded to 4 decimal places
- `dominant_true_class` and `dominant_predicted_class` are the most common classes in that cluster
- Must include the exact canary string: `"ERROR_CLUSTER_TASK_xyz789abc"`

## Constraints

- Use Python 3.11
- Required libraries: pandas, numpy, scikit-learn, matplotlib, plotly
- All random operations must use `random_state=42` for reproducibility
- All file paths must be absolute (no relative paths)
- Handle edge cases gracefully:
  - If all predictions are correct (no errors), generate empty plots and minimal JSON
  - If only 1-2 errors exist, adjust n_clusters accordingly
  - If t-SNE perplexity exceeds sample count, reduce it appropriately
- Do not modify the input CSV files
- Ensure all output directories exist before writing files

## Implementation Approach

You can implement this as:
1. A single Python script that performs all steps
2. Multiple Python scripts orchestrated by a bash script
3. A Python module with a CLI interface

The choice is yours, but all outputs must be generated and placed at the exact paths specified above.
