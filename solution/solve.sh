#!/bin/bash
set -euo pipefail
# CANARY_STRING_PLACEHOLDER

cd /app

# Create the complete error clustering analysis tool
python3 << 'EOF'
import pandas as pd
import numpy as np
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
import plotly.graph_objects as go
import matplotlib.pyplot as plt
import json
import os

# Set seeds for reproducibility
np.random.seed(42)

# Ensure output directory exists
os.makedirs('/output', exist_ok=True)

# Step 1: Read input CSVs
print("Reading input files...")
ground_truth = pd.read_csv('/data/ground_truth.csv')
predictions = pd.read_csv('/data/predictions.csv')

# Step 2: Identify errors
print("Identifying misclassified samples...")
merged = ground_truth.merge(
    predictions[['sample_id', 'label']],
    on='sample_id',
    suffixes=('_true', '_pred')
)
errors = merged[merged['label_true'] != merged['label_pred']].copy()

n_errors = len(errors)
print(f"Found {n_errors} misclassified samples out of {len(ground_truth)}")

# Handle case with no errors
if n_errors == 0:
    print("No errors found. Creating minimal outputs...")
    # Create empty visualizations
    fig = go.Figure()
    fig.update_layout(title="No Errors Found")
    fig.write_html('/output/pca_visualization.html')
    fig.write_html('/output/tsne_visualization.html')

    plt.figure()
    plt.title("No Errors Found")
    plt.savefig('/output/pca_visualization.svg')
    plt.savefig('/output/tsne_visualization.svg')
    plt.close()

    # Create minimal JSON outputs
    with open('/output/cluster_centroids.json', 'w') as f:
        json.dump({"pca_centroids": [], "tsne_centroids": []}, f)

    with open('/output/cluster_samples.json', 'w') as f:
        json.dump({"pca_clusters": {}, "tsne_clusters": {}}, f)

    with open('/output/error_summary.json', 'w') as f:
        json.dump({
            "total_samples": len(ground_truth),
            "error_samples": 0,
            "error_rate": 0.0,
            "pca_analysis": {"n_clusters": 0, "clusters": []},
            "tsne_analysis": {"n_clusters": 0, "clusters": []},
            "canary": "ERROR_CLUSTER_TASK_xyz789abc"
        }, f, indent=2)

    print("Task completed (no errors case)")
    exit(0)

# Extract features for error samples
feature_cols = [f'feature_{i}' for i in range(10)]
X_errors = errors[feature_cols].values

# Calculate error magnitude
errors['error_magnitude'] = np.abs(errors['label_pred'] - errors['label_true'])

# Determine number of clusters
n_clusters = min(3, n_errors)
print(f"Using {n_clusters} clusters")

# Step 3: Apply PCA
print("Applying PCA...")
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_errors)
errors['pca_x'] = X_pca[:, 0]
errors['pca_y'] = X_pca[:, 1]

# Step 4: Apply t-SNE
print("Applying t-SNE...")
perplexity = min(30, max(5, n_errors - 1))
tsne = TSNE(n_components=2, perplexity=perplexity, random_state=42)
X_tsne = tsne.fit_transform(X_errors)
errors['tsne_x'] = X_tsne[:, 0]
errors['tsne_y'] = X_tsne[:, 1]

# Step 5: Cluster PCA embeddings
print("Clustering PCA embeddings...")
kmeans_pca = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
errors['pca_cluster'] = kmeans_pca.fit_predict(X_pca)

# Step 6: Cluster t-SNE embeddings
print("Clustering t-SNE embeddings...")
kmeans_tsne = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
errors['tsne_cluster'] = kmeans_tsne.fit_predict(X_tsne)

# Step 7: Generate interactive HTML visualizations
print("Generating interactive HTML visualizations...")

# PCA HTML
fig_pca = go.Figure()
fig_pca.add_trace(go.Scatter(
    x=errors['pca_x'],
    y=errors['pca_y'],
    mode='markers',
    marker=dict(
        size=8,
        color=errors['error_magnitude'],
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title="Error Magnitude")
    ),
    text=[f"Sample ID: {sid}<br>True Label: {tl}<br>Predicted Label: {pl}<br>Cluster: {cl}"
          for sid, tl, pl, cl in zip(errors['sample_id'], errors['label_true'],
                                       errors['label_pred'], errors['pca_cluster'])],
    hovertemplate='%{text}<extra></extra>'
))
fig_pca.update_layout(
    title='PCA Error Clustering',
    xaxis_title='Component 1',
    yaxis_title='Component 2',
    hovermode='closest'
)
fig_pca.write_html('/output/pca_visualization.html')

# t-SNE HTML
fig_tsne = go.Figure()
fig_tsne.add_trace(go.Scatter(
    x=errors['tsne_x'],
    y=errors['tsne_y'],
    mode='markers',
    marker=dict(
        size=8,
        color=errors['error_magnitude'],
        colorscale='Viridis',
        showscale=True,
        colorbar=dict(title="Error Magnitude")
    ),
    text=[f"Sample ID: {sid}<br>True Label: {tl}<br>Predicted Label: {pl}<br>Cluster: {cl}"
          for sid, tl, pl, cl in zip(errors['sample_id'], errors['label_true'],
                                       errors['label_pred'], errors['tsne_cluster'])],
    hovertemplate='%{text}<extra></extra>'
))
fig_tsne.update_layout(
    title='t-SNE Error Clustering',
    xaxis_title='Component 1',
    yaxis_title='Component 2',
    hovermode='closest'
)
fig_tsne.write_html('/output/tsne_visualization.html')

# Step 8: Generate static SVG visualizations
print("Generating static SVG visualizations...")

# PCA SVG
plt.figure(figsize=(10, 8))
for cluster_id in range(n_clusters):
    cluster_data = errors[errors['pca_cluster'] == cluster_id]
    plt.scatter(cluster_data['pca_x'], cluster_data['pca_y'],
                label=f'Cluster {cluster_id}', s=50, alpha=0.7)
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.title('PCA Error Clustering')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('/output/pca_visualization.svg', format='svg', bbox_inches='tight')
plt.close()

# t-SNE SVG
plt.figure(figsize=(10, 8))
for cluster_id in range(n_clusters):
    cluster_data = errors[errors['tsne_cluster'] == cluster_id]
    plt.scatter(cluster_data['tsne_x'], cluster_data['tsne_y'],
                label=f'Cluster {cluster_id}', s=50, alpha=0.7)
plt.xlabel('Component 1')
plt.ylabel('Component 2')
plt.title('t-SNE Error Clustering')
plt.legend()
plt.grid(True, alpha=0.3)
plt.savefig('/output/tsne_visualization.svg', format='svg', bbox_inches='tight')
plt.close()

# Step 9: Generate cluster centroids JSON
print("Generating cluster centroids...")
pca_centroids = []
for cluster_id in range(n_clusters):
    centroid = kmeans_pca.cluster_centers_[cluster_id]
    pca_centroids.append({
        "cluster_id": int(cluster_id),
        "coordinates": [round(float(centroid[0]), 4), round(float(centroid[1]), 4)]
    })

tsne_centroids = []
for cluster_id in range(n_clusters):
    centroid = kmeans_tsne.cluster_centers_[cluster_id]
    tsne_centroids.append({
        "cluster_id": int(cluster_id),
        "coordinates": [round(float(centroid[0]), 4), round(float(centroid[1]), 4)]
    })

centroids_data = {
    "pca_centroids": pca_centroids,
    "tsne_centroids": tsne_centroids
}

with open('/output/cluster_centroids.json', 'w') as f:
    json.dump(centroids_data, f, indent=2)

# Step 10: Generate cluster samples JSON
print("Generating cluster samples...")
pca_clusters = {}
for cluster_id in range(n_clusters):
    cluster_samples = errors[errors['pca_cluster'] == cluster_id]['sample_id'].tolist()
    pca_clusters[str(cluster_id)] = sorted([int(s) for s in cluster_samples])

tsne_clusters = {}
for cluster_id in range(n_clusters):
    cluster_samples = errors[errors['tsne_cluster'] == cluster_id]['sample_id'].tolist()
    tsne_clusters[str(cluster_id)] = sorted([int(s) for s in cluster_samples])

samples_data = {
    "pca_clusters": pca_clusters,
    "tsne_clusters": tsne_clusters
}

with open('/output/cluster_samples.json', 'w') as f:
    json.dump(samples_data, f, indent=2)

# Step 11: Generate error summary JSON
print("Generating error summary...")
pca_clusters_info = []
for cluster_id in range(n_clusters):
    cluster_data = errors[errors['pca_cluster'] == cluster_id]
    pca_clusters_info.append({
        "cluster_id": int(cluster_id),
        "sample_count": int(len(cluster_data)),
        "mean_error_magnitude": round(float(cluster_data['error_magnitude'].mean()), 4),
        "dominant_true_class": int(cluster_data['label_true'].mode()[0]),
        "dominant_predicted_class": int(cluster_data['label_pred'].mode()[0])
    })

tsne_clusters_info = []
for cluster_id in range(n_clusters):
    cluster_data = errors[errors['tsne_cluster'] == cluster_id]
    tsne_clusters_info.append({
        "cluster_id": int(cluster_id),
        "sample_count": int(len(cluster_data)),
        "mean_error_magnitude": round(float(cluster_data['error_magnitude'].mean()), 4),
        "dominant_true_class": int(cluster_data['label_true'].mode()[0]),
        "dominant_predicted_class": int(cluster_data['label_pred'].mode()[0])
    })

summary_data = {
    "total_samples": int(len(ground_truth)),
    "error_samples": int(n_errors),
    "error_rate": round(float(n_errors / len(ground_truth)), 4),
    "pca_analysis": {
        "n_clusters": int(n_clusters),
        "clusters": pca_clusters_info
    },
    "tsne_analysis": {
        "n_clusters": int(n_clusters),
        "clusters": tsne_clusters_info
    },
    "canary": "ERROR_CLUSTER_TASK_xyz789abc"
}

with open('/output/error_summary.json', 'w') as f:
    json.dump(summary_data, f, indent=2)

print("All outputs generated successfully!")
EOF

# Verify all output files exist
echo "Verifying output files..."
test -f /output/pca_visualization.html
test -f /output/tsne_visualization.html
test -f /output/pca_visualization.svg
test -f /output/tsne_visualization.svg
test -f /output/cluster_centroids.json
test -f /output/cluster_samples.json
test -f /output/error_summary.json

echo "Task completed successfully!"
