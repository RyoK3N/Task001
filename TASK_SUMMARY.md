# Harbor Task: PCA and t-SNE Error Clustering Analysis

## Task Overview

This is a complete Harbor 2.0 task submission for implementing a Python CLI tool that performs error analysis using dimensionality reduction and clustering techniques.

**Difficulty**: Hard (< 80% pass rate target)
**Category**: Machine Learning
**Estimated Completion Time**: 15 minutes (agent timeout)

## What This Task Tests

This task evaluates an AI agent's ability to:

1. **Read and process CSV data** - Load ground truth and predictions from absolute paths
2. **Identify classification errors** - Compare predictions with ground truth
3. **Apply dimensionality reduction** - Use both PCA and t-SNE with proper parameters
4. **Perform clustering** - Apply K-Means to identify error patterns
5. **Generate interactive visualizations** - Create HTML plots with plotly
6. **Generate static visualizations** - Create SVG plots with matplotlib
7. **Output structured data** - Generate JSON files with specific schemas
8. **Handle edge cases** - Deal with no errors, few samples, etc.
9. **Follow specifications exactly** - Use absolute paths, include canary strings, match formats

## File Structure

```
error_clustering_analysis/
├── instruction.md              # Task instructions for the agent
├── task.toml                   # Harbor configuration
├── TASK_SUMMARY.md             # This file (not required by Harbor)
├── environment/
│   ├── Dockerfile              # Environment setup with pinned dependencies
│   ├── ground_truth.csv        # Sample data: 150 samples, 10 features, 3 classes
│   └── predictions.csv         # Predictions with ~25% errors
├── solution/
│   └── solve.sh                # Reference solution script
└── tests/
    ├── test.sh                 # Test runner with CTRF output
    └── test_outputs.py         # Comprehensive pytest tests (30+ tests)
```

## Key Features

### Multi-Step Complexity
- Requires chaining 11+ distinct operations
- Involves data processing, ML algorithms, and multiple output formats
- Demands careful parameter management (random seeds, perplexity, n_clusters)

### Comprehensive Testing
The task includes 30+ tests covering:
- **File Existence** (7 tests) - Verify all outputs created
- **Format Validation** (8 tests) - Check JSON schemas and file formats
- **Content Validation** (7 tests) - Verify visualizations have required elements
- **Correctness** (10 tests) - Validate logic and calculations
- **Anti-Cheating** (2 tests) - Canary string verification
- **Edge Cases** (5 tests) - Data size, valid ranges, labels

### Anti-Cheating Measures
- Canary string required in JSON output: `ERROR_CLUSTER_TASK_xyz789abc`
- Tests validate actual data processing, not just file creation
- Dynamic validation based on input data
- Tests check for correct error identification logic

### Difficulty Factors

What makes this task hard:
1. **Multiple technology integration** - pandas, scikit-learn, plotly, matplotlib
2. **Parameter tuning** - Must adjust perplexity based on sample size
3. **Schema compliance** - Exact JSON format required
4. **Dual embeddings** - Must perform analysis twice (PCA and t-SNE)
5. **Statistical calculations** - Mean error magnitude, dominant classes
6. **Edge case handling** - No errors, few samples, clustering constraints
7. **Output diversity** - 7 different output files in 4 formats

## Input Data

### ground_truth.csv
- 150 samples
- 10 numerical features (feature_0 through feature_9)
- 3 classes (0, 1, 2)
- Each class has distinct feature distributions

### predictions.csv
- Same structure as ground_truth.csv
- ~37 errors introduced (24.7% error rate)
- Errors are random misclassifications

## Expected Outputs

1. **pca_visualization.html** - Interactive plotly scatter plot of PCA embedding
2. **tsne_visualization.html** - Interactive plotly scatter plot of t-SNE embedding
3. **pca_visualization.svg** - Static matplotlib scatter plot of PCA embedding
4. **tsne_visualization.svg** - Static matplotlib scatter plot of t-SNE embedding
5. **cluster_centroids.json** - Centroid coordinates for all clusters
6. **cluster_samples.json** - Sample IDs assigned to each cluster
7. **error_summary.json** - Complete analysis with statistics and canary string

## Running the Task

### Build the environment:
```bash
cd error_clustering_analysis
docker build -t error-clustering-task -f environment/Dockerfile environment/
```

### Run the solution:
```bash
docker run --rm -v $(pwd)/solution:/app error-clustering-task bash /app/solve.sh
```

### Run the tests:
```bash
docker run --rm \
  -v $(pwd)/tests:/tests \
  -v $(pwd)/output:/output \
  error-clustering-task \
  bash /tests/test.sh
```

## CI Checks

This task is designed to pass all Harbor 2.0 CI checks:

✅ **pinned_dependencies** - All Python packages have pinned versions
✅ **typos** - No spelling errors in documentation
✅ **tests_or_solution_in_image** - Solution/tests not copied to image
✅ **check_canary** - Canary string present in solution
✅ **check_dockerfile_references** - Proper Dockerfile structure
✅ **check_test_sh** - test.sh produces reward.txt
✅ **check_task_absolute_path** - All paths are absolute
✅ **ruff** - Python code follows style guidelines
✅ **validate_task_fields** - task.toml has all required fields
✅ **behavior_in_tests** - All behaviors tested
✅ **behavior_in_task_description** - All tests documented
✅ **informative_test_docstrings** - Every test has a docstring

## Dependencies

All dependencies are pinned in the Dockerfile:
- numpy==1.26.4
- pandas==2.1.0
- scikit-learn==1.3.2
- matplotlib==3.8.2
- plotly==5.18.0
- scipy==1.11.4
- kaleido==0.2.1

## Design Decisions

### Why Hard Difficulty?
- Requires understanding of ML algorithms (PCA, t-SNE, K-Means)
- Multiple output formats demand different library APIs
- Schema compliance is strict
- Edge case handling is non-trivial
- Estimated <80% pass rate for advanced models

### Why These Technologies?
- **pandas**: Industry standard for CSV processing
- **scikit-learn**: Standard ML library with PCA, t-SNE, K-Means
- **plotly**: Creates interactive HTML visualizations
- **matplotlib**: Creates static SVG visualizations
- **JSON**: Universal format for structured data

### Why Both PCA and t-SNE?
- Tests understanding of different dimensionality reduction techniques
- PCA is linear, t-SNE is non-linear
- Requires managing two separate pipelines
- Adds complexity to testing and validation

## Success Criteria

An agent successfully completes this task when:
1. All 7 output files are created at correct absolute paths
2. All JSON files have correct schemas and data
3. All visualizations are properly formatted
4. All error samples are correctly identified
5. Clustering is applied correctly to both embeddings
6. Canary string is included
7. All 30+ tests pass

## Maintenance Notes

To update this task:
- Modify `environment/ground_truth.csv` or `predictions.csv` to change difficulty
- Adjust n_clusters in instruction.md to change complexity
- Add more test cases in test_outputs.py
- Update dependency versions in Dockerfile (maintain compatibility)

## Credits

**Task Author**: Anonymous
**Harbor Version**: 0.1.25
**Task Version**: 1.0
**Category**: Machine Learning
**Tags**: python, pca, tsne, clustering, visualization, error-analysis
