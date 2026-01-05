FROM python:3.11-slim

# Install system dependencies
RUN apt-get update && \
    apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies with pinned versions
RUN pip install --no-cache-dir \
    numpy==1.26.4 \
    pandas==2.1.0 \
    scikit-learn==1.3.2 \
    matplotlib==3.8.2 \
    plotly==5.18.0 \
    scipy==1.11.4 \
    kaleido==0.2.1

# Create necessary directories
RUN mkdir -p /data /output /app

# Copy sample data files
COPY ground_truth.csv /data/ground_truth.csv
COPY predictions.csv /data/predictions.csv

# Set working directory
WORKDIR /app

# Set Python path
ENV PYTHONPATH=/app

# Default command
CMD ["/bin/bash"]
