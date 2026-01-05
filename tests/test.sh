#!/bin/bash
set -euo pipefail

cd /tests

# Create logs directory if it doesn't exist
mkdir -p /logs/verifier

# Set up virtual environment using uv
uv venv
source .venv/bin/activate

# Install test dependencies
uv pip install pytest pytest-json-ctrf

# Run tests with CTRF output
uvx \
  -p 3.13 \
  -w pytest==8.4.1 \
  -w pytest-json-ctrf==0.3.5 \
  pytest --ctrf /logs/verifier/ctrf.json /tests/test_outputs.py -rA

# Capture exit code
TEST_EXIT_CODE=$?

# Produce reward file (REQUIRED)
if [ $TEST_EXIT_CODE -eq 0 ]; then
  echo 1 > /logs/verifier/reward.txt
  echo "All tests passed!"
else
  echo 0 > /logs/verifier/reward.txt
  echo "Tests failed!"
fi

exit $TEST_EXIT_CODE
