#!/bin/bash

# Stop if any command fails
set -e

echo "======================================"
echo "Building IFT6758 Docker containers"
echo "======================================"

# Build both Streamlit and Flask serving images
docker compose build

echo "======================================"
echo "Docker images built successfully!"
echo "======================================"
