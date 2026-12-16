#!/bin/bash

# Stop if any command fails
set -e

echo "======================================"
echo "Starting IFT6758 Docker containers"
echo "======================================"

# Start both containers
docker compose up

