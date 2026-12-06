#!/usr/bin/env bash
# Create the local kind cluster from k8s/kind-cluster.yaml, with this checkout's
# model directory mounted into the worker nodes.
#
#   scripts/kind-up.sh                    cluster "inference", host port 18080
#   CLUSTER_NAME=x HOST_PORT=28080 scripts/kind-up.sh   a second cluster
#
# The model must already be in ml/models (README, quick start step 1).
set -euo pipefail

cd "$(dirname "$0")/.."
CLUSTER_NAME=${CLUSTER_NAME:-inference}
HOST_PORT=${HOST_PORT:-18080}
MODEL_DIR=$(pwd -P)/ml/models

ls "$MODEL_DIR"/*.gguf >/dev/null 2>&1 || {
  echo "no .gguf model in $MODEL_DIR: download it first (README, quick start step 1)" >&2
  exit 2
}
[[ $HOST_PORT =~ ^[0-9]+$ ]] || { echo "HOST_PORT must be a number" >&2; exit 2; }

config=$(mktemp)
trap 'rm -f "$config"' EXIT
sed -e "s|MODEL_DIR|$MODEL_DIR|" -e "s|HOST_PORT|$HOST_PORT|" k8s/kind-cluster.yaml > "$config"
kind create cluster --name "$CLUSTER_NAME" --config "$config"
