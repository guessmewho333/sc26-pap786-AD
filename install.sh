#!/usr/bin/env bash
set -euo pipefail

mkdir -p /home/models
for model in Qwen3-0.6B Qwen3-1.7B Qwen3-4B; do
  huggingface-cli download "Qwen/$model" --local-dir "/home/models/$model"
done

docker pull quay.io/ascend/vllm-ascend:v0.18.0rc1
docker pull quay.io/jd_xllm/xllm-ai:xllm-0.8.0-release-hb-rc2-arm
docker pull vllm/vllm-openai:v0.18.0-cu130
docker pull quay.io/jd_xllm/xllm-ai:xllm-0.8.0-release-cuda-x86

