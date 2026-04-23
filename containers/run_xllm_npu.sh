#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

IMAGE="${IMAGE:-quay.io/jd_xllm/xllm-ai:xllm-0.8.0-release-hb-rc2-arm}"
CONTAINER_NAME="${CONTAINER_NAME:-xllm-npu}"
MODEL_DIR="${MODEL_DIR:-/home/models}"
WORKSPACE_DIR_IN_CONTAINER="${WORKSPACE_DIR_IN_CONTAINER:-/workspace/AD-pap786-SC26}"
START_COMMAND="${START_COMMAND:-sleep infinity}"

docker pull "${IMAGE}"
docker rm -f "${CONTAINER_NAME}" >/dev/null 2>&1 || true

docker_args=(
  -d
  --name "${CONTAINER_NAME}"
  --hostname "${CONTAINER_NAME}"
  --network host
  --ipc host
  --privileged
  -v "${REPO_ROOT}:${WORKSPACE_DIR_IN_CONTAINER}"
)

add_mount_if_exists() {
  local host_path="$1"
  local container_path="${2:-$1}"
  if [[ -e "${host_path}" ]]; then
    docker_args+=(-v "${host_path}:${container_path}")
  fi
}

add_mount_if_exists "/dev" "/dev"
add_mount_if_exists "${MODEL_DIR}" "/models"
add_mount_if_exists "/usr/local/dcmi" "/usr/local/dcmi"
add_mount_if_exists "/usr/local/bin/npu-smi" "/usr/local/bin/npu-smi"
add_mount_if_exists "/usr/local/Ascend/driver" "/usr/local/Ascend/driver"
add_mount_if_exists "/usr/local/sbin" "/usr/local/sbin"
add_mount_if_exists "/etc/ascend_install.info" "/etc/ascend_install.info"

docker run "${docker_args[@]}" "${IMAGE}" bash -lc "${START_COMMAND}"

echo "Container ${CONTAINER_NAME} is running."
echo "Enter it with:"
echo "  docker exec -it ${CONTAINER_NAME} bash"
