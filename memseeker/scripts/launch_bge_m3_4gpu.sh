#!/usr/bin/env bash
set -euo pipefail

# Ports are sequential from BGE_M3_BASE_PORT (18080, 18081, ...), independent of
# GPU index, so two replicas can share one card without colliding:
#   BGE_M3_GPUS="1 1"  ->  CUDA 1 @ 18080 and CUDA 1 @ 18081
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
ENV_PREFIX="${ENV_PREFIX:-${REPO_ROOT}/.venv}"
MODEL_DIR="${BGE_M3_MODEL_DIR:-${REPO_ROOT}/models/bge-m3}"
RUN_DIR="${BGE_M3_RUN_DIR:-/tmp/memseeker-bge-m3}"
BASE_PORT="${BGE_M3_BASE_PORT:-18080}"
ACTION="${1:-start}"
read -r -a GPUS <<<"${BGE_M3_GPUS:-1 1}"

mkdir -p "${RUN_DIR}"

pid_file_for() {
  echo "${RUN_DIR}/replica${1}.pid"
}

log_file_for() {
  echo "${RUN_DIR}/replica${1}.log"
}

endpoint_is_ready() {
  curl --silent --fail --max-time 2 "http://127.0.0.1:${1}/health" >/dev/null 2>&1
}

kill_pid_file() {
  local pid_file="$1"
  local pid
  if [[ ! -f "${pid_file}" ]]; then
    return 0
  fi
  pid="$(<"${pid_file}")"
  if [[ "${pid}" =~ ^[0-9]+$ ]] && kill -0 "${pid}" 2>/dev/null; then
    kill "${pid}"
    local deadline=$((SECONDS + 15))
    while kill -0 "${pid}" 2>/dev/null && (( SECONDS < deadline )); do
      sleep 0.5
    done
    if kill -0 "${pid}" 2>/dev/null; then
      kill -9 "${pid}" 2>/dev/null || true
    fi
  fi
  rm -f "${pid_file}"
}

status() {
  local ready=0
  local i gpu port
  for i in "${!GPUS[@]}"; do
    gpu="${GPUS[$i]}"
    port=$((BASE_PORT + i))
    if endpoint_is_ready "${port}"; then
      echo "replica=${i} gpu=${gpu} port=${port} ready"
      ready=$((ready + 1))
    else
      echo "replica=${i} gpu=${gpu} port=${port} not-ready"
    fi
  done
  [[ "${ready}" -eq "${#GPUS[@]}" ]]
}

stop_servers() {
  shopt -s nullglob
  local pid_file
  for pid_file in "${RUN_DIR}"/replica*.pid "${RUN_DIR}"/gpu*.pid; do
    kill_pid_file "${pid_file}"
  done
}

if [[ "${ACTION}" == "status" ]]; then
  status
  exit $?
fi

if [[ "${ACTION}" == "stop" ]]; then
  stop_servers
  exit 0
fi

if [[ ! -f "${MODEL_DIR}/config.json" ]]; then
  echo "BGE-M3 model not found at ${MODEL_DIR}" >&2
  exit 1
fi

for i in "${!GPUS[@]}"; do
  gpu="${GPUS[$i]}"
  port=$((BASE_PORT + i))
  if endpoint_is_ready "${port}"; then
    echo "replica=${i} gpu=${gpu} port=${port} already ready"
    continue
  fi

  log_file="$(log_file_for "${i}")"
  CUDA_VISIBLE_DEVICES="${gpu}" nohup "${ENV_PREFIX}/bin/python" "${SCRIPT_DIR}/embedding_server.py" \
    --model-path "${MODEL_DIR}" \
    --served-model-name bge-m3 \
    --host 127.0.0.1 \
    --port "${port}" \
    --batch-size "${BGE_M3_SERVER_BATCH_SIZE:-8}" \
    --dtype "${BGE_M3_DTYPE:-float16}" \
    >"${log_file}" 2>&1 &
  echo "$!" >"$(pid_file_for "${i}")"
  echo "started replica=${i} gpu=${gpu} port=${port} pid=$! log=${log_file}"
done

deadline=$((SECONDS + 600))
while (( SECONDS < deadline )); do
  if status >/dev/null 2>&1; then
    status
    urls=""
    for i in "${!GPUS[@]}"; do
      [[ -n "${urls}" ]] && urls+=","
      urls+="http://127.0.0.1:$((BASE_PORT + i))/v1"
    done
    echo "EMBEDDING_BASE_URLS=${urls}"
    if [[ "${BGE_M3_KEEPALIVE:-0}" == "1" ]]; then
      trap stop_servers EXIT INT TERM
      wait
    fi
    exit 0
  fi
  sleep 5
done

status || true
echo "Timed out waiting for all BGE-M3 replicas; inspect ${RUN_DIR}/replica*.log" >&2
exit 1
