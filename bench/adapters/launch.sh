#!/usr/bin/env bash
# Start/stop a baseline participant adapter using that baseline's own uv venv.
#
#   bench/adapters/launch.sh mem0 start
#   bench/adapters/launch.sh simplemem start -- --retrieval semantic
#   bench/adapters/launch.sh memr3 start -- --max-iterations 30
#   bench/adapters/launch.sh dci start -- --max-turns 30
#   bench/adapters/launch.sh gam start -- --max-iters 30
#   bench/adapters/launch.sh mem0 status
#   bench/adapters/launch.sh mem0 stop
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ADAPTER="${1:?usage: launch.sh <mem0|simplemem|memr3|dci|gam|grepseek|search-r1|lightmem|amem> <start|stop|status> [-- extra args]}"
ACTION="${2:-start}"
shift 2 || true
[[ "${1:-}" == "--" ]] && shift || true

RUN_DIR="${BENCH_ADAPTER_RUN_DIR:-${REPO_ROOT}/cache/bench-adapters}"
mkdir -p "${RUN_DIR}"

case "${ADAPTER}" in
  mem0)
    VENV="${REPO_ROOT}/baselines/mem0/.venv"
    MODULE="bench.adapters.mem0_server"
    PORT="${MEM0_ADAPTER_PORT:-8801}"
    EXTRA_PYTHONPATH="${REPO_ROOT}"
    ;;
  simplemem)
    VENV="${REPO_ROOT}/baselines/SimpleMem/.venv"
    MODULE="bench.adapters.simplemem_server"
    PORT="${SIMPLEMEM_ADAPTER_PORT:-8802}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/SimpleMem"
    ;;
  memr3)
    VENV="${REPO_ROOT}/baselines/memr3/.venv"
    MODULE="bench.adapters.memr3_server"
    PORT="${MEMR3_ADAPTER_PORT:-8803}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/memr3"
    ;;
  dci)
    VENV="${REPO_ROOT}/.venv"
    MODULE="bench.adapters.dci_server"
    PORT="${DCI_ADAPTER_PORT:-8804}"
    EXTRA_PYTHONPATH="${REPO_ROOT}"
    ;;
  gam)
    VENV="${REPO_ROOT}/.venv"
    MODULE="bench.adapters.gam_server"
    PORT="${GAM_ADAPTER_PORT:-8805}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/general-agentic-memory/research"
    ;;
  grepseek)
    VENV="${GREPSEEK_ADAPTER_VENV:-${REPO_ROOT}/.venv}"
    MODULE="bench.adapters.grepseek_server"
    PORT="${GREPSEEK_ADAPTER_PORT:-8806}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/grepseek"
    ;;
  search-r1)
    VENV="${REPO_ROOT}/.venv"
    MODULE="bench.adapters.search_r1_server"
    PORT="${SEARCH_R1_ADAPTER_PORT:-8807}"
    EXTRA_PYTHONPATH="${REPO_ROOT}"
    ;;
  lightmem)
    VENV="${REPO_ROOT}/baselines/LightMem/.venv"
    MODULE="bench.adapters.lightmem_server"
    PORT="${LIGHTMEM_ADAPTER_PORT:-8808}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/LightMem/src"
    ;;
  amem)
    VENV="${REPO_ROOT}/baselines/A-mem-sys/.venv"
    MODULE="bench.adapters.amem_server"
    PORT="${AMEM_ADAPTER_PORT:-8809}"
    EXTRA_PYTHONPATH="${REPO_ROOT}:${REPO_ROOT}/baselines/A-mem-sys"
    ;;
  *)
    echo "unknown adapter: ${ADAPTER} (expected mem0, simplemem, memr3, dci, gam, grepseek, search-r1, lightmem, or amem)" >&2
    exit 2
    ;;
esac

PID_FILE="${RUN_DIR}/${ADAPTER}.pid"
LOG_FILE="${RUN_DIR}/${ADAPTER}.log"

is_ready() {
  curl --silent --fail --max-time 2 "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1
}

case "${ACTION}" in
  status)
    if is_ready; then
      echo "${ADAPTER} ready on http://127.0.0.1:${PORT}"
    else
      echo "${ADAPTER} not ready on port ${PORT}"
      exit 1
    fi
    ;;
  stop)
    # Match by module and port as well as by pid file: a server left behind by a
    # lost pid file still answers /health, so `start` would report success and
    # the whole run would silently exercise the previous build.
    pids=()
    if [[ -f "${PID_FILE}" ]]; then
      pid="$(<"${PID_FILE}")"
      [[ "${pid}" =~ ^[0-9]+$ ]] && pids+=("${pid}")
    fi
    while read -r pid; do
      [[ -n "${pid}" ]] && pids+=("${pid}")
    done < <(pgrep -f -- "-m ${MODULE} --port ${PORT}" || true)
    rm -f "${PID_FILE}"
    stopped=0
    for pid in $(printf '%s\n' "${pids[@]:-}" | sort -u); do
      kill -0 "${pid}" 2>/dev/null || continue
      kill "${pid}"
      deadline=$((SECONDS + 30))
      while (( SECONDS < deadline )) && kill -0 "${pid}" 2>/dev/null; do
        sleep 1
      done
      kill -9 "${pid}" 2>/dev/null || true
      echo "stopped ${ADAPTER} (pid ${pid})"
      stopped=1
    done
    if (( stopped == 0 )); then
      echo "no running ${ADAPTER} found"
    fi
    ;;
  start)
    if is_ready; then
      echo "${ADAPTER} already ready on http://127.0.0.1:${PORT}"
      exit 0
    fi
    if [[ ! -x "${VENV}/bin/python" ]]; then
      echo "missing venv ${VENV}; see bench/adapters/README.md" >&2
      exit 1
    fi
    cd "${REPO_ROOT}"
    # -u keeps the baseline's progress prints readable in the log file.
    PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}" \
      nohup "${VENV}/bin/python" -u -m "${MODULE}" --port "${PORT}" "$@" \
      >"${LOG_FILE}" 2>&1 &
    echo "$!" >"${PID_FILE}"
    echo "starting ${ADAPTER} pid=$! port=${PORT} log=${LOG_FILE}"
    deadline=$((SECONDS + 180))
    while (( SECONDS < deadline )); do
      if is_ready; then
        echo "${ADAPTER} ready on http://127.0.0.1:${PORT}"
        exit 0
      fi
      if ! kill -0 "$(<"${PID_FILE}")" 2>/dev/null; then
        echo "${ADAPTER} exited during startup; see ${LOG_FILE}" >&2
        tail -n 30 "${LOG_FILE}" >&2
        exit 1
      fi
      sleep 2
    done
    echo "timed out waiting for ${ADAPTER}; see ${LOG_FILE}" >&2
    exit 1
    ;;
  *)
    echo "unknown action: ${ACTION}" >&2
    exit 2
    ;;
esac
