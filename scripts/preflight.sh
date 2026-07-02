#!/bin/bash

# Preflight gate for GLM-5.2 training on GB300.
# Checks all trays: GPU memory clean, container running, network reachable.
# Run from any host that can SSH as inferact to all trays.
#
# Usage:
#   bash preflight.sh              # check only
#   bash preflight.sh --fix        # ray stop on head to kill all actors, then re-check

set -euo pipefail

CONTAINER="${CONTAINER:-vime-fleet}"
HEAD_HOST="${HEAD_HOST:-pod4-gb300-3-tray02-f3}"
GPUS_PER_NODE=4
MIN_FREE_MIB=270000
FIX=0

SSH_OPTS="-o StrictHostKeyChecking=no -o BatchMode=yes -o LogLevel=ERROR -o ConnectTimeout=10"

TRAYS=(
  pod4-gb300-3-tray02-f3
  pod4-gb300-3-tray03-f3
  pod4-gb300-3-tray04-f3
  pod4-gb300-3-tray05-f3
  pod4-gb300-3-tray06-f3
  pod4-gb300-3-tray07-f3
  pod4-gb300-3-tray08-f3
  pod4-gb300-3-tray09-f3
  pod4-gb300-3-tray10-f3
  pod4-gb300-3-tray11-f3
  pod4-gb300-3-tray12-f3
  pod4-gb300-3-tray13-f3
  pod4-gb300-3-tray14-f3
  pod4-gb300-3-tray15-f3
  pod4-gb300-3-tray16-f3
  pod4-gb300-3-tray17-f3
)

while (("$#")); do
  case "$1" in
    --fix) FIX=1; shift ;;
    *) echo "Unknown arg: $1"; exit 1 ;;
  esac
done

# --fix: ray stop on head (cascades to workers), then pkill leaked processes on all trays
if (( FIX )); then
  echo "=== Stopping Ray cluster from ${HEAD_HOST} ==="
  ssh ${SSH_OPTS} inferact@"${HEAD_HOST}" \
    "docker exec ${CONTAINER} bash -c 'ray stop --force 2>/dev/null || true'" || true
  sleep 2
  echo "=== Killing leaked GPU processes on all trays ==="
  for tray in "${TRAYS[@]}"; do
    ssh ${SSH_OPTS} inferact@"${tray}" \
      "docker exec ${CONTAINER} bash -c 'pkill -9 -f \"[Vv][Ll][Ll][Mm]\" 2>/dev/null; pkill -9 -f train.py 2>/dev/null; ray stop --force 2>/dev/null || true'" &
  done
  wait
  sleep 3
  echo "Cleanup done. Running check..."
  echo ""
fi

FAILED=0
CLEAN_TRAYS=()

echo "=== Preflight: ${#TRAYS[@]} trays, min_free=${MIN_FREE_MIB}MiB ==="
echo ""

for tray in "${TRAYS[@]}"; do
  # 1. SSH reachable
  if ! timeout 10 ssh ${SSH_OPTS} inferact@"${tray}" "true" 2>/dev/null; then
    echo "FAIL  ${tray}  SSH unreachable"
    FAILED=1; continue
  fi

  # 2. Container running
  CT_STATUS=$(ssh ${SSH_OPTS} inferact@"${tray}" "docker inspect -f '{{.State.Status}}' ${CONTAINER} 2>/dev/null" || echo "missing")
  if [[ "${CT_STATUS}" != "running" ]]; then
    echo "FAIL  ${tray}  container '${CONTAINER}' state=${CT_STATUS}"
    FAILED=1; continue
  fi

  # 3. nvidia-smi works
  NSMI=$(ssh ${SSH_OPTS} inferact@"${tray}" "docker exec ${CONTAINER} nvidia-smi --query-gpu=index,memory.used,memory.free --format=csv,noheader,nounits" 2>/dev/null) || {
    echo "FAIL  ${tray}  nvidia-smi failed"
    FAILED=1; continue
  }

  # 4. GPU count
  GPU_COUNT=$(echo "$NSMI" | grep -c ',' 2>/dev/null || echo 0)
  if (( GPU_COUNT != GPUS_PER_NODE )); then
    echo "FAIL  ${tray}  expected ${GPUS_PER_NODE} GPUs, found ${GPU_COUNT}"
    FAILED=1; continue
  fi

  # 5. GPU memory free check
  TRAY_DIRTY=0
  GPU_SUMMARY=""
  while IFS= read -r line; do
    idx=$(echo "$line" | cut -d',' -f1 | tr -d ' ')
    used=$(echo "$line" | cut -d',' -f2 | tr -d ' ')
    free=$(echo "$line" | cut -d',' -f3 | tr -d ' ')
    GPU_SUMMARY+=" gpu${idx}:${used}/${free}"
    if (( free < MIN_FREE_MIB )); then
      TRAY_DIRTY=1
    fi
  done <<< "$NSMI"

  if (( TRAY_DIRTY )); then
    # Classify GPU processes as ours vs foreign
    HOST_PIDS=$(ssh ${SSH_OPTS} inferact@"${tray}" \
      "nvidia-smi --query-compute-apps=pid,used_memory,name --format=csv,noheader 2>/dev/null" || true)
    CT_PIDS=$(ssh ${SSH_OPTS} inferact@"${tray}" \
      "docker top ${CONTAINER} -eo pid 2>/dev/null | tail -n +2 | tr -d ' '" || true)

    DETAILS=""
    while IFS= read -r pline; do
      [[ -z "$pline" ]] && continue
      pid="${pline%%,*}"; pid="${pid// /}"
      if echo "$CT_PIDS" | grep -qx "$pid" 2>/dev/null; then
        DETAILS+="      [ours] ${pline}"$'\n'
      else
        DETAILS+="      [foreign] ${pline}"$'\n'
      fi
    done <<< "$HOST_PIDS"

    echo "FAIL  ${tray} ${GPU_SUMMARY}"
    [[ -n "$DETAILS" ]] && printf '%s' "$DETAILS"
    FAILED=1; continue
  fi

  echo "OK    ${tray} ${GPU_SUMMARY}"
  CLEAN_TRAYS+=("${tray}")
done

echo ""
echo "=== Result: ${#CLEAN_TRAYS[@]}/${#TRAYS[@]} trays clean ==="

if (( FAILED )); then
  echo "PREFLIGHT FAILED — fix dirty trays before submitting training"
  exit 1
fi

echo "PREFLIGHT PASSED"
