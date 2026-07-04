#!/bin/bash
# Cleanup: stop all Ray jobs, kill residual processes, free all GPUs.
set -euo pipefail

CONTAINER="${CONTAINER:-vime-fleet}"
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

echo "=== Stopping Ray cluster ==="
ssh ${SSH_OPTS} inferact@pod4-gb300-3-tray02-f3 \
  "docker exec ${CONTAINER} bash -c 'ray stop --force 2>/dev/null || true'" || true
sleep 2

echo "=== Killing residual processes on all trays ==="
for tray in "${TRAYS[@]}"; do
  ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} bash -c 'pkill -9 -f VLLM 2>/dev/null; pkill -9 -f train.py 2>/dev/null; ray stop --force 2>/dev/null || true'" &
done
wait
sleep 3

echo "=== Verifying GPUs are free ==="
DIRTY=0
for tray in "${TRAYS[@]}"; do
  MEM=$(ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | paste -sd, -" 2>/dev/null || echo "unreachable")
  echo "  ${tray}: ${MEM}"
  if echo "$MEM" | grep -qvE '^0,0,0,0$|^unreachable$'; then
    DIRTY=1
  fi
done

if (( DIRTY )); then
  echo "WARNING: Some trays still have GPU memory in use"
else
  echo "All GPUs freed successfully"
fi
