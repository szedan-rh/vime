#!/bin/bash

# Setup Ray cluster across 16 GB300 trays (64 GPUs).
# Excludes tray01 (eric's job) and tray18 (no bond0 IP).
# Run this from any host that can SSH as inferact to all trays.

set -e

HEAD_HOST="${HEAD_HOST:-pod4-gb300-3-tray02-f3}"
HEAD_IP="${HEAD_IP:-10.13.84.13}"
CONTAINER="${CONTAINER:-vime-fleet}"
NUM_GPUS_PER_NODE=4
RAY_PORT=6379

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

SSH_OPTS="-o StrictHostKeyChecking=no -o BatchMode=yes -o LogLevel=ERROR"

echo "=== Stopping old Ray on all ${#TRAYS[@]} trays ==="
for tray in "${TRAYS[@]}"; do
  ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} bash -c 'ray stop --force 2>/dev/null; pkill -9 -f \"[Vv][Ll][Ll][Mm]\" 2>/dev/null; pkill -9 ray 2>/dev/null; pkill -9 python 2>/dev/null; for dev in /dev/nvidia*; do fuser -k \$dev 2>/dev/null; done; rm -rf /tmp/ray/session_*'" &
done
wait
echo "All trays cleaned."
sleep 3

echo "=== Starting Ray head on ${HEAD_HOST} ==="
ssh ${SSH_OPTS} inferact@"${HEAD_HOST}" \
  "docker exec ${CONTAINER} env RAY_memory_usage_threshold=0.99 ray start --head --node-ip-address ${HEAD_IP} --port ${RAY_PORT} --num-gpus ${NUM_GPUS_PER_NODE} --disable-usage-stats --dashboard-host=0.0.0.0 --dashboard-port=8265"

echo "=== Starting Ray workers ==="
for tray in "${TRAYS[@]}"; do
  if [[ "${tray}" == "${HEAD_HOST}" ]]; then
    continue
  fi
  WORKER_IP=$(ssh ${SSH_OPTS} inferact@"${tray}" "docker exec ${CONTAINER} hostname -I | awk '{print \$1}'" 2>/dev/null)
  echo "  ${tray} (${WORKER_IP})"
  ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} env RAY_memory_usage_threshold=0.99 ray start --address=${HEAD_IP}:${RAY_PORT} --num-gpus ${NUM_GPUS_PER_NODE} --node-ip-address ${WORKER_IP} --disable-usage-stats" &
done
wait

echo ""
echo "=== Verifying cluster ==="
ssh ${SSH_OPTS} inferact@"${HEAD_HOST}" \
  "docker exec ${CONTAINER} python3 -c \"
import ray
ray.init(address='auto', ignore_reinit_error=True)
nodes = [n for n in ray.nodes() if n.get('Alive')]
gpus = sum(n.get('Resources',{}).get('GPU',0) for n in nodes)
print(f'Nodes: {len(nodes)}, GPUs: {int(gpus)}')
assert len(nodes) == ${#TRAYS[@]}, f'Expected ${#TRAYS[@]} nodes, got {len(nodes)}'
assert int(gpus) == ${#TRAYS[@]} * ${NUM_GPUS_PER_NODE}, f'Expected $((${#TRAYS[@]} * ${NUM_GPUS_PER_NODE})) GPUs, got {int(gpus)}'
print('OK')
ray.shutdown()
\""

echo ""
echo "Ray cluster ready. Dashboard: http://${HEAD_IP}:8265"
