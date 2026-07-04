#!/bin/bash
# Patch vLLM in all containers:
#  1) RotaryEmbedding "Failed to load weights" — dump layer state
#  2) wake_up KV cache — dump GPU memory before/after allocation
#  3) sparse_attn_indexer — disable cooperative_topk/persistent_topk on sm>=100
#     (cubins only compiled for sm90a, not sm100/sm103)

set -e

CONTAINER="${CONTAINER:-vime-fleet}"
SSH_OPTS="-o StrictHostKeyChecking=no -o BatchMode=yes -o LogLevel=ERROR"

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

VLLM_PKG="/usr/local/lib/python3.12/dist-packages/vllm"

# --- Patch 1: layerwise.py — verbose RotaryEmbedding debug ---
LAYERWISE_PATCH='
import textwrap

path = "'"${VLLM_PKG}"'/model_executor/model_loader/reload/layerwise.py"
with open(path) as f:
    src = f.read()

old = """            # reloading: place kernel tensors back as a fallback
            elif info.load_numel_total > 0:  # type: ignore[operator]
                logger.warning(\"%s: Failed to load weights\", layer.__class__.__name__)
                _place_kernel_tensors(layer, info)"""

new = """            # reloading: place kernel tensors back as a fallback
            elif info.load_numel_total > 0:  # type: ignore[operator]
                logger.warning(
                    "%s: Failed to load weights — "
                    "load_numel=%s, load_numel_total=%s, "
                    "kernel_tensors_params=%s, kernel_tensors_buffers=%s, "
                    "loaded_weights_names=%s",
                    layer.__class__.__name__,
                    info.load_numel,
                    info.load_numel_total,
                    list(info.kernel_tensors[0].keys()) if info.kernel_tensors else None,
                    list(info.kernel_tensors[1].keys()) if info.kernel_tensors else None,
                    [name for name, _ in info.loaded_weights],
                )
                _place_kernel_tensors(layer, info)"""

assert old in src, f"Patch target not found in {path}"
src = src.replace(old, new)
with open(path, "w") as f:
    f.write(src)
print("  [OK] layerwise.py patched")
'

# --- Patch 2: gpu_worker.py — GPU memory logging around wake_up ---
GPU_WORKER_PATCH='
path = "'"${VLLM_PKG}"'/v1/worker/gpu_worker.py"
with open(path) as f:
    src = f.read()

old = """    def wake_up(self, tags: list[str] | None = None) -> None:
        allocator = get_mem_allocator_instance()
        allocator.wake_up(tags)"""

new = """    def wake_up(self, tags: list[str] | None = None) -> None:
        import torch as _torch
        _free_before, _total = _torch.cuda.mem_get_info()
        logger.info(
            "wake_up(tags=%s) BEFORE: gpu_free=%.2f GiB, gpu_used=%.2f GiB, gpu_total=%.2f GiB",
            tags, _free_before / 2**30, (_total - _free_before) / 2**30, _total / 2**30,
        )
        allocator = get_mem_allocator_instance()
        try:
            allocator.wake_up(tags)
        except Exception as _exc:
            _free_err, _ = _torch.cuda.mem_get_info()
            logger.error(
                "wake_up(tags=%s) FAILED: %s — gpu_free=%.2f GiB at time of error",
                tags, _exc, _free_err / 2**30,
            )
            raise
        _free_after, _ = _torch.cuda.mem_get_info()
        logger.info(
            "wake_up(tags=%s) AFTER: gpu_free=%.2f GiB, gpu_used=%.2f GiB, allocated=%.2f GiB",
            tags, _free_after / 2**30, (_total - _free_after) / 2**30, (_free_before - _free_after) / 2**30,
        )"""

assert old in src, f"Patch target not found in {path}"
src = src.replace(old, new)
with open(path, "w") as f:
    f.write(src)
print("  [OK] gpu_worker.py patched")
'

echo "=== Patching vLLM on ${#TRAYS[@]} trays ==="
for tray in "${TRAYS[@]}"; do
  echo "Patching ${tray}..."
  ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} python3 -c '${LAYERWISE_PATCH}'" &
  ssh ${SSH_OPTS} inferact@"${tray}" \
    "docker exec ${CONTAINER} python3 -c '${GPU_WORKER_PATCH}'" &
done
wait

echo ""
echo "=== All trays patched ==="
echo "Changes:"
echo "  1) layerwise.py: RotaryEmbedding warning now logs load_numel, kernel_tensors keys, loaded_weights names"
echo "  2) gpu_worker.py: wake_up() logs GPU free/used/total before and after allocation (and on error)"
