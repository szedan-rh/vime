import dataclasses
import time

import torch

from vime.utils import megatron_bridge_utils
from vime.utils.misc import chunk_named_params_by_size

from ..megatron_to_hf import postprocess_hf_param
from ..megatron_to_hf.processors import quantize_params
from ..misc_utils import strip_param_name_prefix
from .hf_weight_iterator_base import HfWeightIteratorBase


def _patch_bridge_expert_cache_to_cpu():
    """Monkey-patch GPTOSSBridge class to cache expert weights on CPU.

    This avoids GPU OOM when torch.cat merges all experts, especially in
    colocated mode where vLLM and Megatron share the same GPU.
    """
    try:
        from megatron.bridge.models.gpt_oss.gpt_oss_bridge import GPTOSSBridge
    except ImportError:
        return

    if getattr(GPTOSSBridge, "_cpu_cache_patched", False):
        return

    _orig = GPTOSSBridge.maybe_modify_converted_hf_weight

    def _patched(self, task, converted_weights_dict, hf_state_dict=None):
        cpu_dict = {k: v.cpu() for k, v in converted_weights_dict.items()}
        result = _orig(self, task, cpu_dict, hf_state_dict)
        # Move merged result back to GPU for CUDA IPC serialization
        return {k: v.cuda() for k, v in result.items()} if result else result

    GPTOSSBridge.maybe_modify_converted_hf_weight = _patched
    GPTOSSBridge._cpu_cache_patched = True


class HfWeightIteratorBridge(HfWeightIteratorBase):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)

        from megatron.bridge import AutoBridge

        import vime_plugins.megatron_bridge  # noqa: F401

        self._bridge = megatron_bridge_utils.patch_auto_bridge_hf_config(
            AutoBridge.from_hf_pretrained(self.args.hf_checkpoint, trust_remote_code=True)
        )
        _patch_bridge_expert_cache_to_cpu()

    def get_hf_weight_chunks(self, megatron_local_weights, progress_desc: str = "Update weights"):
        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else -1
        is_log_rank = (rank == 0)
        t0 = time.monotonic()

        renamed_megatron_local_weights = {strip_param_name_prefix(k): v for k, v in megatron_local_weights.items()}
        with megatron_bridge_utils.patch_megatron_model(self.model):
            conversion_tasks = self._bridge.get_conversion_tasks(self.model)
            t_get_tasks = time.monotonic()
            conversion_tasks = _process_conversion_tasks(conversion_tasks, renamed_megatron_local_weights)
            t_process_tasks = time.monotonic()

            named_weights = self._bridge.export_hf_weights(self.model, cpu=False, conversion_tasks=conversion_tasks)

            param_count = 0
            total_bytes = 0
            t_first_param = None

            _debug_logged = [False]

            def _streaming_quantized():
                nonlocal param_count, total_bytes, t_first_param
                for hf_param_name, weight, megatron_param_name in named_weights:
                    if t_first_param is None:
                        t_first_param = time.monotonic()

                    # === WEIGHT DEBUG: print first few HF weights after bridge conversion ===
                    if is_log_rank and not _debug_logged[0] and "layers.0." in hf_param_name and weight.numel() > 0:
                        print(
                            f"[WEIGHT-DEBUG] bridge_export hf_name={hf_param_name} "
                            f"megatron_name={megatron_param_name} "
                            f"shape={list(weight.shape)} dtype={weight.dtype} "
                            f"mean={weight.float().mean().item():.6f} "
                            f"std={weight.float().std().item():.6f} "
                            f"first5={weight.flatten()[:5].tolist()}",
                            flush=True,
                        )
                        _debug_logged[0] = True

                    processed_weight = postprocess_hf_param(
                        args=self.args,
                        megatron_param_name=megatron_param_name,
                        hf_param_name=hf_param_name,
                        param=weight,
                    )
                    param_count += 1
                    total_bytes += processed_weight.nbytes
                    converted_named_params = [(hf_param_name, processed_weight)]
                    quantized_batch = quantize_params(
                        args=self.args,
                        megatron_name=megatron_param_name,
                        converted_named_params=converted_named_params,
                        quantization_config=self.quantization_config,
                    )
                    yield from quantized_batch

            chunk_count = 0
            for chunk in chunk_named_params_by_size(
                _streaming_quantized(), chunk_size=self.args.update_weight_buffer_size
            ):
                chunk_count += 1
                yield chunk

            if is_log_rank:
                t2 = time.monotonic()
                first_param_latency = (t_first_param - t_process_tasks) if t_first_param else 0
                print(
                    f"[UW-BRIDGE] get_tasks={t_get_tasks - t0:.3f}s "
                    f"process_tasks={t_process_tasks - t_get_tasks:.3f}s "
                    f"first_param={first_param_latency:.3f}s "
                    f"export_total={t2 - t_process_tasks:.2f}s "
                    f"params={param_count} chunks={chunk_count} "
                    f"bytes={total_bytes / 1e9:.2f}GB "
                    f"avg_per_param={((t2 - t_process_tasks) / max(param_count, 1)) * 1000:.2f}ms",
                    flush=True,
                )


def _process_conversion_tasks(vanilla_conversion_tasks, new_weight_dict):
    def _handle_one(task):
        if task is None:
            return None
        if task.param_weight is None:
            return task

        weight_dict_key = f"vp_stages.{task.vp_stage}.{task.param_name}"
        assert (
            weight_dict_key in new_weight_dict
        ), f"{weight_dict_key=} not in new_weight_dict ({task.vp_stage=}, {task.param_name=}, {list(new_weight_dict)=})"

        new_param_weight = new_weight_dict[weight_dict_key]
        new_param_weight = new_param_weight.cuda()
        return dataclasses.replace(task, param_weight=new_param_weight)

    return _MapWithLen(_handle_one, vanilla_conversion_tasks)


class _MapWithLen:
    def __init__(self, fn, xs):
        self.fn = fn
        self.xs = xs

    def __len__(self):
        return len(self.xs)

    def __iter__(self):
        for x in self.xs:
            yield self.fn(x)
