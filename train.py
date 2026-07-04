import os
import psutil
import ray
import torch

from vime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from vime.utils.arguments import parse_args
from vime.utils.logging_utils import configure_logger, finish_tracking, init_tracking
from vime.utils.misc import should_run_periodic_action


def _log_mem(tag):
    vm = psutil.virtual_memory()
    gpu_strs = []
    for i in range(torch.cuda.device_count()):
        free, total = torch.cuda.mem_get_info(i)
        gpu_strs.append(f"gpu{i}:{(total-free)/1e9:.1f}/{total/1e9:.1f}G")
    print(
        f"[MEM] {tag}: "
        f"host={vm.used/1e9:.1f}/{vm.total/1e9:.1f}G({vm.percent}%) "
        f"{' '.join(gpu_strs)}"
    )


def train(args):
    configure_logger()
    _log_mem("before_placement_groups")

    # allocate the GPUs
    pgs = create_placement_groups(args)
    init_tracking(args)
    _log_mem("after_placement_groups")

    # create the rollout manager, with vLLM engines inside.
    # need to initialize rollout manager first to calculate num_rollout
    rollout_manager, num_rollout_per_epoch = create_rollout_manager(args, pgs["rollout"])
    _log_mem("after_create_rollout_manager")

    # create the actor and critic models
    actor_model, critic_model = create_training_models(args, pgs, rollout_manager)
    _log_mem("after_create_training_models")

    if args.offload_rollout:
        ray.get(rollout_manager.onload_weights.remote())
    _log_mem("after_onload_weights")

    # Always push actor weights to rollout once weights are loaded.
    actor_model.update_weights()
    _log_mem("after_update_weights")

    if args.check_weight_update_equal:
        ray.get(rollout_manager.check_weights.remote(action="compare"))

    if args.offload_rollout:
        ray.get(rollout_manager.onload_kv.remote())
    _log_mem("after_onload_kv")

    # special case for eval-only
    if args.num_rollout == 0 and args.eval_interval is not None:
        ray.get(rollout_manager.eval.remote(rollout_id=0))

    def offload_train(actor_trains_this_step):
        # Each model auto-offloads after train() when offload_train is set,
        # so we only need clear_memory for the non-offload case.
        if not args.offload_train:
            if not args.use_critic or actor_trains_this_step:
                actor_model.clear_memory()
            else:
                critic_model.clear_memory()

    def save(rollout_id):
        actor_trains_this_step = (not args.use_critic) or rollout_id >= args.num_critic_only_steps
        if actor_trains_this_step:
            actor_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.use_critic:
            critic_model.save_model(
                rollout_id,
                force_sync=rollout_id == args.num_rollout - 1,
            )
        if args.rollout_global_dataset:
            ray.get(rollout_manager.save.remote(rollout_id))

    # train loop.
    for rollout_id in range(args.start_rollout_id, args.num_rollout):
        if args.eval_interval is not None and rollout_id == 0 and not args.skip_eval_before_train:
            ray.get(rollout_manager.eval.remote(rollout_id))

        _log_mem(f"step_{rollout_id}_before_rollout")
        rollout_data_ref = ray.get(rollout_manager.generate.remote(rollout_id))

        if args.offload_rollout:
            ray.get(rollout_manager.offload.remote())
        _log_mem(f"step_{rollout_id}_after_rollout_offload")

        actor_trains_this_step = (not args.use_critic) or rollout_id >= args.num_critic_only_steps

        if args.use_critic:
            value_refs = critic_model.async_train(rollout_id, rollout_data_ref)
            if actor_trains_this_step:
                ray.get(actor_model.async_train(rollout_id, rollout_data_ref, external_data=value_refs))
            else:
                ray.get(value_refs)
        else:
            ray.get(actor_model.async_train(rollout_id, rollout_data_ref))

        _log_mem(f"step_{rollout_id}_after_train")

        if should_run_periodic_action(rollout_id, args.save_interval, num_rollout_per_epoch, args.num_rollout):
            save(rollout_id)

        offload_train(actor_trains_this_step)
        if args.offload_rollout:
            ray.get(rollout_manager.onload_weights.remote())
        actor_model.update_weights()

        if args.offload_rollout:
            ray.get(rollout_manager.onload_kv.remote())
        _log_mem(f"step_{rollout_id}_ready_for_next")

        if should_run_periodic_action(rollout_id, args.eval_interval, num_rollout_per_epoch):
            ray.get(rollout_manager.eval.remote(rollout_id))

    ray.get(rollout_manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    args = parse_args()
    train(args)
