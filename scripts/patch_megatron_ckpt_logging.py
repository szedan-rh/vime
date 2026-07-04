import re, sys

filepath = "/root/Megatron-LM/megatron/training/checkpointing.py"
with open(filepath) as f:
    content = f.read()

# Don't double-patch
if "[MCORE-CKPT]" in content:
    print("Already patched, skipping")
    sys.exit(0)

patches = [
    # After "def load_checkpoint(" signature, add logging helper
    (
        'def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, load_arg=\'load\', strict=True,',
        'def load_checkpoint(ddp_model, optimizer, opt_param_scheduler, load_arg=\'load\', strict=True,\n'
        '                    _mcore_ckpt_log_enabled=True,  # patched by vime for debugging'
    ),
    # Before _load_base_checkpoint call in load_checkpoint
    (
        '    if args.auto_detect_ckpt_format or ckpt_format == "torch_dist":\n'
        '        state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint(',
        '    if args.auto_detect_ckpt_format or ckpt_format == "torch_dist":\n'
        '        if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] before _load_base_checkpoint", flush=True)\n'
        '        state_dict, checkpoint_name, release, ckpt_type = _load_base_checkpoint('
    ),
    # Before generate_state_dict in torch_dist path
    (
        "            load_kwargs['sharded_state_dict'] = generate_state_dict(\n"
        "                args, model, gen_sd_optim, gen_sd_opt_param_scheduler, gen_sd_rng_state,\n"
        "                optim_sd_kwargs=optim_sd_kwargs, model_sd_kwargs=model_sd_kwargs,\n"
        "                rerun_state=gen_sd_rerun_state\n"
        "            )",
        '            if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] before generate_state_dict gen_sd_optim={gen_sd_optim is not None}", flush=True)\n'
        "            load_kwargs['sharded_state_dict'] = generate_state_dict(\n"
        "                args, model, gen_sd_optim, gen_sd_opt_param_scheduler, gen_sd_rng_state,\n"
        "                optim_sd_kwargs=optim_sd_kwargs, model_sd_kwargs=model_sd_kwargs,\n"
        "                rerun_state=gen_sd_rerun_state\n"
        "            )\n"
        '            if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] after generate_state_dict", flush=True)'
    ),
    # Before the actual dist_checkpointing.load
    (
        "    state_dict = dist_checkpointing.load(sharded_state_dict, checkpoint_name, load_strategy, strict=args.dist_ckpt_strictness)",
        '    if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] before dist_checkpointing.load ckpt={checkpoint_name}", flush=True)\n'
        "    state_dict = dist_checkpointing.load(sharded_state_dict, checkpoint_name, load_strategy, strict=args.dist_ckpt_strictness)\n"
        '    if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] after dist_checkpointing.load", flush=True)'
    ),
    # Before model load_state_dict
    (
        "    if not skip_load_to_model_and_opt:\n"
        "        if len(ddp_model) == 1:\n"
        "            load_model_state_dict(ddp_model[0], state_dict['model'], strict)",
        '    if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] before model load_state_dict skip={skip_load_to_model_and_opt}", flush=True)\n'
        "    if not skip_load_to_model_and_opt:\n"
        "        if len(ddp_model) == 1:\n"
        "            load_model_state_dict(ddp_model[0], state_dict['model'], strict)"
    ),
    # Before optimizer load
    (
        "    if not release and not args.finetune and not args.no_load_optim:",
        '    if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] optimizer_load_gate release={release} finetune={args.finetune} no_load_optim={args.no_load_optim}", flush=True)\n'
        "    if not release and not args.finetune and not args.no_load_optim:"
    ),
    # At successfully loaded
    (
        "    print_rank_0(f' checkpoint version {checkpoint_version}')",
        "    print_rank_0(f' checkpoint version {checkpoint_version}')\n"
        '    if torch.distributed.get_rank() == 0: print(f"[MCORE-CKPT] model weights loaded successfully", flush=True)'
    ),
]

patched = content
for old, new in patches:
    if old in patched:
        patched = patched.replace(old, new, 1)
        print(f"Patched: {old[:60]}...")
    else:
        print(f"SKIP (not found): {old[:60]}...")

with open(filepath, "w") as f:
    f.write(patched)
print("Done")
