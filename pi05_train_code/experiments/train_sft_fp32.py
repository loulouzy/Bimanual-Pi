"""SOP 8-GPU DDP SFT trainer for X1 pi0.5 using ZeRO-1 sharded FP32 master weights AdamW.

Implements the standard X1 stage-prompt SFT contract:
  - Base weights: official pi0.5 PyTorch checkpoint (`pi05_base_pytorch/model.safetensors`)
  - Inputs: 3 RGB cameras (`front`/`left`/`right`), per-frame stage prompts (`prompt_from_task=True`),
    14-dim absolute state & action (`discrete_state_input=True`, `action_horizon=50`, `adapt_to_pi=False`)
  - Optimization: BF16 forward/backward + gradient checkpointing + ZeRO-1 sharded FP32 master-weight
    AdamW (`betas=(0.9, 0.95)`, `eps=1e-8`, `weight_decay=1e-10`, `clip_gradient_norm=1.0`)
  - Schedule: global batch 256, 30,000 steps, 1,000-step linear warmup to 2.5e-5, cosine decay to 2.5e-6
  - Checkpointing: every 5,000 steps (5k..30k), saving `model.safetensors`, `metadata.pt`,
    `assets/<repo_id>/norm_stats.json`, `SHA256SUMS`, and `recap_profile.json` (`recap=false`).
    With `--save-optimizer latest`, older steps' sharded optimizer files are pruned right before writing
    the new step's optimizer shards so peak disk usage never holds two copies of the optimizer state.

Modes:
  1) Compute H=50 normalization statistics:
       python pi05_train_code/experiments/train_sft_fp32.py norms \
         --dataset /path/to/lerobot_dataset \
         --repo-id local/x1_stage_soda_water \
         --config-name pi05_x1_stage_soda_water \
         --assets-base-dir /path/to/assets/h50

  2) Launch 8-GPU DDP training:
       torchrun --standalone --nnodes=1 --nproc_per_node=8 \
         pi05_train_code/experiments/train_sft_fp32.py train \
         --exp-name x1_stage_soda_water \
         --config-name pi05_x1_stage_soda_water \
         --repo-id local/x1_stage_soda_water \
         --init-ckpt /path/to/models/pi05_base_pytorch \
         --train-root $HOME/pi05_train
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import replace
import gc
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import shutil
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from x1_recap.fp32_master_optim import ShardedFP32MasterAdamW
try:
    from openpi_adapter import X1TransformFactory
except ImportError:
    from pi05_train_code.experiments.openpi_adapter import X1TransformFactory


def _init_logging() -> None:
    level_mapping = {'DEBUG': 'D', 'INFO': 'I', 'WARNING': 'W', 'ERROR': 'E', 'CRITICAL': 'C'}

    class _Fmt(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    fmt = _Fmt(
        fmt='%(asctime)s.%(msecs)03d [%(levelname)s] %(message)-80s (%(process)d:%(filename)s:%(lineno)s)',
        datefmt='%H:%M:%S',
    )
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if not logger.handlers:
        ch = logging.StreamHandler()
        ch.setFormatter(fmt)
        logger.addHandler(ch)
    else:
        logger.handlers[0].setFormatter(fmt)


def _setup_ddp():
    import torch
    import torch.distributed as dist

    world_size = int(os.environ.get('WORLD_SIZE', '1'))
    use_ddp = world_size > 1
    if use_ddp and not dist.is_initialized():
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        dist.init_process_group(backend=backend, init_method='env://')
    local_rank = int(os.environ.get('LOCAL_RANK', os.environ.get('RANK', '0')))
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    if torch.cuda.is_available():
        torch.cuda.set_device(device)
    return use_ddp, local_rank, device


def _cleanup_ddp() -> None:
    import torch.distributed as dist

    if dist.is_available() and dist.is_initialized():
        dist.barrier()
        dist.destroy_process_group()


def _log_memory(device, step: int, phase: str) -> None:
    import torch
    import torch.distributed as dist

    if not torch.cuda.is_available():
        return
    alloc = torch.cuda.memory_allocated(device) / 1e9
    resv = torch.cuda.memory_reserved(device) / 1e9
    stats = torch.cuda.memory_stats(device)
    peak_alloc = stats.get('allocated_bytes.all.peak', 0) / 1e9
    peak_resv = stats.get('reserved_bytes.all.peak', 0) / 1e9
    ddp_info = f' | DDP: rank={dist.get_rank()}, world_size={dist.get_world_size()}' if dist.is_initialized() else ''
    logging.info(
        f'Step {step} ({phase}): GPU memory - allocated: {alloc:.2f}GB, reserved: {resv:.2f}GB, '
        f'peak_allocated: {peak_alloc:.2f}GB, peak_reserved: {peak_resv:.2f}GB{ddp_info}'
    )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def _latest_checkpoint_step(checkpoint_dir: Path) -> int | None:
    if not checkpoint_dir.exists():
        return None
    steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith('tmp_')
    ]
    return max(steps) if steps else None


def compute_fast_norm_stats(
    dataset_dir: Path,
    repo_id: str,
    assets_base_dir: Path,
    *,
    config_name: str = 'pi05_x1_stage_soda_water',
    action_horizon: int = 50,
) -> dict:
    """Parquet-only OpenPI RunningStats over all retained states & H-step action windows (tail-padded)."""
    from openpi.shared import normalize

    dataset_dir = Path(dataset_dir).resolve()
    info = json.loads((dataset_dir / 'meta/info.json').read_text(encoding='utf-8'))
    stats = {k: normalize.RunningStats() for k in ('state', 'actions')}
    frames = 0
    episodes = 0
    for path in sorted((dataset_dir / 'data').rglob('*.parquet')):
        table = pq.read_table(path, columns=['observation.state', 'action'])
        states = np.asarray(table['observation.state'].to_pylist(), dtype=np.float64)
        actions = np.asarray(table['action'].to_pylist(), dtype=np.float64)
        for start in range(0, len(states), 2048):
            stop = min(start + 2048, len(states))
            indices = np.minimum(
                np.arange(start, stop)[:, None] + np.arange(action_horizon)[None, :],
                len(actions) - 1,
            )
            stats['state'].update(states[start:stop])
            stats['actions'].update(actions[indices])
        frames += len(states)
        episodes += 1

    if frames != int(info['total_frames']) or episodes != int(info['total_episodes']):
        raise RuntimeError(
            f"Parquet count mismatch vs info.json: ({frames}, {episodes}) vs "
            f"({info['total_frames']}, {info['total_episodes']})"
        )

    target = Path(assets_base_dir).resolve() / config_name / repo_id
    normalize.save(target, {k: v.get_statistics() for k, v in stats.items()})
    return {
        'config_name': config_name,
        'repo_id': repo_id,
        'dataset': str(dataset_dir),
        'action_horizon': int(action_horizon),
        'frames': frames,
        'episodes': episodes,
        'norm_stats_path': str(target / 'norm_stats.json'),
    }


def make_sft_config(
    *,
    config_name: str,
    exp_name: str,
    repo_id: str,
    init_ckpt: Path,
    train_root: Path,
    dimension: int = 14,
    action_horizon: int = 50,
    steps: int = 30_000,
    save_interval: int = 5000,
    batch_size: int = 256,
    peak_lr: float = 2.5e-5,
    decay_lr: float = 2.5e-6,
    warmup_steps: int = 1000,
    num_workers: int = 2,
    log_interval: int = 100,
    seed: int = 42,
    task_kind: str = 'soda_water',
    disable_base_geo_aug: bool = False,
    avoid_nested_checkpoint: bool = False,
    resume: bool = False,
    overwrite: bool = False,
):
    from openpi.training import config as c

    base = c.get_config('pi05_libero')
    data = c.SimpleDataConfig(
        repo_id=repo_id,
        base_config=c.DataConfig(prompt_from_task=True, action_sequence_keys=('action',)),
        data_transforms=X1TransformFactory(dimension),
    )
    return replace(
        base,
        name=config_name,
        exp_name=exp_name,
        data=data,
        model=replace(base.model, action_horizon=action_horizon, discrete_state_input=True),
        batch_size=batch_size,
        num_train_steps=steps,
        save_interval=save_interval,
        num_workers=num_workers,
        seed=int(seed),
        log_interval=log_interval,
        wandb_enabled=False,
        resume=resume,
        overwrite=overwrite,
        lr_schedule=replace(
            base.lr_schedule,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            decay_steps=steps,
            decay_lr=decay_lr,
        ),
        pytorch_weight_path=str(init_ckpt),
        assets_base_dir=str(train_root / 'assets/h50'),
        checkpoint_base_dir=str(train_root / 'checkpoints'),
        policy_metadata={
            'robot_type': 'quanta_x1',
            'task': task_kind,
            'action_mode': 'absolute',
            'adapt_to_pi': False,
            'dimension': int(dimension),
            'recap': False,
            'advantage_prefix': '',
            'fp32_master': True,
            'disable_base_geo_aug': bool(disable_base_geo_aug),
            'avoid_nested_checkpoint': bool(avoid_nested_checkpoint),
            'init_checkpoint': str(init_ckpt),
        },
    )


def preprocess_observation_no_base_geo_aug(
    observation,
    *,
    train: bool = False,
    image_keys: tuple[str, ...] = ('base_0_rgb', 'left_wrist_0_rgb', 'right_wrist_0_rgb'),
    image_resolution: tuple[int, int] = (224, 224),
):
    """Preprocess observation images WITHOUT geometric augmentation on the primary/base camera.

    Preserves exact pixel geometry on all cameras (no random crop/resize and no random rotation on
    ``base_0_rgb``), while retaining per-sample photometric color jitter (brightness 0.7..1.3,
    contrast 0.6..1.4, saturation 0.5..1.5) during training across all cameras.
    """
    import torch

    if not set(image_keys).issubset(observation.images):
        raise ValueError(f'images dict missing keys: expected {image_keys}, got {list(observation.images)}')

    batch_shape = observation.state.shape[:-1]
    bsz = int(batch_shape[0])
    device = observation.state.device

    out_images = {}
    for key in image_keys:
        raw = observation.images[key]
        is_channels_first = raw.shape[1] == 3
        image = raw.permute(0, 2, 3, 1) if is_channels_first else raw

        if image.shape[1:3] != image_resolution:
            from openpi.shared import image_tools

            image = image_tools.resize_with_pad_torch(image, *image_resolution)

        if train:
            img01 = torch.clamp(image.to(torch.float32) / 2.0 + 0.5, 0.0, 1.0)

            bright = 0.7 + torch.rand((bsz, 1, 1, 1), device=device, dtype=torch.float32) * 0.6
            img01 = img01 * bright

            contrast = 0.6 + torch.rand((bsz, 1, 1, 1), device=device, dtype=torch.float32) * 0.8
            mean = img01.mean(dim=(1, 2, 3), keepdim=True)
            img01 = (img01 - mean) * contrast + mean

            sat = 0.5 + torch.rand((bsz, 1, 1, 1), device=device, dtype=torch.float32) * 1.0
            gray = img01.mean(dim=-1, keepdim=True)
            img01 = gray + (img01 - gray) * sat

            img01 = torch.clamp(img01, 0.0, 1.0)
            image = (img01 * 2.0 - 1.0).to(raw.dtype)

        if is_channels_first:
            image = image.permute(0, 3, 1, 2).contiguous()

        out_images[key] = image

    out_masks = {}
    for key in out_images:
        if key not in observation.image_masks:
            out_masks[key] = torch.ones(batch_shape, dtype=torch.bool, device=device)
        else:
            out_masks[key] = observation.image_masks[key]

    return (
        list(out_images.values()),
        list(out_masks.values()),
        observation.tokenized_prompt,
        observation.tokenized_prompt_mask,
        observation.state,
    )


def build_sft_model(
    model_cfg,
    *,
    disable_base_geo_aug: bool = False,
    avoid_nested_checkpoint: bool = False,
):
    """Instantiate a ``PI0Pytorch`` model (identical parameter names/keys for ``x1_inference``)
    with optional primary-camera geometric-augmentation removal and single-level checkpointing.

    When ``avoid_nested_checkpoint=True``, ``forward()`` calls ``self.paligemma_with_expert.forward(...)``
    directly instead of wrapping all 18 layers inside an outer ``torch.utils.checkpoint.checkpoint``,
    because ``PaliGemmaWithExpertModel.forward`` already checkpoints each of the 18 layers and final
    norm individually. This avoids PyTorch's triple-forward nested recomputation (53 -> 36 single-layer
    forwards per step) with identical gradients and negligible memory difference.
    """
    import torch
    import torch.nn.functional as F
    import openpi.models_pytorch.pi0_pytorch as _pi0_pt

    if not disable_base_geo_aug and not avoid_nested_checkpoint:
        return _pi0_pt.PI0Pytorch(model_cfg)

    class X1PI0Pytorch(_pi0_pt.PI0Pytorch):
        def __init__(self, cfg):
            super().__init__(cfg)
            self.disable_base_geo_aug = bool(disable_base_geo_aug)
            self.avoid_nested_checkpoint = bool(avoid_nested_checkpoint)

        def _preprocess_observation(self, observation, *, train=True):
            if self.disable_base_geo_aug:
                return preprocess_observation_no_base_geo_aug(observation, train=train)
            return super()._preprocess_observation(observation, train=train)

        def forward(self, observation, actions, noise=None, time=None):
            if not self.avoid_nested_checkpoint:
                return super().forward(observation, actions, noise=noise, time=time)

            images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(observation, train=True)

            if noise is None:
                noise = self.sample_noise(actions.shape, actions.device)

            if time is None:
                time = self.sample_time(actions.shape[0], actions.device)

            time_expanded = time[:, None, None]
            x_t = time_expanded * noise + (1 - time_expanded) * actions
            u_t = noise - actions

            prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
                images, img_masks, lang_tokens, lang_masks
            )
            suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(state, x_t, time)
            if (
                self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
                == torch.bfloat16
            ):
                suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
                prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

            pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
            att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

            att_2d_masks = _pi0_pt.make_att_2d_masks(pad_masks, att_masks)
            position_ids = torch.cumsum(pad_masks, dim=1) - 1
            att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

            # Call paligemma_with_expert.forward directly without an outer checkpoint wrapper:
            # PaliGemmaWithExpertModel already applies per-layer checkpointing to all 18 layers
            # and final norm when gradient_checkpointing is enabled.
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )

            suffix_out = suffix_out[:, -self.config.action_horizon :]
            suffix_out = suffix_out.to(dtype=torch.float32)

            def action_out_proj_func(x):
                return self.action_out_proj(x)

            v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
            return F.mse_loss(u_t, v_t, reduction='none')

    return X1PI0Pytorch(model_cfg)


def _package_sft_checkpoint(
    step_dir: Path,
    *,
    asset_id: str,
    label: str,
    config_name: str,
    horizon: int,
    stage_arms: tuple[str, ...],
    base_checkpoint: str,
    task_kind: str,
    write_parent_profile: bool = True,
) -> dict:
    """Write SHA256SUMS + non-RECAP profile JSON compatible with local x1_inference."""
    step_dir = Path(step_dir).resolve()
    rel_norm = f'assets/{asset_id}/norm_stats.json'
    required = ['model.safetensors', 'metadata.pt', rel_norm]
    lines = []
    files_info = {}
    for rel in required:
        p = step_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f'Missing required checkpoint file: {p}')
        digest = _sha256_file(p)
        lines.append(f'{digest}  {rel}')
        files_info[rel] = {'bytes': p.stat().st_size, 'sha256': digest}

    (step_dir / 'SHA256SUMS').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    profile = {
        'label': label,
        'config': config_name,
        'asset_id': asset_id,
        'horizon': int(horizon),
        'stage_arms': list(stage_arms),
        'recap': False,
        'advantage_prefix': '',
        'base_checkpoint': base_checkpoint,
        'fp32_master': True,
        'task': task_kind,
    }
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2) + '\n'
    (step_dir / 'recap_profile.json').write_text(profile_text, encoding='utf-8')
    if write_parent_profile:
        (step_dir.parent / 'recap_profile.json').write_text(profile_text, encoding='utf-8')
    return {'step_dir': str(step_dir), 'profile': profile, 'files': files_info}


def _save_checkpoint_sft_fp32(
    raw_model,
    optim: ShardedFP32MasterAdamW,
    global_step: int,
    config,
    is_main: bool,
    use_ddp: bool,
    data_config,
    *,
    save_optimizer_mode: str = 'latest',
    profile_label: str = '倒苏打水 SFT FP32 · 双臂（无主视角几何增强）',
    base_checkpoint: str = 'pi05_base_pytorch',
    task_kind: str = 'soda_water',
    weight_stats: dict | None = None,
) -> None:
    import safetensors.torch
    import torch
    import torch.distributed as dist
    import openpi.shared.normalize as _normalize

    final_ckpt_dir = config.checkpoint_dir / f'{global_step}'
    tmp_ckpt_dir = config.checkpoint_dir / f'tmp_{global_step}'

    if is_main:
        if tmp_ckpt_dir.exists():
            shutil.rmtree(tmp_ckpt_dir)
        tmp_ckpt_dir.mkdir(parents=True, exist_ok=True)
        safetensors.torch.save_model(raw_model, tmp_ckpt_dir / 'model.safetensors')
        metadata = {
            'global_step': global_step,
            'config': dataclasses.asdict(config),
            'timestamp': time.time(),
            'fp32_master': True,
            'world_size': optim.world_size,
            'weight_change_stats': weight_stats or {},
        }
        torch.save(metadata, tmp_ckpt_dir / 'metadata.pt')
        norm_stats = data_config.norm_stats
        if norm_stats is not None and data_config.asset_id is not None:
            _normalize.save(tmp_ckpt_dir / 'assets' / data_config.asset_id, norm_stats)
            _package_sft_checkpoint(
                tmp_ckpt_dir,
                asset_id=data_config.asset_id,
                label=profile_label,
                config_name=config.name,
                horizon=int(config.model.action_horizon),
                stage_arms=('both',),
                base_checkpoint=base_checkpoint,
                task_kind=task_kind,
                write_parent_profile=False,
            )

        # Disk-safe ordering: remove older steps' optimizer shards BEFORE writing the new step's
        # ~43 GB sharded FP32 optimizer so overlay storage never holds two optimizer copies at once.
        # All previous steps' model.safetensors, metadata.pt, assets/, and SHA256SUMS remain intact.
        if save_optimizer_mode == 'latest':
            for prev in config.checkpoint_dir.iterdir():
                if prev.is_dir() and prev.name.isdigit() and int(prev.name) < global_step:
                    for shard in prev.glob('optimizer_rank*.pt'):
                        shard.unlink(missing_ok=True)

    if use_ddp:
        dist.barrier()

    should_save_optim = save_optimizer_mode in ('all', 'latest')
    if should_save_optim:
        torch.save(optim.state_dict(), tmp_ckpt_dir / f'optimizer_rank{optim.rank:02d}.pt')

    if use_ddp:
        dist.barrier()

    if is_main:
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)
        if (final_ckpt_dir / 'recap_profile.json').is_file():
            shutil.copy2(final_ckpt_dir / 'recap_profile.json', config.checkpoint_dir / 'recap_profile.json')
        free_gb = shutil.disk_usage(config.checkpoint_dir).free / 1e9
        logging.info(
            f'Saved SFT FP32-master checkpoint at step {global_step} -> {final_ckpt_dir} '
            f'(save_optimizer={save_optimizer_mode}, disk_free={free_gb:.1f}GB)'
        )

    if use_ddp:
        dist.barrier()


def _load_checkpoint_sft_fp32(
    raw_model,
    optim: ShardedFP32MasterAdamW,
    checkpoint_dir: Path,
    device,
    use_ddp: bool,
) -> int:
    import safetensors.torch
    import torch
    import torch.distributed as dist

    latest_step = _latest_checkpoint_step(checkpoint_dir)
    if latest_step is None:
        raise FileNotFoundError(f'No checkpoints found in {checkpoint_dir}')
    ckpt_dir = checkpoint_dir / f'{latest_step}'
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()

    safetensors.torch.load_model(raw_model, ckpt_dir / 'model.safetensors', device=str(device))
    opt_shard = ckpt_dir / f'optimizer_rank{optim.rank:02d}.pt'
    if not opt_shard.is_file():
        raise FileNotFoundError(f'Missing sharded FP32 optimizer state: {opt_shard}')
    opt_state = torch.load(opt_shard, map_location='cpu', weights_only=False)
    optim.load_state_dict(opt_state)
    del opt_state

    meta = torch.load(ckpt_dir / 'metadata.pt', map_location='cpu', weights_only=False)
    global_step = int(meta.get('global_step', latest_step))
    del meta
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        gc.collect()
    if use_ddp:
        dist.barrier()
    return global_step


def train_sft_fp32(args) -> int:
    import jax
    import safetensors.torch
    import torch
    import torch.distributed as dist
    import tqdm
    import openpi.models.model as _model
    import openpi.models.pi0_config
    import openpi.models_pytorch.pi0_pytorch
    import openpi.training.data_loader as _data

    _init_logging()
    use_ddp, local_rank, device = _setup_ddp()
    world_size = dist.get_world_size() if use_ddp else 1
    rank = dist.get_rank() if use_ddp else 0
    is_main = rank == 0

    train_root = Path(args.train_root).resolve()
    init_ckpt = Path(args.init_ckpt).resolve()
    if args.batch_size % world_size != 0:
        raise ValueError(f'batch_size ({args.batch_size}) must be divisible by world_size ({world_size})')

    config = make_sft_config(
        config_name=args.config_name,
        exp_name=args.exp_name,
        repo_id=args.repo_id,
        init_ckpt=init_ckpt,
        train_root=train_root,
        dimension=args.dimension,
        action_horizon=args.action_horizon,
        steps=args.steps,
        save_interval=args.save_interval,
        batch_size=args.batch_size,
        peak_lr=args.peak_lr,
        decay_lr=args.decay_lr,
        warmup_steps=args.warmup_steps,
        num_workers=args.num_workers,
        log_interval=args.log_interval,
        seed=args.seed,
        task_kind=args.task_kind,
        disable_base_geo_aug=args.disable_base_geo_aug,
        avoid_nested_checkpoint=args.avoid_nested_checkpoint,
        resume=args.resume,
        overwrite=args.overwrite,
    )

    # Verify exact SOP optimizer contract from base config.
    assert (config.optimizer.b1, config.optimizer.b2) == (0.9, 0.95), config.optimizer
    assert config.optimizer.eps == 1e-8, config.optimizer
    assert config.optimizer.weight_decay == 1e-10, config.optimizer
    assert config.optimizer.clip_gradient_norm == 1.0, config.optimizer

    tb_dir = Path(os.environ.get('OPENPI_TENSORBOARD_DIR', str(train_root / 'logs/tensorboard'))) / config.name / config.exp_name
    tb_writer = None
    try:
        torch.manual_seed(config.seed + local_rank)
        np.random.seed(config.seed + local_rank)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(config.seed + local_rank)

        resuming = False
        if config.resume:
            latest_step = _latest_checkpoint_step(config.checkpoint_dir)
            if latest_step is None:
                raise FileNotFoundError(f'No checkpoints to resume in {config.checkpoint_dir}')
            resuming = True
            if is_main:
                logging.info(f'Resuming SFT FP32-master from {config.checkpoint_dir} at step {latest_step}')
        elif config.overwrite and config.checkpoint_dir.exists() and is_main:
            shutil.rmtree(config.checkpoint_dir)
            logging.info(f'Overwriting existing checkpoint directory: {config.checkpoint_dir}')
        elif config.checkpoint_dir.exists() and any(p.name.isdigit() for p in config.checkpoint_dir.iterdir()):
            raise FileExistsError(
                f'Checkpoint directory {config.checkpoint_dir} already contains steps; pass --resume or --overwrite'
            )

        if is_main:
            config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            resolved = {
                'config_name': config.name,
                'exp_name': config.exp_name,
                'repo_id': args.repo_id,
                'task_kind': args.task_kind,
                'init_ckpt': str(init_ckpt),
                'batch_size': config.batch_size,
                'per_gpu_batch_size': config.batch_size // world_size,
                'world_size': world_size,
                'num_train_steps': config.num_train_steps,
                'save_interval': config.save_interval,
                'save_optimizer': args.save_optimizer,
                'action_horizon': config.model.action_horizon,
                'discrete_state_input': config.model.discrete_state_input,
                'precision': config.pytorch_training_precision,
                'optimizer': 'ShardedFP32MasterAdamW',
                'optimizer_params': dataclasses.asdict(config.optimizer),
                'lr_schedule': dataclasses.asdict(config.lr_schedule),
                'disable_base_geo_aug': bool(args.disable_base_geo_aug),
                'avoid_nested_checkpoint': bool(args.avoid_nested_checkpoint),
                'seed': config.seed,
            }
            (config.checkpoint_dir / 'resolved_config.json').write_text(
                json.dumps(resolved, ensure_ascii=False, indent=2) + '\n',
                encoding='utf-8',
            )
            try:
                from torch.utils.tensorboard import SummaryWriter
                tb_dir.mkdir(parents=True, exist_ok=True)
                tb_writer = SummaryWriter(str(tb_dir), flush_secs=10)
            except Exception as exc:
                logging.warning(f'TensorBoard SummaryWriter unavailable: {exc}')

        if use_ddp:
            dist.barrier()

        effective_batch_size = config.batch_size // world_size
        if is_main:
            logging.info(
                f'Using batch size per GPU: {effective_batch_size} '
                f'(global batch_size={config.batch_size} across {world_size} GPUs)'
            )

        loader = _data.create_data_loader(config, framework='pytorch', shuffle=True)
        data_config = loader.data_config()
        torch_loader = loader._data_loader.torch_loader  # noqa: SLF001
        sampler = torch_loader.sampler
        batches_per_epoch = max(1, len(torch_loader))

        model_cfg = config.model
        object.__setattr__(model_cfg, 'dtype', config.pytorch_training_precision)
        raw_model = build_sft_model(
            model_cfg,
            disable_base_geo_aug=args.disable_base_geo_aug,
            avoid_nested_checkpoint=args.avoid_nested_checkpoint,
        ).to(device)
        if hasattr(raw_model, 'gradient_checkpointing_enable'):
            raw_model.gradient_checkpointing_enable()
            enable_gc = True
        else:
            enable_gc = False

        if not resuming:
            model_path = init_ckpt / 'model.safetensors'
            if not model_path.is_file():
                raise FileNotFoundError(f'Base weights not found: {model_path}')
            if is_main:
                logging.info(f'Loading base weights from: {model_path}')
            safetensors.torch.load_model(raw_model, str(model_path), device=str(device))

        if world_size >= 8:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            os.environ['PYTORCH_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

        if use_ddp:
            model = torch.nn.parallel.DistributedDataParallel(
                raw_model,
                device_ids=[device.index] if device.type == 'cuda' else None,
                find_unused_parameters=True,
                gradient_as_bucket_view=True,
                static_graph=world_size >= 8,
            )
        else:
            model = raw_model

        warmup_steps = config.lr_schedule.warmup_steps
        peak_lr = config.lr_schedule.peak_lr
        decay_steps = config.lr_schedule.decay_steps
        end_lr = config.lr_schedule.decay_lr

        optim = ShardedFP32MasterAdamW(
            raw_model.named_parameters(),
            lr=peak_lr,
            betas=(config.optimizer.b1, config.optimizer.b2),
            eps=config.optimizer.eps,
            weight_decay=config.optimizer.weight_decay,
            foreach=False,
            track_weight_changes=True,
        )

        if is_main and torch.cuda.is_available():
            _log_memory(device, 0, 'after_model_and_sharded_fp32_optim')

        global_step = 0
        if resuming:
            global_step = _load_checkpoint_sft_fp32(raw_model, optim, config.checkpoint_dir, device, use_ddp)
            if is_main:
                logging.info(f'Resumed SFT FP32-master training from step {global_step}')

        def lr_schedule(step: int) -> float:
            if step < warmup_steps:
                init_lr = peak_lr / (warmup_steps + 1)
                return float(init_lr + (peak_lr - init_lr) * step / warmup_steps)
            progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
            cos = 0.5 * (1.0 + np.cos(np.pi * progress))
            return float(end_lr + (peak_lr - end_lr) * cos)

        model.train()
        if is_main:
            logging.info(f'Running on: {platform.node()} | world_size={world_size} | optimizer=ShardedFP32MasterAdamW')
            logging.info(
                f'Training config: exp={config.exp_name}, repo={args.repo_id}, '
                f'batch_size={config.batch_size} ({effective_batch_size}/gpu), '
                f'steps={config.num_train_steps}, save_interval={config.save_interval}, '
                f'save_optimizer={args.save_optimizer}, batches_per_epoch={batches_per_epoch}'
            )
            logging.info(
                f'LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, '
                f'decay_steps={decay_steps}, end_lr={end_lr:.2e}'
            )
            logging.info(
                f'Precision: forward/backward={model_cfg.dtype}, master_weights=float32, '
                f'adam_state=float32, gradient_checkpointing={enable_gc}, '
                f'avoid_nested_checkpoint={bool(args.avoid_nested_checkpoint)}, '
                f'disable_base_geo_aug={bool(args.disable_base_geo_aug)}'
            )
            logging.info(f'Rank0 FP32 shard summary: {optim.shard_summary()}')

        pbar = tqdm.tqdm(
            total=config.num_train_steps,
            initial=global_step,
            desc='SFT(FP32)',
            disable=not is_main,
        )
        start_time = time.time()
        infos: list[dict[str, float]] = []
        early_log_steps = {1, 5, 10, 25, 50}
        early_weight_steps = {10, 50, 100}
        epoch = global_step // batches_per_epoch

        while global_step < config.num_train_steps:
            if use_ddp and sampler is not None and hasattr(sampler, 'set_epoch'):
                sampler.set_epoch(epoch)
            epoch += 1

            for raw_batch in torch_loader:
                if global_step >= config.num_train_steps:
                    break

                batch = jax.tree.map(torch.as_tensor, raw_batch)
                observation = _model.Observation.from_dict(batch)
                actions = batch['actions']

                observation = jax.tree.map(lambda x: x.to(device), observation)
                actions = actions.to(torch.float32).to(device)

                cur_lr = lr_schedule(global_step)
                optim.set_lr(cur_lr)

                losses = model(observation, actions)
                if isinstance(losses, (list, tuple)):
                    losses = torch.stack(losses)
                elif not isinstance(losses, torch.Tensor):
                    losses = torch.tensor(losses, device=device, dtype=torch.float32)
                loss = losses.mean()

                loss.backward()

                if global_step < 2 and is_main and torch.cuda.is_available():
                    _log_memory(device, global_step, 'after_backward')

                grad_norm, stepped = optim.step(max_grad_norm=config.optimizer.clip_gradient_norm)
                optim.zero_grad(set_to_none=True)

                if global_step < 2 and is_main and torch.cuda.is_available():
                    _log_memory(device, global_step, 'after_step')

                global_step += 1

                if is_main:
                    if not stepped:
                        logging.warning(f'step={global_step} skipped non-finite grad_norm={grad_norm}')
                    infos.append({
                        'loss': float(loss.item()),
                        'learning_rate': cur_lr,
                        'grad_norm': float(grad_norm),
                    })

                is_save_step = (
                    (global_step % config.save_interval == 0 and global_step > 0)
                    or global_step == config.num_train_steps
                )
                should_check_weights = (
                    global_step in early_weight_steps
                    or global_step % 500 == 0
                    or is_save_step
                )
                weight_stats = optim.weight_change_stats() if should_check_weights else None

                should_log = (
                    global_step in early_log_steps
                    or global_step % config.log_interval == 0
                    or global_step == config.num_train_steps
                )
                if is_main and should_log and infos:
                    elapsed = time.time() - start_time
                    avg_loss = sum(x['loss'] for x in infos) / len(infos)
                    avg_lr = sum(x['learning_rate'] for x in infos) / len(infos)
                    avg_gn = sum(x['grad_norm'] for x in infos) / len(infos)
                    step_s = elapsed / len(infos)
                    w_str = ''
                    if weight_stats:
                        w_str = (
                            f" changed={weight_stats['total_changed_pct']:.2f}%"
                            f"(exp={weight_stats['expert_changed_pct']:.2f}%,vlm={weight_stats['vlm_changed_pct']:.2f}%)"
                        )
                    logging.info(
                        f'step={global_step} loss={avg_loss:.4f} lr={avg_lr:.2e} '
                        f'grad_norm={avg_gn:.3f} time={elapsed:.1f}s ({step_s:.2f}s/it){w_str}'
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar('train/loss', avg_loss, global_step)
                        tb_writer.add_scalar('train/learning_rate', avg_lr, global_step)
                        tb_writer.add_scalar('train/grad_norm', avg_gn, global_step)
                        tb_writer.add_scalar('train/step_time_s', step_s, global_step)
                        if weight_stats:
                            tb_writer.add_scalar('train/weight_changed_pct', weight_stats['total_changed_pct'], global_step)
                            tb_writer.add_scalar('train/expert_changed_pct', weight_stats['expert_changed_pct'], global_step)
                            tb_writer.add_scalar('train/vlm_changed_pct', weight_stats['vlm_changed_pct'], global_step)
                        tb_writer.flush()
                    start_time = time.time()
                    infos = []

                if is_save_step:
                    _save_checkpoint_sft_fp32(
                        raw_model,
                        optim,
                        global_step,
                        config,
                        is_main,
                        use_ddp,
                        data_config,
                        save_optimizer_mode=args.save_optimizer,
                        profile_label=args.profile_label,
                        base_checkpoint=init_ckpt.name,
                        task_kind=args.task_kind,
                        weight_stats=weight_stats,
                    )

                pbar.update(1)

        pbar.close()
        if is_main:
            logging.info(f'Training complete: {config.exp_name} reached step {global_step}.')
    finally:
        if tb_writer is not None:
            tb_writer.close()
        _cleanup_ddp()
    return 0


def parse_args(argv=None):
    default_root = Path(os.environ.get('PI05_TRAIN_ROOT', str(Path.home() / 'pi05_train')))
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)

    p_norms = sub.add_parser('norms', help='Compute H=50 normalization statistics from LeRobot parquet files')
    p_norms.add_argument('--dataset', type=Path, required=True)
    p_norms.add_argument('--repo-id', required=True)
    p_norms.add_argument('--config-name', default='pi05_x1_stage_soda_water')
    p_norms.add_argument('--assets-base-dir', type=Path, default=default_root / 'assets/h50')
    p_norms.add_argument('--action-horizon', type=int, default=50)

    p_train = sub.add_parser('train', help='Run 8-GPU DDP SFT with ZeRO-1 sharded FP32 master AdamW')
    p_train.add_argument('--exp-name', required=True)
    p_train.add_argument('--config-name', default='pi05_x1_stage_soda_water')
    p_train.add_argument('--repo-id', required=True)
    p_train.add_argument('--init-ckpt', type=Path, default=default_root / 'models/pi05_base_pytorch')
    p_train.add_argument('--train-root', type=Path, default=default_root)
    p_train.add_argument('--dimension', type=int, default=14)
    p_train.add_argument('--action-horizon', type=int, default=50)
    p_train.add_argument('--steps', type=int, default=30_000)
    p_train.add_argument('--save-interval', type=int, default=5000)
    p_train.add_argument('--batch-size', type=int, default=256)
    p_train.add_argument('--peak-lr', type=float, default=2.5e-5)
    p_train.add_argument('--decay-lr', type=float, default=2.5e-6)
    p_train.add_argument('--warmup-steps', type=int, default=1000)
    p_train.add_argument('--num-workers', type=int, default=2)
    p_train.add_argument('--log-interval', type=int, default=100)
    p_train.add_argument('--seed', type=int, default=42)
    p_train.add_argument('--save-optimizer', choices=('latest', 'all', 'none'), default='latest')
    p_train.add_argument('--profile-label', default='倒苏打水 SFT FP32 · 双臂（无主视角几何增强）')
    p_train.add_argument('--task-kind', default='soda_water')
    p_train.add_argument(
        '--disable-base-geo-aug',
        action='store_true',
        help='禁用主视角（base_0_rgb）几何增强（随机裁剪/旋转），仅保留色彩增强',
    )
    p_train.add_argument(
        '--avoid-nested-checkpoint',
        action='store_true',
        help='移除 PI0Pytorch.forward 外层冗余 checkpoint 包裹，仅保留逐层 checkpoint（36 次而非 53 次单层前向）',
    )
    p_train.add_argument('--resume', action='store_true')
    p_train.add_argument('--overwrite', action='store_true')

    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    if args.mode == 'norms':
        res = compute_fast_norm_stats(
            args.dataset,
            args.repo_id,
            args.assets_base_dir,
            config_name=args.config_name,
            action_horizon=args.action_horizon,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0
    return train_sft_fp32(args)


if __name__ == '__main__':
    sys.exit(main())
