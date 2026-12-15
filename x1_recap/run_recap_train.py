"""Stage 4 (remote): Compute fast parquet norm_stats, launch stock OpenPI train_pytorch.py, and package checkpoints.

Modes:
    1) Fast parquet norm stats (matches remote compute_x1_norms_stage.py, finishes in < 5 s):
        python -m x1_recap.run_recap_train norms \
            --dataset $PI05_TRAIN_ROOT/data/lerobot_x1_recap_round1_train \
            --repo-id local/x1_recap_round1_train \
            --assets-base-dir $PI05_TRAIN_ROOT/assets/h50

    2) Distributed 8-GPU RECAP pi0.5 fine-tuning (warm-started from Stage B 30k):
        torchrun --standalone --nnodes=1 --nproc_per_node=8 -m x1_recap.run_recap_train train \
            pi05_x1_recap_r1 --exp-name x1_recap_round1

    3) Package a trained step checkpoint with SHA256SUMS + recap_profile.json for local x1_inference:
        python -m x1_recap.run_recap_train package \
            --step-dir $PI05_TRAIN_ROOT/checkpoints/pi05_x1_recap_r1/x1_recap_round1/10000 \
            --asset-id local/x1_recap_round1_train \
            --label "RECAP R1 · 双臂"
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
import re
import runpy
import shutil
import sys
import time

import numpy as np
import pyarrow.parquet as pq

from .fp32_master_optim import ShardedFP32MasterAdamW
from .openpi_recap_adapter import X1RecapTransformFactory
from .returns import ADV_POS_PREFIX

DEFAULT_ROOT = Path(os.environ.get('PI05_TRAIN_ROOT', str(Path.home() / 'pi05_train')))
DEFAULT_REPO_ID = os.environ.get('X1_RECAP_REPO_ID', 'local/x1_recap_round1_train')
DEFAULT_DATA_DIR = Path(os.environ.get('X1_RECAP_DATA_DIR', str(DEFAULT_ROOT / 'data/lerobot_x1_recap_round1_train')))
DEFAULT_INIT_CKPT = Path(os.environ.get(
    'X1_RECAP_INIT_CKPT',
    str(DEFAULT_ROOT / 'checkpoints/pi05_x1_stage_soda_water/x1_stage_soda_water/30000'),
))
DEFAULT_OPENPI_SCRIPTS = Path(os.environ.get('OPENPI_CODE_DIR', str(DEFAULT_ROOT / 'code/openpi'))) / 'scripts'


def make_recap_config(
    name: str = 'pi05_x1_recap_r1',
    *,
    repo_id: str | None = None,
    advantage_lookup_path: str | None = None,
    init_checkpoint: str | None = None,
    steps: int | None = None,
    save_interval: int | None = None,
    batch_size: int | None = None,
    peak_lr: float | None = None,
    decay_lr: float | None = None,
    warmup_steps: int | None = None,
    uncond_prob: float | None = None,
    num_workers: int | None = None,
    assets_base_dir: str | None = None,
    checkpoint_base_dir: str | None = None,
):
    """Build an OpenPI TrainConfig for RECAP advantage-conditioned pi0.5 fine-tuning."""
    from openpi.training import config as c

    repo_id = repo_id or os.environ.get('X1_RECAP_REPO_ID', DEFAULT_REPO_ID)
    data_dir = Path(os.environ.get('X1_RECAP_DATA_DIR', str(DEFAULT_DATA_DIR)))
    adv_lookup = advantage_lookup_path or os.environ.get(
        'X1_RECAP_ADV_LOOKUP', str(data_dir / 'recap_advantage_lookup.npy')
    )
    init_ckpt = init_checkpoint or os.environ.get('X1_RECAP_INIT_CKPT', str(DEFAULT_INIT_CKPT))
    steps = int(steps if steps is not None else os.environ.get('X1_RECAP_STEPS', '10000'))
    save_interval = int(save_interval if save_interval is not None else os.environ.get('X1_RECAP_SAVE_INTERVAL', '5000'))
    batch_size = int(batch_size if batch_size is not None else os.environ.get('X1_RECAP_BATCH_SIZE', '256'))
    peak_lr = float(peak_lr if peak_lr is not None else os.environ.get('X1_RECAP_PEAK_LR', '1.5e-5'))
    decay_lr = float(decay_lr if decay_lr is not None else os.environ.get('X1_RECAP_DECAY_LR', '1.5e-6'))
    warmup_steps = int(warmup_steps if warmup_steps is not None else os.environ.get('X1_RECAP_WARMUP_STEPS', '500'))
    uncond_prob = float(uncond_prob if uncond_prob is not None else os.environ.get('X1_RECAP_UNCOND_PROB', '0.10'))
    num_workers = int(num_workers if num_workers is not None else os.environ.get('X1_RECAP_NUM_WORKERS', '2'))
    assets_base_dir = assets_base_dir or str(DEFAULT_ROOT / 'assets/h50')
    checkpoint_base_dir = checkpoint_base_dir or str(DEFAULT_ROOT / 'checkpoints')

    base = c.get_config('pi05_libero')
    data = c.SimpleDataConfig(
        repo_id=repo_id,
        base_config=c.DataConfig(prompt_from_task=True, action_sequence_keys=('action',)),
        data_transforms=X1RecapTransformFactory(
            dimension=14,
            advantage_lookup_path=str(adv_lookup),
            uncond_prob=uncond_prob,
        ),
    )
    return replace(
        base,
        name=name,
        data=data,
        model=replace(base.model, action_horizon=50, discrete_state_input=True),
        batch_size=batch_size,
        num_train_steps=steps,
        save_interval=save_interval,
        num_workers=num_workers,
        log_interval=100,
        wandb_enabled=False,
        lr_schedule=replace(
            base.lr_schedule,
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            decay_steps=steps,
            decay_lr=decay_lr,
        ),
        pytorch_weight_path=str(init_ckpt),
        assets_base_dir=str(assets_base_dir),
        checkpoint_base_dir=str(checkpoint_base_dir),
        policy_metadata={
            'robot_type': 'quanta_x1',
            'action_mode': 'absolute',
            'adapt_to_pi': False,
            'dimension': 14,
            'recap': True,
            'advantage_prefix': ADV_POS_PREFIX,
            'uncond_prob': uncond_prob,
            'init_checkpoint': str(init_ckpt),
            'fp32_master': os.environ.get('X1_RECAP_FP32_MASTER', '1') not in ('0', 'false', 'False'),
            'suboptimal_mode': os.environ.get('X1_RECAP_SUBOPTIMAL_MODE', 'always_negative'),
        },
    )


def register_recap_configs():
    from openpi.training import config as c
    c._CONFIGS_DICT['pi05_x1_recap_r1'] = make_recap_config('pi05_x1_recap_r1')


def compute_fast_norm_stats(
    dataset_dir: Path,
    repo_id: str,
    assets_base_dir: Path,
    *,
    config_name: str = 'pi05_x1_recap_r1',
    action_horizon: int = 50,
) -> dict:
    """Fast parquet-only OpenPI RunningStats matching remote `compute_x1_norms_stage.py`."""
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
            f"Parquet 帧/集数与 info.json 不一致: ({frames}, {episodes}) vs "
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


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def package_checkpoint_manifest(
    step_dir: Path,
    *,
    asset_id: str,
    label: str = 'RECAP R1 · 双臂',
    config_name: str = 'pi05_x1_recap_r1',
    horizon: int = 50,
    stage_arms: tuple[str, ...] = ('both',),
    base_checkpoint: str = 'x1_stage_soda_water/30000',
    assets_source: Path | None = None,
    extra_profile: dict | None = None,
) -> dict:
    """Write `SHA256SUMS` + `recap_profile.json` so local `x1_inference` loads & auto-enables RECAP."""
    step_dir = Path(step_dir).resolve()
    rel_norm = f'assets/{asset_id}/norm_stats.json'
    norm_dst = step_dir / rel_norm
    if not norm_dst.is_file() and assets_source is not None:
        src = Path(assets_source)
        if src.is_dir():
            src = src / 'norm_stats.json'
        if src.is_file():
            norm_dst.parent.mkdir(parents=True, exist_ok=True)
            norm_dst.write_bytes(src.read_bytes())

    required = ['model.safetensors', 'metadata.pt', rel_norm]
    lines = []
    files_info = {}
    for rel in required:
        p = step_dir / rel
        if not p.is_file():
            raise FileNotFoundError(f'打包检查点缺少必需文件：{p}')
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
        'recap': True,
        'advantage_prefix': ADV_POS_PREFIX,
        'base_checkpoint': base_checkpoint,
    }
    if extra_profile:
        profile.update(extra_profile)
    # Write to both parent family dir (used by x1_inference discovery) and step dir (self-contained fallback)
    profile_text = json.dumps(profile, ensure_ascii=False, indent=2) + '\n'
    (step_dir / 'recap_profile.json').write_text(profile_text, encoding='utf-8')
    (step_dir.parent / 'recap_profile.json').write_text(profile_text, encoding='utf-8')
    return {'step_dir': str(step_dir), 'profile': profile, 'files': files_info}


_POLICY_LOG_RE = re.compile(
    r'step=(\d+)\s+loss=([0-9eE.+\-]+)\s+lr=([0-9eE.+\-]+)'
    r'(?:\s+grad_norm=([0-9eE.+\-]+))?(?:\s+time=([0-9eE.+\-]+)s)?'
)


def _parse_policy_log_metrics(message: str) -> tuple[int, dict[str, float]] | None:
    """Parse stock OpenPI train_pytorch.py step log lines into `(step, scalars)`."""
    m = _POLICY_LOG_RE.search(message)
    if not m:
        return None
    step = int(m.group(1))
    scalars = {'loss': float(m.group(2)), 'learning_rate': float(m.group(3))}
    if m.group(4) is not None:
        scalars['grad_norm'] = float(m.group(4))
    if m.group(5) is not None:
        scalars['interval_time_s'] = float(m.group(5))
    return step, scalars


class _PolicyTensorBoardHandler(logging.Handler):
    """Non-invasive TensorBoard scalar logger for stock OpenPI train_pytorch.py (rank 0 only)."""

    def __init__(self, log_dir: Path):
        super().__init__(level=logging.INFO)
        from torch.utils.tensorboard import SummaryWriter
        log_dir.mkdir(parents=True, exist_ok=True)
        self.writer = SummaryWriter(str(log_dir), flush_secs=10)

    def emit(self, record: logging.LogRecord):
        try:
            parsed = _parse_policy_log_metrics(record.getMessage())
            if parsed is None:
                return
            step, scalars = parsed
            for name, val in scalars.items():
                self.writer.add_scalar('train/' + name, val, step)
            self.writer.flush()
        except Exception:
            pass

    def close(self):
        try:
            self.writer.close()
        finally:
            super().close()


def _extract_cli_arg(argv: list[str], flag: str, default: str) -> str:
    for i, tok in enumerate(argv):
        if tok == flag and i + 1 < len(argv):
            return argv[i + 1]
        if tok.startswith(flag + '='):
            return tok.split('=', 1)[1]
    return default


def _init_train_logging() -> None:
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
        if os.environ.get('TORCH_DISTRIBUTED_DEBUG') is None:
            os.environ['TORCH_DISTRIBUTED_DEBUG'] = 'INFO'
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


def _log_memory_usage(device, step: int, phase: str) -> None:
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


def _latest_checkpoint_step(checkpoint_dir: Path) -> int | None:
    if not checkpoint_dir.exists():
        return None
    steps = [
        int(d.name)
        for d in checkpoint_dir.iterdir()
        if d.is_dir() and d.name.isdigit() and not d.name.startswith('tmp_')
    ]
    return max(steps) if steps else None


def _save_checkpoint_fp32(
    raw_model,
    optim: ShardedFP32MasterAdamW,
    global_step: int,
    config,
    is_main: bool,
    use_ddp: bool,
    data_config,
    *,
    save_optimizer_mode: str = 'latest',
    profile_label: str = 'RECAP R1 FP32 · 双臂',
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
    if use_ddp:
        dist.barrier()

    if is_main:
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

    should_save_optim = (
        save_optimizer_mode == 'all'
        or (save_optimizer_mode == 'latest' and global_step < config.num_train_steps)
    )
    if should_save_optim:
        torch.save(optim.state_dict(), tmp_ckpt_dir / f'optimizer_rank{optim.rank:02d}.pt')

    if use_ddp:
        dist.barrier()

    if is_main:
        if final_ckpt_dir.exists():
            shutil.rmtree(final_ckpt_dir)
        tmp_ckpt_dir.rename(final_ckpt_dir)
        logging.info(f'Saved FP32-master checkpoint at step {global_step} -> {final_ckpt_dir}')

        if data_config.asset_id is not None:
            try:
                package_checkpoint_manifest(
                    final_ckpt_dir,
                    asset_id=data_config.asset_id,
                    label=profile_label,
                    config_name=config.name,
                    horizon=int(config.model.action_horizon),
                    extra_profile={
                        'fp32_master': True,
                        'suboptimal_mode': os.environ.get('X1_RECAP_SUBOPTIMAL_MODE', 'always_negative'),
                    },
                )
                logging.info(f'Packaged checkpoint manifest at {final_ckpt_dir}')
            except Exception as e:
                logging.warning(f'Auto-packaging checkpoint failed (will retry at Stage 4c): {e}')

        if save_optimizer_mode == 'latest':
            for prev in config.checkpoint_dir.iterdir():
                if prev.is_dir() and prev.name.isdigit() and int(prev.name) < global_step:
                    for shard in prev.glob('optimizer_rank*.pt'):
                        shard.unlink(missing_ok=True)

    if use_ddp:
        dist.barrier()


def _load_checkpoint_fp32(raw_model, optim: ShardedFP32MasterAdamW, checkpoint_dir: Path, device, use_ddp: bool) -> int:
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


def train_fp32_master_loop(
    config,
    *,
    tb_dir: Path | None = None,
    save_optimizer_mode: str = 'latest',
    profile_label: str = 'RECAP R1 FP32 · 双臂',
) -> None:
    """8-GPU DDP bf16 forward/backward + ZeRO-1 sharded FP32 master weights AdamW training loop."""
    import jax
    import safetensors.torch
    import torch
    import torch.distributed as dist
    import tqdm
    import openpi.models.pi0_config
    import openpi.models_pytorch.pi0_pytorch
    import openpi.training.data_loader as _data

    _init_train_logging()
    use_ddp, local_rank, device = _setup_ddp()
    world_size = dist.get_world_size() if use_ddp else 1
    rank = dist.get_rank() if use_ddp else 0
    is_main = rank == 0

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
                raise FileNotFoundError(f'No valid checkpoints found in {config.checkpoint_dir} for resume')
            resuming = True
            if is_main:
                logging.info(f'Resuming FP32-master training from {config.checkpoint_dir} at step {latest_step}')
        elif config.overwrite and config.checkpoint_dir.exists() and is_main:
            shutil.rmtree(config.checkpoint_dir)
            logging.info(f'Overwriting checkpoint directory: {config.checkpoint_dir}')

        if is_main:
            config.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            if tb_dir is not None:
                try:
                    from torch.utils.tensorboard import SummaryWriter
                    tb_dir.mkdir(parents=True, exist_ok=True)
                    tb_writer = SummaryWriter(str(tb_dir), flush_secs=10)
                except Exception as e:
                    logging.warning(f'TensorBoard SummaryWriter unavailable: {e}')
        if use_ddp:
            dist.barrier()

        effective_batch_size = config.batch_size // world_size
        if is_main:
            logging.info(
                f'Using batch size per GPU: {effective_batch_size} '
                f'(total batch size across {world_size} GPUs: {config.batch_size})'
            )

        loader = _data.create_data_loader(config, framework='pytorch', shuffle=True)
        data_config = loader.data_config()

        if not isinstance(config.model, openpi.models.pi0_config.Pi0Config):
            model_cfg = openpi.models.pi0_config.Pi0Config(
                dtype=config.pytorch_training_precision,
                action_dim=config.model.action_dim,
                action_horizon=config.model.action_horizon,
                max_token_len=config.model.max_token_len,
                paligemma_variant=getattr(config.model, 'paligemma_variant', 'gemma_2b'),
                action_expert_variant=getattr(config.model, 'action_expert_variant', 'gemma_300m'),
                pi05=getattr(config.model, 'pi05', False),
            )
        else:
            model_cfg = config.model
            object.__setattr__(model_cfg, 'dtype', config.pytorch_training_precision)

        raw_model = openpi.models_pytorch.pi0_pytorch.PI0Pytorch(model_cfg).to(device)
        if hasattr(raw_model, 'gradient_checkpointing_enable'):
            raw_model.gradient_checkpointing_enable()
            enable_gc = True
        else:
            enable_gc = False

        if not resuming and config.pytorch_weight_path is not None:
            model_path = os.path.join(config.pytorch_weight_path, 'model.safetensors')
            if is_main:
                logging.info(f'Loading initial weights from: {model_path}')
            safetensors.torch.load_model(raw_model, model_path, device=str(device))

        if world_size >= 8:
            torch.backends.cudnn.benchmark = True
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            os.environ['PYTORCH_CUDA_ALLOC_CONF'] = 'max_split_size_mb:128,expandable_segments:True'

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
            _log_memory_usage(device, 0, 'after_model_and_sharded_fp32_optim')

        global_step = 0
        if resuming:
            global_step = _load_checkpoint_fp32(raw_model, optim, config.checkpoint_dir, device, use_ddp)
            if is_main:
                logging.info(f'Resumed FP32-master training from step {global_step}')

        def lr_schedule(step: int) -> float:
            if step < warmup_steps:
                init_lr = peak_lr / (warmup_steps + 1)
                return init_lr + (peak_lr - init_lr) * step / warmup_steps
            progress = min(1.0, (step - warmup_steps) / max(1, decay_steps - warmup_steps))
            cos = 0.5 * (1.0 + np.cos(np.pi * progress))
            return float(end_lr + (peak_lr - end_lr) * cos)

        model.train()
        if is_main:
            logging.info(f'Running on: {platform.node()} | world_size={world_size} | optimizer=ShardedFP32MasterAdamW')
            logging.info(
                f'Training config: batch_size={config.batch_size}, per_gpu={effective_batch_size}, '
                f'num_train_steps={config.num_train_steps}, save_interval={config.save_interval}, '
                f'save_optimizer={save_optimizer_mode}'
            )
            logging.info(
                f'LR schedule: warmup={warmup_steps}, peak_lr={peak_lr:.2e}, decay_steps={decay_steps}, end_lr={end_lr:.2e}'
            )
            logging.info(
                f'Precision: forward/backward={model_cfg.dtype}, master_weights=float32, adam_state=float32, '
                f'gradient_checkpointing={enable_gc}, suboptimal_mode={os.environ.get("X1_RECAP_SUBOPTIMAL_MODE", "always_negative")}'
            )
            logging.info(f'Rank0 FP32 shard summary: {optim.shard_summary()}')

        pbar = (
            tqdm.tqdm(total=config.num_train_steps, initial=global_step, desc='Training(FP32)', disable=not is_main)
            if is_main
            else None
        )

        start_time = time.time()
        infos: list[dict[str, float]] = []
        early_log_steps = {1, 5, 10, 25, 50}
        early_weight_steps = {10, 25, 100}

        while global_step < config.num_train_steps:
            if use_ddp and hasattr(loader, 'set_epoch'):
                loader_len = max(1, len(loader)) if hasattr(loader, '__len__') else 1
                loader.set_epoch(global_step // loader_len)

            for observation, actions in loader:
                if global_step >= config.num_train_steps:
                    break

                observation = jax.tree.map(lambda x: x.to(device), observation)
                actions = actions.to(torch.float32).to(device)

                cur_lr = lr_schedule(global_step)
                optim.set_lr(cur_lr)

                losses = model(observation, actions)
                if isinstance(losses, list | tuple):
                    losses = torch.stack(losses)
                elif not isinstance(losses, torch.Tensor):
                    losses = torch.tensor(losses, device=device, dtype=torch.float32)
                loss = losses.mean()

                loss.backward()

                if global_step < 5 and is_main and torch.cuda.is_available():
                    _log_memory_usage(device, global_step, 'after_backward')

                grad_norm, stepped = optim.step(max_grad_norm=config.optimizer.clip_gradient_norm)
                optim.zero_grad(set_to_none=True)

                if global_step < 3 and is_main and torch.cuda.is_available():
                    _log_memory_usage(device, global_step, 'after_step')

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
                        tb_writer.add_scalar('train/skipped_steps', optim.skipped_steps, global_step)
                        if weight_stats:
                            tb_writer.add_scalar('train/weight_changed_pct', weight_stats['total_changed_pct'], global_step)
                            tb_writer.add_scalar('train/expert_changed_pct', weight_stats['expert_changed_pct'], global_step)
                            tb_writer.add_scalar('train/vlm_changed_pct', weight_stats['vlm_changed_pct'], global_step)
                        tb_writer.flush()
                    start_time = time.time()
                    infos = []
                elif is_main and weight_stats:
                    logging.info(
                        f"step={global_step} weight_changed={weight_stats['total_changed_pct']:.2f}% "
                        f"(expert={weight_stats['expert_changed_pct']:.2f}%, vlm={weight_stats['vlm_changed_pct']:.2f}%)"
                    )
                    if tb_writer is not None:
                        tb_writer.add_scalar('train/weight_changed_pct', weight_stats['total_changed_pct'], global_step)
                        tb_writer.add_scalar('train/expert_changed_pct', weight_stats['expert_changed_pct'], global_step)
                        tb_writer.add_scalar('train/vlm_changed_pct', weight_stats['vlm_changed_pct'], global_step)
                        tb_writer.flush()

                if is_save_step:
                    _save_checkpoint_fp32(
                        raw_model,
                        optim,
                        global_step,
                        config,
                        is_main,
                        use_ddp,
                        data_config,
                        save_optimizer_mode=save_optimizer_mode,
                        profile_label=profile_label,
                        weight_stats=weight_stats,
                    )

                if pbar is not None:
                    pbar.update(1)
                    pbar.set_postfix({'loss': f'{loss.item():.4f}', 'lr': f'{cur_lr:.2e}', 'step': global_step})

        if pbar is not None:
            pbar.close()
    finally:
        if tb_writer is not None:
            tb_writer.close()
        _cleanup_ddp()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ('norms', 'train', 'package'):
        raise SystemExit(
            'Usage:\n'
            '  python -m x1_recap.run_recap_train norms --dataset DIR --repo-id ID --assets-base-dir DIR\n'
            '  torchrun ... -m x1_recap.run_recap_train train pi05_x1_recap_r1 --exp-name NAME [flags...]\n'
            '  python -m x1_recap.run_recap_train package --step-dir DIR --asset-id ID [--label LABEL]'
        )
    mode = argv.pop(0)

    if mode == 'norms':
        p = argparse.ArgumentParser()
        p.add_argument('--dataset', type=Path, required=True)
        p.add_argument('--repo-id', default=DEFAULT_REPO_ID)
        p.add_argument('--config-name', default='pi05_x1_recap_r1')
        p.add_argument('--assets-base-dir', type=Path, default=DEFAULT_ROOT / 'assets/h50')
        p.add_argument('--action-horizon', type=int, default=50)
        args = p.parse_args(argv)
        res = compute_fast_norm_stats(
            args.dataset, args.repo_id, args.assets_base_dir,
            config_name=args.config_name, action_horizon=args.action_horizon,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0

    if mode == 'package':
        p = argparse.ArgumentParser()
        p.add_argument('--step-dir', type=Path, required=True)
        p.add_argument('--asset-id', default=DEFAULT_REPO_ID)
        p.add_argument('--label', default='RECAP R1 · 双臂')
        p.add_argument('--config-name', default='pi05_x1_recap_r1')
        p.add_argument('--horizon', type=int, default=50)
        p.add_argument('--assets-source', type=Path, default=None)
        args = p.parse_args(argv)
        res = package_checkpoint_manifest(
            args.step_dir, asset_id=args.asset_id, label=args.label,
            config_name=args.config_name, horizon=args.horizon, assets_source=args.assets_source,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2), flush=True)
        return 0

    # mode == 'train'
    register_recap_configs()
    use_fp32_master = os.environ.get('X1_RECAP_FP32_MASTER', '1') not in ('0', 'false', 'False')
    cfg_name = argv[0] if argv and not argv[0].startswith('-') else 'pi05_x1_recap_r1'
    exp_name = _extract_cli_arg(argv, '--exp-name', 'default')
    tb_root = Path(os.environ.get('OPENPI_TENSORBOARD_DIR', str(DEFAULT_ROOT / 'logs/tensorboard')))

    if use_fp32_master:
        from openpi.training import config as _openpi_cfg

        sys.argv = ['train_fp32_master', *argv]
        cfg = _openpi_cfg.cli()
        train_fp32_master_loop(
            cfg,
            tb_dir=tb_root / cfg_name / exp_name,
            save_optimizer_mode=os.environ.get('X1_RECAP_SAVE_OPTIMIZER', 'latest'),
            profile_label=os.environ.get('X1_RECAP_PROFILE_LABEL', 'RECAP R1 FP32 · 双臂'),
        )
        return 0

    script = DEFAULT_OPENPI_SCRIPTS / 'train_pytorch.py'
    if not script.is_file():
        raise FileNotFoundError(f'找不到 OpenPI train_pytorch.py：{script}')

    tb_handler = None
    if int(os.environ.get('RANK', '0')) == 0:
        try:
            root_logger = logging.getLogger()
            # Keep a StreamHandler at index 0 so OpenPI's init_logging() still formats console logs.
            if not root_logger.handlers:
                root_logger.addHandler(logging.StreamHandler())
            tb_handler = _PolicyTensorBoardHandler(tb_root / cfg_name / exp_name)
            root_logger.addHandler(tb_handler)
        except Exception:
            tb_handler = None

    sys.argv = [str(script), *argv]
    try:
        runpy.run_path(str(script), run_name='__main__')
    finally:
        if tb_handler is not None:
            logging.getLogger().removeHandler(tb_handler)
            tb_handler.close()
    return 0


if __name__ == '__main__':
    sys.exit(main())
