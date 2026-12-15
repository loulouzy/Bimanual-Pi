"""Serve the trained X1 pi0.5 checkpoint from an existing OpenPI runtime."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import replace
import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import traceback

from .checkpoint import LEGACY, checkpoint_manifest, model_profile

STARTED = time.monotonic()
REQUIRED_MODULES = ('torch', 'jax', 'flax', 'transformers', 'lerobot', 'websockets',
                    'safetensors', 'openpi', 'sentencepiece')


def check_runtime(device):
    """Fail fast with a readable reason before the slow model load."""
    missing = [name for name in REQUIRED_MODULES if importlib.util.find_spec(name) is None]
    if missing:
        raise RuntimeError('缺少模型依赖：' + ', '.join(missing))
    try:
        from transformers.models.siglip import check
        if not check.check_whether_transformers_replace_is_installed_correctly():
            raise RuntimeError('缺少 OpenPI Transformers 补丁')
        import torch
    except ImportError as exc:
        raise RuntimeError('OpenPI 导入失败：' + str(exc)) from exc
    if device.startswith('cuda') and not torch.cuda.is_available():
        raise RuntimeError('所选环境无法使用 CUDA')


def verify_checkpoint(root):
    root = Path(root).resolve()
    profile = model_profile(root)
    source = checkpoint_manifest(root)
    if profile.stage_arms:
        required = {'model.safetensors', 'metadata.pt', f'assets/{profile.asset_id}/norm_stats.json'}
        hashes = {}
        for line in source.read_text().splitlines():
            digest, name = line.split('  ', 1)
            if name not in required or name in hashes:
                raise ValueError('检查点校验清单包含意外文件：' + name)
            hashes[name] = digest
        if hashes.keys() != required:
            raise ValueError('检查点校验清单缺少模型、元数据或归一化统计量')
        manifest = dict(step=int(root.name), files={
            name: dict(bytes=(root / name).stat().st_size, sha256=digest)
            for name, digest in hashes.items()})
    else:
        manifest = json.loads(source.read_text())
    files = manifest['files']
    if 'model.safetensors' not in files or not any(name.endswith('/norm_stats.json') for name in files):
        raise ValueError('检查点缺少模型或归一化统计量')
    for name, spec in files.items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file() or path.stat().st_size != spec['bytes']:
            raise ValueError('检查点文件不完整：' + name)
        digest = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                digest.update(block)
        if digest.hexdigest() != spec['sha256']:
            raise ValueError('检查点 SHA256 不匹配：' + name)
    return manifest


@contextmanager
def device_side_pytorch_load(device):
    """Build the PyTorch model on the target device instead of the CPU.

    Stock ``load_pytorch`` constructs and randomly initialises ~3.6B fp32 parameters on
    the CPU (~24 s) only to overwrite every one of them from safetensors (<1 s). Building
    on the device and loading straight into it takes ~1.4 s and yields identical
    tensors (813/813 equal in dtype, device and value; strict load still checks coverage).
    """
    from openpi.models import model as model_module

    original = model_module.BaseModelConfig.load_pytorch

    def load_pytorch(self, train_config, weight_path):
        import safetensors.torch
        import torch
        from openpi.models_pytorch import pi0_pytorch
        with torch.device(device):
            model = pi0_pytorch.PI0Pytorch(config=train_config.model)
        safetensors.torch.load_model(model, weight_path, device=device)
        return model

    model_module.BaseModelConfig.load_pytorch = load_pytorch
    try:
        yield
    finally:
        model_module.BaseModelConfig.load_pytorch = original


def load_checkpoint(root, device):
    from openpi.training import config as c
    from openpi.policies.policy_config import create_trained_policy
    from x1_training.openpi_adapter import X1TransformFactory

    base = c.get_config('pi05_libero')
    profile = model_profile(root)
    data = c.SimpleDataConfig(repo_id=profile.asset_id,
        base_config=c.DataConfig(prompt_from_task=True, action_sequence_keys=('action',)),
        data_transforms=X1TransformFactory(14))
    # Eager inference avoids first-use graph compilation in the action path.
    cfg = replace(base, name=profile.config, data=data,
                  model=replace(base.model, action_horizon=profile.horizon,
                                discrete_state_input=bool(profile.stage_arms), pytorch_compile_mode=None),
                  policy_metadata=dict(robot_type='quanta_x1', action_mode='absolute',
                                       adapt_to_pi=False, dimension=14))
    with device_side_pytorch_load(device):
        return create_trained_policy(cfg, root, pytorch_device=device)


def warmup_policy(policy, profile=LEGACY):
    """Initialize GPU kernels with synthetic inputs before accepting real observations."""
    import numpy as np
    result = policy.infer(dict(state=np.zeros(14, dtype=np.float32),
        images={name: np.zeros((224, 224, 3), dtype=np.uint8) for name in ('front', 'left', 'right')},
        prompt=warmup_prompt(profile)))
    actions = np.asarray(result['actions'])
    if actions.shape != (profile.horizon, 14) or not np.isfinite(actions).all():
        raise ValueError(f'模型预热未返回有限的 [{profile.horizon}, 14] 动作')


def release_load_memory():
    """Loading builds fp32 weights on the GPU before they are cast down; hand that peak back."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def warmup_prompt(profile):
    if profile.stage_arms:
        from .stage_tracker import StageTracker
        base = StageTracker(arm='both', fps=30, fine=True).prompt()
        if profile.recap and profile.advantage_prefix:
            return profile.advantage_prefix + base
        return base
    return 'Pick up the cloth.'


def warmup_rtc(policy, profile=LEGACY):
    """Touch both RTC paths (inpaint, guided VJP) so the first real request pays no kernel/autograd setup."""
    import numpy as np
    observation = dict(state=np.zeros(14, dtype=np.float32),
                       images={name: np.zeros((224, 224, 3), dtype=np.uint8) for name in ('front', 'left', 'right')},
                       prompt=warmup_prompt(profile))
    first = policy.infer(dict(observation, rtc=dict(session='warmup', request_id=0, k0=0, delay=0, execute=5)))
    for index, method in enumerate(('inpaint', 'guided'), start=1):
        blend = {'blend_steps': 12} if method == 'guided' and profile.stage_arms else {}
        result = policy.infer(dict(observation, rtc=dict(session='warmup', request_id=index, prev_request_id=index - 1,
                                                         k0=5, delay=4, execute=5, method=method, **blend)))
        actions = np.asarray(result['actions'])
        if not result['rtc']['applied'] or actions.shape != (profile.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError(f'RTC 预热失败（{method}）：{result.get("rtc")}')
    if np.asarray(first['actions']).shape != (profile.horizon, 14):
        raise ValueError(f'RTC 预热未返回 [{profile.horizon}, 14] 动作')


def warmup_expo(ranker):
    """Pre-load the EXPO visual/Q ranker and run one synthetic pass so entering grasp_soda_and_cup never stalls."""
    import numpy as np
    obs = dict(
        state=np.zeros(14, dtype=np.float32),
        images={name: np.zeros((224, 224, 3), dtype=np.uint8) for name in ('front', 'right')},
    )
    ranker.rank(obs, np.zeros((4, 50, 14), dtype=np.float32), explore_scale=0.0)


def warmup_bkfs(policy, profile=LEGACY):
    """Warm up BKFS Triton GPU DGN kernels (cup grasp + bimanual pour) so live switching never stalls."""
    import numpy as np
    obs = dict(
        state=np.zeros(14, dtype=np.float32),
        images={name: np.zeros((224, 224, 3), dtype=np.uint8) for name in ('front', 'left', 'right')},
    )
    for stage, prompt in (
        ('grasp_soda_and_cup', '[both arms] grasp the soda water with the left hand and the cup with the right hand'),
        ('pour_soda_water', '[both arms] lift both and pour the soda water into the cup'),
    ):
        res = policy.infer(dict(
            obs,
            prompt=prompt,
            bkfs=dict(mode='bkfs_t05', stage=stage, cup_xyz_m=[0.733, -0.243, 0.194], bimanual_pour=True),
        ))
        actions = np.asarray(res['actions'])
        if actions.shape != (profile.horizon, 14) or not np.isfinite(actions).all():
            raise ValueError(f'BKFS 预热失败（{stage}）：{res.get("bkfs")}')


def wrap_policy(policy, profile=LEGACY):
    from x1_inference.rtc_policy import X1RtcPolicy
    wrapped = X1RtcPolicy(policy)
    warmup_rtc(wrapped, profile)
    return wrapped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--instance-id', default=None)
    parser.add_argument('--num-steps', type=int, default=10, choices=range(1, 51), metavar='N',
                        help='flow-matching Euler steps per chunk (training default 10)')
    args = parser.parse_args()
    root = Path(args.checkpoint).resolve()
    profile = model_profile(root)
    timings = {}

    def stage(name, detail):
        event = dict(stage=name, detail=detail, elapsed_s=round(time.monotonic() - STARTED, 2))
        if timings:
            event['timings'] = dict(timings)
        print('X1_SERVER_STAGE ' + json.dumps(event, ensure_ascii=False), flush=True)

    def timed(name, function, *arguments):
        begin = time.monotonic()
        try:
            return function(*arguments)
        finally:
            timings[name] = round(time.monotonic() - begin, 2)

    try:
        stage('importing', '正在检查模型依赖并导入 OpenPI')
        timed('import', lambda: (check_runtime(args.device), load_modules()))
        stage('loading', '正在加载 OpenPI 模型，同时逐文件校验检查点 SHA256')

        def load_and_verify():
            # Hashing releases the GIL, so it overlaps with the model load. The port
            # opens only after both finish; a hash mismatch always wins over a load error.
            with ThreadPoolExecutor(max_workers=1, thread_name_prefix='verify') as pool:
                verification = pool.submit(timed, 'verify', verify_checkpoint, root)
                try:
                    loaded = timed('load', load_checkpoint, root, args.device)
                except BaseException as load_error:
                    verification.result()  # raises the integrity error first when there is one
                    raise load_error
                return loaded, verification.result()

        policy, manifest = load_and_verify()
        release_load_memory()
        if args.num_steps != 10:
            policy._sample_kwargs = dict(policy._sample_kwargs, num_steps=args.num_steps)  # noqa: SLF001
        stage('warming', '模型已加载且校验通过，正在预热推理（不连接机器人）')
        warmup_args = (profile,) if profile.stage_arms else ()
        timed('warmup', warmup_policy, policy, *warmup_args)
        policy = timed('rtc', wrap_policy, policy, *warmup_args)
        try:
            from x1_probes.bkfs_runtime import BkfsRuntime
            policy.bkfs_runtime = BkfsRuntime(root, args.device)
            timed('bkfs', warmup_bkfs, policy, profile)
        except Exception:
            traceback.print_exc()
        paired_expo_dir = root / 'expo'
        legacy_expo_dir = Path(__file__).resolve().parents[1] / 'outputs/expo_ft_assessment/offline_model'
        if all((paired_expo_dir / name).is_file() for name in ('resnet18.pth', 'editor.pt')):
            expo_dir = paired_expo_dir
            expo_expected_ckpt = '/'.join(root.parts[-2:])
            expo_available = True
        elif root.parts[-2:] == ('x1_stage_soda_water', '30000') and all(
            (legacy_expo_dir / name).is_file() for name in ('resnet18.pth', 'editor.pt')
        ):
            expo_dir = legacy_expo_dir
            expo_expected_ckpt = 'x1_stage_soda_water/30000'
            expo_available = True
        else:
            expo_dir = legacy_expo_dir
            expo_expected_ckpt = None
            expo_available = False
        if expo_available:
            # Pre-warm during server startup so enabling expo_live never stalls on the first grasp chunk,
            # while LazyRanker still hot-reloads whenever editor.pt is updated online.
            from .expo.ranking import LazyRanker
            policy.expo_ranker = LazyRanker(expo_dir, args.device, expected_checkpoint=expo_expected_ckpt)
            try:
                timed('expo', warmup_expo, policy.expo_ranker)
            except Exception:
                traceback.print_exc()
        release_load_memory()  # the guided warm-up leaves autograd workspace behind
    except Exception as exc:
        traceback.print_exc()
        stage('error', f'{type(exc).__name__}: {exc}'[:400])
        sys.exit(1)
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    metadata = dict(robot_type='quanta_x1', action_mode='absolute', dimension=14,
                    adapt_to_pi=False, checkpoint=str(root), step=manifest.get('step'),
                    checkpoint_files=manifest['files'],
                    fps=30, action_horizon=profile.horizon, stage_arms=list(profile.stage_arms),
                    recap=bool(profile.recap), advantage_prefix=profile.advantage_prefix,
                    units='joints=rad, gripper=0..1',
                    server_instance=args.instance_id, num_steps=args.num_steps, expo_samples=[4, 8],
                    expo_preview=expo_available, rtc=policy.rtc_metadata(),
                    bkfs=(policy.bkfs_metadata() if hasattr(policy, 'bkfs_metadata') else {'supported': False}))
    total = time.monotonic() - STARTED
    breakdown = ' / '.join(f'{label} {timings[key]:.1f}' for key, label in
                           (('import', '导入'), ('load', '加载'), ('verify', '校验·并行'), ('warmup', '预热'),
                            ('rtc', 'RTC预热'), ('bkfs', 'BKFS预热'), ('expo', 'EXPO预热'))
                           if key in timings)
    stage('ready', f'模型已加载，正在监听 ws://{args.host}:{args.port} · 冷启动 {total:.1f} s（{breakdown}）')
    WebsocketPolicyServer(policy, host=args.host, port=args.port, metadata=metadata).serve_forever()


def load_modules():
    """Import everything the load path needs once, so its cost is attributed to import."""
    from openpi.training import config  # noqa: F401
    from openpi.policies.policy_config import create_trained_policy  # noqa: F401
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer  # noqa: F401
    from x1_training.openpi_adapter import X1TransformFactory  # noqa: F401


if __name__ == '__main__':
    main()
