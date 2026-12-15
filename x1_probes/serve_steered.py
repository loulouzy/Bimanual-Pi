"""Drop-in live WebSocket inference server wrapper adding RTC-compatible BKFS Kinematic Flow Steering.

Compatible with existing `x1_inference` GUI/controller! Attaches `BkfsRuntime` directly onto
`X1RtcPolicy` so requests carrying either `bkfs` (canonical GUI protocol) or legacy `steering`
run pure-GPU Triton BKFS with exact RTC prefix compatibility (`0.0000 rad` seam), while requests
without steering fall through bit-identically to the stock `X1RtcPolicy` path.
"""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

from .bkfs_runtime import BkfsRuntime, DEFAULT_NOMINAL_CUP_XYZ_M
from .flow_steering import DEFAULT_POUR_REL_OFFSET_M


class SteeredRtcAdapter:
    """Drop-in `infer`/`metadata` policy bridging legacy `steering` dicts onto native `X1RtcPolicy` BKFS."""

    def __init__(
        self,
        base_policy,
        ckpt_dir: Path,
        *,
        default_cup_xyz: tuple[float, float, float] | None = None,
        enable_pour_steering: bool = False,
        default_mode: str = 'bkfs_t05',
        handoff_enabled: bool = False,
    ):
        self.base_policy = base_policy
        if getattr(base_policy, 'bkfs_runtime', None) is None:
            model = getattr(base_policy, '_model', None)
            device = next(model.parameters()).device if model is not None else 'cuda'
            base_policy.bkfs_runtime = BkfsRuntime(ckpt_dir, device)
        self.default_cup_xyz = default_cup_xyz
        self.enable_pour_steering = bool(enable_pour_steering)
        self.default_mode = str(default_mode)
        self.handoff_enabled = bool(handoff_enabled)

    @property
    def metadata(self) -> dict:
        meta = dict(self.base_policy.metadata)
        meta['probe2_steering'] = True
        meta['bkfs'] = self.base_policy.bkfs_metadata()
        return meta

    def infer(self, obs: dict) -> dict:
        payload = dict(obs)
        raw_legacy = payload.pop('steering', None)
        if 'bkfs' not in payload:
            if isinstance(raw_legacy, dict) and raw_legacy.get('mode', 'none') != 'none':
                legacy_mode = raw_legacy['mode']
                payload['bkfs'] = {
                    'mode': raw_legacy.get('bkfs_mode', self.default_mode),
                    'stage_mode': legacy_mode,
                    'cup_xyz_m': raw_legacy.get('cup_xyz_m', self.default_cup_xyz),
                    'pour_rel_xyz_m': raw_legacy.get(
                        'pour_rel_xyz_m', [float(v) for v in DEFAULT_POUR_REL_OFFSET_M]
                    ),
                    'bimanual_pour': legacy_mode == 'bimanual_pour_relative',
                    'standoff': bool(raw_legacy.get('standoff', True)),
                    'handoff': bool(raw_legacy.get('handoff_enabled', self.handoff_enabled)),
                    'step_gain': float(raw_legacy.get('step_gain', 1.0)),
                }
            elif self.default_cup_xyz is not None or self.enable_pour_steering:
                payload['bkfs'] = {
                    'mode': self.default_mode,
                    'cup_xyz_m': list(self.default_cup_xyz or DEFAULT_NOMINAL_CUP_XYZ_M),
                    'bimanual_pour': self.enable_pour_steering,
                    'standoff': True,
                    'handoff': self.handoff_enabled,
                }
        result = self.base_policy.infer(payload)
        if 'bkfs' in result and 'probe2_steering' not in result:
            result['probe2_steering'] = result['bkfs']
        return result


def main():
    p = argparse.ArgumentParser(description='Serve X1 pi0.5 with RTC-compatible BKFS Kinematic Flow Steering')
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--host', default='127.0.0.1')
    p.add_argument('--port', type=int, default=8000)
    p.add_argument('--device', default='cuda')
    p.add_argument('--mode', default='bkfs_t05', choices=('bkfs_t05', 'bkfs_full10', 'posthoc_fullconv'))
    p.add_argument('--cup-xyz', type=float, nargs=3, default=None, metavar=('X', 'Y', 'Z'),
                   help='Optional fixed cup 3D position in lift_link (meters) for live grasp_soda_and_cup steering')
    p.add_argument('--enable-pour-steering', action='store_true')
    p.add_argument('--handoff', action='store_true')
    args = p.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    for path in (repo_root, repo_root / 'third_party/openpi/src', repo_root / 'third_party/openpi/packages/openpi-client/src'):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))

    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from x1_inference.checkpoint import model_profile
    from x1_inference.rtc_policy import X1RtcPolicy
    from x1_inference.serve import load_checkpoint, release_load_memory, warmup_bkfs, warmup_policy, warmup_rtc

    profile = model_profile(args.checkpoint)
    policy = load_checkpoint(args.checkpoint, args.device)
    release_load_memory()
    rtc_policy = X1RtcPolicy(policy)
    warmup_policy(rtc_policy, profile)
    warmup_rtc(rtc_policy, profile)
    adapter = SteeredRtcAdapter(
        rtc_policy,
        args.checkpoint,
        default_cup_xyz=tuple(args.cup_xyz) if args.cup_xyz is not None else None,
        enable_pour_steering=args.enable_pour_steering,
        default_mode=args.mode,
        handoff_enabled=args.handoff,
    )
    warmup_bkfs(rtc_policy, profile)
    print(f'[bkfs-serve] Serving {args.checkpoint} on ws://{args.host}:{args.port} '
          f'(mode={args.mode}, cup_xyz={args.cup_xyz}, pour={args.enable_pour_steering}, RTC=enabled)', flush=True)
    server = WebsocketPolicyServer(policy=adapter, host=args.host, port=args.port, metadata=adapter.metadata)
    server.serve_forever()


if __name__ == '__main__':
    main()
