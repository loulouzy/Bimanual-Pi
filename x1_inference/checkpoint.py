"""Local X1 checkpoint families and their training-time inference settings."""
from dataclasses import dataclass
import json
from pathlib import Path


@dataclass(frozen=True)
class ModelProfile:
    label: str
    config: str
    asset_id: str
    horizon: int = 10
    stage_arms: tuple[str, ...] = ()
    recap: bool = False
    advantage_prefix: str = ''


LEGACY_RUN = 'x1_legacy_h10'
LEGACY = ModelProfile('Legacy (H=10)', 'pi05_x1', 'local/x1_soda_water_legacy')
PROFILES = {
    'x1_stage_soda_water': ModelProfile('倒苏打水双臂分阶段策略', 'pi05_x1_stage_soda_water',
        'local/x1_stage_soda_water', 50, ('both',)),
    LEGACY_RUN: LEGACY,
}


def _load_recap_profile(root: Path) -> ModelProfile | None:
    """Dynamically load RECAP or custom stage-policy profile from `recap_profile.json`."""
    for candidate in (root / 'recap_profile.json', root.parent / 'recap_profile.json'):
        if candidate.is_file():
            try:
                data = json.loads(candidate.read_text(encoding='utf-8'))
                return ModelProfile(
                    label=str(data.get('label') or root.parent.name),
                    config=str(data.get('config') or 'pi05_x1_recap_r1'),
                    asset_id=str(data['asset_id']),
                    horizon=int(data.get('horizon', 50)),
                    stage_arms=tuple(data.get('stage_arms', ('both',))),
                    recap=bool(data.get('recap', True)),
                    advantage_prefix=str(data.get('advantage_prefix', 'Advantage: positive. ')),
                )
            except Exception:
                continue
    return None


def model_profile(path):
    resolved = Path(path).resolve()
    dynamic = _load_recap_profile(resolved)
    if dynamic is not None:
        return dynamic
    return PROFILES.get(resolved.parent.name, LEGACY)


def is_known_profile(path) -> bool:
    resolved = Path(path).resolve()
    return resolved.parent.name in PROFILES or _load_recap_profile(resolved) is not None


def checkpoint_manifest(path):
    root = Path(path)
    return root / ('SHA256SUMS' if model_profile(root).stage_arms else 'inference_manifest.json')


def checkpoint_available(path):
    root = Path(path)
    if model_profile(root).stage_arms and not root.name.isdigit():
        return False
    return (root / 'model.safetensors').is_file() and checkpoint_manifest(root).is_file()
