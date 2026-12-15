"""Prepare normalization for the default X1 LeRobot dataset; never starts training."""
import hashlib, json, os, sys
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from openpi.shared import normalize
from x1_config import get_config, ROOT, REPO_ID

config = get_config()
horizon = config.model.action_horizon
old = ROOT / 'assets/pi05_x1' / REPO_ID / 'norm_stats.json'
old_hash = hashlib.sha256(old.read_bytes()).hexdigest() if old.exists() else None
stats = {k: normalize.RunningStats() for k in ['state', 'actions']}
frames = 0
episodes = 0
data = Path(os.environ.get('X1_LEGACY_DATA_DIR', str(ROOT / 'data/lerobot_soda_water')))
for path in sorted((data / 'data').rglob('*.parquet')):
    table = pq.read_table(path, columns=['observation.state', 'action'])
    states = np.asarray(table['observation.state'].to_pylist(), dtype=np.float64)
    actions = np.asarray(table['action'].to_pylist(), dtype=np.float64)
    for start in range(0, len(states), 2048):
        stop = min(start + 2048, len(states))
        indices = np.minimum(np.arange(start, stop)[:, None] + np.arange(horizon)[None, :], len(actions) - 1)
        stats['state'].update(states[start:stop])
        stats['actions'].update(actions[indices])
    frames += len(states)
    episodes += 1
if len(sys.argv) >= 3:
    assert (frames, episodes) == (int(sys.argv[1]), int(sys.argv[2])), (frames, episodes)
normalize.save(config.assets_dirs / REPO_ID, {k: v.get_statistics() for k, v in stats.items()})
assert old_hash is None or old_hash == hashlib.sha256(old.read_bytes()).hexdigest()
result = {
    'action_horizon': horizon,
    'frames': frames,
    'episodes': episodes,
    'path': str(config.assets_dirs / REPO_ID / 'norm_stats.json'),
    'old_h10_norm_stats_unchanged': True,
    'training_started': False,
}
(ROOT / 'h50-preparation.json').write_text(json.dumps(result, indent=2))
print(json.dumps(result, indent=2), flush=True)
