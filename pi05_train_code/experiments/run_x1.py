import os
from pathlib import Path
import runpy
import sys
from x1_config import register

register()
mode = sys.argv.pop(1)
if mode not in ['train', 'norms']:
    raise SystemExit('Usage: run_x1.py train pi05_x1 --exp-name NAME | norms --config-name pi05_x1')
openpi_dir = Path(
    os.environ.get(
        'OPENPI_CODE_DIR',
        str(Path(os.environ.get('PI05_TRAIN_ROOT', str(Path.home() / 'pi05_train'))) / 'code/openpi'),
    )
)
if not (openpi_dir / 'scripts').is_dir():
    repo_openpi = Path(__file__).resolve().parents[2] / 'third_party/openpi'
    if (repo_openpi / 'scripts').is_dir():
        openpi_dir = repo_openpi
script = openpi_dir / 'scripts' / ('train_pytorch.py' if mode == 'train' else 'compute_norm_stats.py')
sys.argv[0] = str(script)
runpy.run_path(str(script), run_name='__main__')
