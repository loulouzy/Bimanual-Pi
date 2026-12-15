"""TensorBoard run lifecycle for the PyTorch training entry point."""
from contextvars import ContextVar
import os
from pathlib import Path
from torch.utils.tensorboard import SummaryWriter

_writer = ContextVar('openpi_tensorboard_writer', default=None)

class TensorBoardRun:
    def __init__(self, config):
        self.config = config
        self.writer = None
        self.token = None

    def __enter__(self):
        if int(os.environ.get('RANK', '0')) == 0:
            root = Path(os.environ.get('OPENPI_TENSORBOARD_DIR', str(Path.home() / 'pi05_train/logs/tensorboard')))
            self.writer = SummaryWriter(str(root / self.config.name / self.config.exp_name), flush_secs=10)
            self.writer.add_text('config/summary',
                f'batch={self.config.batch_size}; steps={self.config.num_train_steps}; '
                f'save_interval={self.config.save_interval}; precision={self.config.pytorch_training_precision}', 0)
            self.token = _writer.set(self.writer)
        return self

    def __exit__(self, *_):
        if self.writer is not None:
            _writer.reset(self.token)
            self.writer.close()


def write_scalars(values, step):
    writer = _writer.get()
    if writer is not None:
        for name, value in values.items():
            if value is not None:
                writer.add_scalar('train/' + name, float(value), step)
        writer.flush()
