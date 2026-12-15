"""Collection prompts and the dataset directory associated with the pouring soda water task."""
from pathlib import Path


SODA_WATER_TASKS = {
    'both': 'Pour the soda water into the cup using both arms.',
}
TASK_INSTRUCTIONS_EN = tuple(SODA_WATER_TASKS.values())
DEFAULT_TASK_EN = SODA_WATER_TASKS['both']


def normalized_task(prompt):
    return ' '.join(prompt.casefold().split()).rstrip('.') if isinstance(prompt, str) else ''


def is_soda_water(prompt):
    return any(normalized_task(prompt) == normalized_task(task) for task in SODA_WATER_TASKS.values())


def recording_root(config, prompt=None):
    return Path(config['output_root']).expanduser().absolute()
