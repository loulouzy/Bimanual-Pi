"""X1 policy contract; installed beside a job, never patches OpenPI sources."""
from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class X1Inputs:
    dimension: int

    def __call__(self, data):
        state = np.asarray(data.get('state', data.get('observation.state')), dtype=np.float32)
        if state.shape[-1] != self.dimension:
            raise ValueError('X1 state dimension mismatch')
        # LeRobot images are CHW; policy callers may provide HWC uint8 images.
        images = data.get('images', {})
        result = {'state': state, 'image': {}, 'image_mask': {}}
        for target, name in [('base_0_rgb', 'front'), ('left_wrist_0_rgb', 'left'),
                             ('right_wrist_0_rgb', 'right')]:
            image = np.asarray(images[name] if name in images else data['observation.images.' + name])
            if image.ndim != 3:
                raise ValueError('X1 image must have three dimensions')
            if image.shape[0] == 3:
                image = image.transpose(1, 2, 0)
            if np.issubdtype(image.dtype, np.floating):
                image = np.rint(np.clip(image, 0, 1) * 255).astype(np.uint8)
            result['image'][target] = image
            result['image_mask'][target] = np.True_
        actions = data.get('actions', data.get('action'))
        if actions is not None:
            actions = np.asarray(actions, dtype=np.float32)
            if actions.shape[-1] != self.dimension:
                raise ValueError('X1 action dimension mismatch')
            result['actions'] = actions
        if 'prompt' in data:
            result['prompt'] = data['prompt']
        return result


@dataclass(frozen=True)
class X1Outputs:
    dimension: int

    def __call__(self, data):
        return {'actions': np.asarray(data['actions'])[..., :self.dimension]}


@dataclass(frozen=True)
class X1TransformFactory:
    dimension: int

    def __call__(self, model):
        from openpi import transforms
        return transforms.Group(inputs=[X1Inputs(self.dimension)], outputs=[X1Outputs(self.dimension)])


